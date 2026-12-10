"""Association diagnostics (truth-side, read-only): where does a sensor's detection of a true target go when the
filter already holds a track on that target?

    python -m lumen.run.assoc --domain rov --seeds 0:6 --t 600 --method lumen --tag a1 [--tuned] [--knobs JSON]

Re-runs the split-jit episode (run/runner.py pieces, same keys) with pmb.update_sensor(debug=True). Per sensor and per
realised detection of a true target, with the target's "own" track = the existing track (r > 0.05, before this
sensor's update) nearest the target's position in the robot's believed frame: the distance to it, the gate distance
d2 (S = P + R), the association ratio r pD g / (kappa + nu) and its terms, and the outcome (assigned to the own track,
to another track, spawned a new track, dropped). Per step: true targets holding >= 2 tracks within d0 (duplicates).
Writes results/assoc_<tag>_<domain>.npz and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from ..belief import model as M
from ..belief import pmb
from ..belief.pmb import BeliefCfg
from ..plan import nav
from ..plan import tables as TB
from ..world import gen
from . import batch as B
from . import compare as CP
from . import runner as RN
from .episode import _local_fields
from ..sense import measure as S

ROOT = CP.ROOT


def make_assoc_runner(cfg_w, bc, ec, suite, policy, params, pinit=None):
    base = RN.make_runner(cfg_w, bc, ec, suite, policy, params, pinit)
    cells = dict(zip(base.__code__.co_freevars, [c.cell_contents for c in base.__closure__]))
    j_truth, j_tables, j_decide, j_init, split, split2 = (cells[k] for k in
                                                          ("j_truth", "j_tables", "j_decide", "j_init", "split", "split2"))
    is_asv = cfg_w.domain == "asv"
    is_water = 0.0 if is_asv else 1.0
    dt = cfg_w.dt
    n_epochs = int(round(ec.t_max / (dt * ec.epoch_steps)))
    d0 = B.D0[cfg_w.domain]

    def belief_step(b, rs, world, sensed, tabs, robot, key, cmd):
        T = world.targets
        nt = T.gid.shape[0]
        tp = S.target_point(T, is_asv)
        pb_t = tp + rs.nav_err[None]                       # true target in the robot's believed frame
        b = pmb.predict(b, bc, cfg_w, dt, pmb.frame_q(robot.hull, rs, dt))
        ri = 0
        out = []
        for si, slot in enumerate(suite):
            dets = sensed.dets[si]
            tab, omni = tabs[si], TB.is_omni(slot)
            lpd = pmb.lam_pd(b, bc, cfg_w, slot, robot, rs, tab, omni, alt=cmd.alt)
            tr = b.tr
            b, dg = pmb.update_sensor(b, bc, cfg_w, slot, si, robot, rs, dets, lpd, is_water, tab, omni, debug=True)
            b = b._replace(tr=b.tr._replace(r=jnp.where(jnp.isfinite(b.tr.r), b.tr.r, 0.0)))
            dist = jnp.linalg.norm(tr.x[None, :, :2] - pb_t[:, None, :2], axis=-1)        # [NT, NB]
            dist = jnp.where(tr.r[None] > 0.05, dist, jnp.inf)
            own = jnp.argmin(dist, axis=1)
            ii = jnp.arange(nt)
            d2o = dg["d2"][ii, own]
            Ro = dg["Rd"][:nt]
            Po = tr.P[own][:, :2, :2]
            w_raw = dg["w"][ii, own]
            g_o = w_raw / jnp.maximum(tr.r[own] * dg["pd_tr"][own], 1e-12)
            # second-nearest track (duplicate candidate)
            dist2 = dist.at[ii, own].set(jnp.inf)
            # innovation decomposed along / across the sensor-to-detection direction
            pose_xy = (rs.pos + rs.nav_err)[:2]
            u = dets.pos[:nt, :2] - pose_xy
            rng = jnp.linalg.norm(u, axis=1)
            u = u / jnp.maximum(rng[:, None], 1e-6)
            v = jnp.stack([-u[:, 1], u[:, 0]], 1)
            innov = dets.pos[:nt, :2] - tr.x[own, :2]
            Puu = jnp.einsum("ni,nij,nj->n", u, Po, u)
            Pvv = jnp.einsum("ni,nij,nj->n", v, Po, v)
            Ruu = jnp.einsum("ni,nij,nj->n", u, Ro, u)
            Rvv = jnp.einsum("ni,nij,nj->n", v, Ro, v)
            # error of the detection itself vs the true target (believed frame) along / across
            de = dets.pos[:nt, :2] - pb_t[:, :2]
            out.append(dict(valid=dets.valid[:nt], alive=T.alive, dist_own=dist[ii, own], dist_2nd=jnp.min(dist2, axis=1),
                            own=own, d2_own=d2o, ok_own=dg["ok"][ii, own], ratio_own=w_raw / (dg["kappa"] + dg["nu"])[:nt],
                            pd_own=dg["pd_tr"][own], vf_own=dg["vf_tr"][own], r_own=tr.r[own], g_own=g_o,
                            kappa=dg["kappa"][:nt], nu=dg["nu"][:nt], r_new=dg["r_new"][:nt],
                            assign=dg["assign"][:nt], spawned=dg["spawned"][:nt], seen_own=tr.seen[own],
                            pb_own=tr.pb[own] if tr.pb is not None else jnp.zeros(nt),
                            in_u=jnp.sum(innov * u, 1), in_v=jnp.sum(innov * v, 1), Puu=Puu, Pvv=Pvv, Ruu=Ruu, Rvv=Rvv,
                            de_u=jnp.sum(de * u, 1), de_v=jnp.sum(de * v, 1), rng=rng,
                            z_own=tr.z[own], zv_own=tr.zv[own], z_true=pb_t[:, 2], z_det=dets.pos[:nt, 2],
                            ps_own_max=jnp.max(tr.ps[own], 1), shape=T.phys.shape, map_own=jnp.argmax(tr.ps[own], 1),
                            slot_new=dg["slot_of"][:nt], label_own=tr.label[own]))
            if slot.maps:
                b = pmb.update_occupancy(b, cfg_w, sensed.rays[ri])
                ri += 1
        pre_merge_r = b.tr.r
        b = pmb.merge_duplicates(b, bc)
        b = nav.mark_bump(b, cfg_w.h, rs.bump_xy + rs.nav_err[:2], rs.bump)
        b = pmb.update_density(b, bc, cfg_w)
        nz = jax.random.normal(key, (2,))
        med = b.med
        med = med._replace(c530=(1 - ec.med_alpha) * med.c530 + ec.med_alpha * sensed.c_loc * (1 + ec.med_noise * nz[0]),
                           inv_vis=(1 - ec.med_alpha) * med.inv_vis + ec.med_alpha * sensed.iv_loc * (1 + ec.med_noise * nz[1]))
        b = b._replace(med=med)
        dist = jnp.linalg.norm(b.tr.x[None, :, :2] - pb_t[:, None, :2], axis=-1)
        near05 = (dist < d0) & (b.tr.r[None] > 0.05)
        near5 = (dist < d0) & (b.tr.r[None] > 0.5)
        rep, _, _, _ = pmb.picture(b, bc, is_asv)
        nearrep = (dist < d0) & rep[None]
        stepd = dict(alive=T.alive, n05=near05.sum(1), n5=near5.sum(1), nrep=nearrep.sum(1),
                     merged=(pre_merge_r > 0) & (b.tr.r == 0), r_post=b.tr.r, lab_post=b.tr.label)
        return b, tuple(out), stepd

    j_belief = jax.jit(jax.vmap(belief_step, in_axes=(0, 0, 0, 0, 0, None, 0, 0)))

    def run(worlds, robot, keys):
        E = keys.shape[0]
        kk = split2(keys)
        rs, b, ctx, cmd, ps = j_init(worlds, robot, kk[:, 0])
        key = kk[:, 1]
        world = worlds
        dets_l, steps_l = [], []
        for ep in range(n_epochs):
            if ep % ec.tables_every == 0:
                if ec.alt_auto and not is_asv and (ep // ec.tables_every) % 4 == 0:
                    opts = [j_tables(rs, b.med, robot, jnp.full(E, a, jnp.float32)) for a in TB.ALT_OPTIONS]
                    sc = jnp.stack([cells["j_cov"](t) for t in opts])
                    k = jnp.argmax(sc, axis=0)
                    alt = jnp.asarray(TB.ALT_OPTIONS, jnp.float32)[k]
                    tabs = jax.tree.map(lambda *xs: jnp.stack(xs)[k, jnp.arange(E)], *opts)
                else:
                    alt = jnp.full(E, ec.altitude, jnp.float32) if not (ec.alt_auto and not is_asv) else alt
                    tabs = j_tables(rs, b.med, robot, alt)
            ctx = ctx._replace(tabs=tabs, alt=alt)
            ks = split(key)
            key = ks[:, 0]
            cmd, ps, goal_m = j_decide(b, rs, ps, ks[:, 1], ctx, robot)
            blk_d, blk_s = [], []
            for st in range(ec.epoch_steps):
                ks = split(key)
                key = ks[:, 0]
                world, rs, cmd, sensed = j_truth(world, rs, cmd, robot, ks[:, 1])
                b, dd, sd = j_belief(b, rs, world, sensed, tabs, robot, ks[:, 2], cmd)
                blk_d.append(dd)
                blk_s.append(sd)
            # one host copy per epoch (stacked on device), see runner.run
            dets_l.append(jax.tree.map(lambda *a: np.asarray(jnp.stack(a, axis=1)), *blk_d))
            steps_l.append(jax.tree.map(lambda *a: np.asarray(jnp.stack(a, axis=1)), *blk_s))
        dets = jax.tree.map(lambda *a: np.concatenate(a, axis=1), *dets_l)
        steps = jax.tree.map(lambda *a: np.concatenate(a, axis=1), *steps_l)
        return dets, steps

    return run


def summarize(dets, steps, names, d0, out=print):
    for si, nm in enumerate(names):
        z = dets[si]
        v = z["valid"] & z["alive"]
        has = v & (z["dist_own"] < d0)
        to_own = has & (z["assign"] == z["own"])
        to_oth = has & (z["assign"] >= 0) & (z["assign"] != z["own"])
        spn = has & (z["assign"] < 0) & z["spawned"]
        drop = has & (z["assign"] < 0) & ~z["spawned"]
        n = has.sum()
        out(f"[{nm}] true-target detections {v.sum()}, with an own track within d0 {n} ({n / max(v.sum(), 1):.2f}): "
            f"to own {to_own.sum() / max(n, 1):.2f}, to other {to_oth.sum() / max(n, 1):.2f}, "
            f"spawned {spn.sum() / max(n, 1):.2f}, dropped {drop.sum() / max(n, 1):.2f}")
        miss = has & ~(z["assign"] == z["own"])
        if miss.sum():
            gate_rej = miss & ~z["ok_own"]
            low_ratio = miss & z["ok_own"] & (z["ratio_own"] <= 0.05)
            lost = miss & z["ok_own"] & (z["ratio_own"] > 0.05)
            out(f"   not to own ({miss.sum()}): gate-rejected {gate_rej.sum() / miss.sum():.2f}, gated but ratio <= 0.05 "
                f"{low_ratio.sum() / miss.sum():.2f}, ratio > 0.05 but lost to another claim {lost.sum() / miss.sum():.2f}")
            for lab, m in (("all with own", has), ("to own", to_own), ("gate-rejected", gate_rej), ("low ratio", low_ratio)):
                if m.sum() == 0:
                    continue
                q = lambda a: np.percentile(a[m], [10, 50, 90])
                out(f"   {lab:14s} n {m.sum():5d}  d2 {q(z['d2_own']).round(1)}  sqrt(d2) {np.sqrt(q(z['d2_own'])).round(1)}  "
                    f"pd {q(z['pd_own']).round(3)} vf {q(z['vf_own']).round(2)} r {q(z['r_own']).round(2)}  "
                    f"ratio {q(z['ratio_own']).round(3)}  g {q(z['g_own']).round(3)}  kappa+nu {q(z['kappa'] + z['nu']).round(4)}")
                out(f"   {'':14s} innov along {q(np.abs(z['in_u'])).round(2)} across {q(np.abs(z['in_v'])).round(2)}  "
                    f"sqrt P_uu {np.sqrt(q(z['Puu'])).round(2)} P_vv {np.sqrt(q(z['Pvv'])).round(2)}  "
                    f"sqrt R_uu {np.sqrt(q(z['Ruu'])).round(2)} R_vv {np.sqrt(q(z['Rvv'])).round(2)}  "
                    f"det err along {q(np.abs(z['de_u'])).round(2)} across {q(np.abs(z['de_v'])).round(2)}  "
                    f"range {q(z['rng']).round(1)}  |z_own-z_true| {q(np.abs(z['z_own'] - z['z_true'])).round(2)}  "
                    f"sqrt zv {np.sqrt(q(z['zv_own'])).round(2)} pb {q(z['pb_own']).round(2)}")
            for k in range(len(names)):
                bit = 1 << k
                mk = has & ((z["seen_own"] & bit) > 0)
                if mk.sum():
                    out(f"   own track seen by {names[k]}: n {mk.sum()}, to own {(to_own & mk).sum() / mk.sum():.2f}")
    s = steps
    al = s["alive"]
    out(f"steps x alive targets {al.sum()}: >=2 tracks (r>0.05) within d0 {((s['n05'] >= 2) & al).sum() / al.sum():.3f}, "
        f">=1 {((s['n05'] >= 1) & al).sum() / al.sum():.3f}; r>0.5: >=2 {((s['n5'] >= 2) & al).sum() / al.sum():.3f}, "
        f">=1 {((s['n5'] >= 1) & al).sum() / al.sum():.3f}; reported >=2 {((s['nrep'] >= 2) & al).sum() / al.sum():.3f}, "
        f">=1 {((s['nrep'] >= 1) & al).sum() / al.sum():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="rov")
    ap.add_argument("--seeds", default="0:6")
    ap.add_argument("--t", type=float, default=600.0)
    ap.add_argument("--method", default="lumen")
    ap.add_argument("--tag", default="a1")
    ap.add_argument("--tuned", action="store_true")
    ap.add_argument("--knobs", default="")
    ap.add_argument("--world", default="")
    a = ap.parse_args()
    dom = a.domain
    cfg = gen.ASV_CFG if dom == "asv" else gen.ROV_CFG
    from . import suites
    suite = suites.real_suite(dom)
    robot = suites.real_robot(dom)
    bc = BeliefCfg()
    pol, params, pinit = CP.method(a.method, dom, suite, bc, cfg, robot, a.t)
    kn = {**(CP.load_tuned(dom).get(a.method, {}) if a.tuned else {}), **(json.loads(a.knobs) if a.knobs else {})}
    params = CP.apply_knobs(params, kn)
    ec = CP.episode_cfg(a.method, dom, a.t, kn)
    s0, s1 = map(int, a.seeds.split(":"))
    seeds = list(range(s0, s1))
    wk = json.loads(a.world) if a.world else {}
    worlds = gen.stack([gen.make_world(cfg, s, t_max=a.t, **wk) for s in seeds])
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds) + 1000)
    run = make_assoc_runner(cfg, bc, ec, suite, pol, params, pinit)
    dets, steps = run(worlds, robot, keys)
    names = [s.name for s in suite]
    summarize(dets, steps, names, B.D0[dom])
    flat = {f"{names[si]}__{k}": v for si, d in enumerate(dets) for k, v in d.items()}
    flat.update({f"step__{k}": v for k, v in steps.items()})
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, "results", f"assoc_{a.tag}_{dom}.npz"), **flat,
                        model_old=os.environ.get("LUMEN_MODEL_OLD", ""))


if __name__ == "__main__":
    main()
