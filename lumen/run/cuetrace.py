"""Cue-and-identify trace analysis: when does each method first detect a true target (which sensor, what range), when
does it identify it (class-correct reported track; range, light level, ambient), how long between, how much of the
mission goes into close looks at already-identified targets or at false alarms, and energy per identification.

    python -m lumen.run.cuetrace --domain asv --seeds 0:8 --t 300 --methods lumen,stack --tag ct1 --tuned [--knobs JSON]

Runs the split-jit runner (run/runner.py) with a read-only step hook that records, every env step and per true target,
the realised detection of each sensor, the robot-target horizontal range, the lamp level and the camera off-axis angle
(truth diagnostics only; nothing is fed back). Outputs results/cuetrace_<tag>_<domain>.csv (one row per seed x target
x method) and a printed summary per method.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from ..belief.pmb import BeliefCfg
from ..world import gen
from . import batch as B
from . import compare as CP
from .runner import make_runner

ROOT = CP.ROOT
R_CLOSE = {"asv": 9.0, "rov": 3.0}     # a goal this close to a track counts as a close look at it


def hook(world, rs, sensed, cmd, b):
    T = world.targets
    nt = T.gid.shape[0]
    det = jnp.stack([d.valid[:nt] for d in sensed.dets])                       # [ns, NT]
    d = T.pos[:, :2] - rs.pos[None, :2]
    rng = jnp.linalg.norm(d, axis=1)
    g = cmd.gaze[:2] - rs.pos[:2]
    off = jnp.abs(jnp.arctan2(jnp.sin(jnp.arctan2(d[:, 1], d[:, 0]) - jnp.arctan2(g[1], g[0])),
                              jnp.cos(jnp.arctan2(d[:, 1], d[:, 0]) - jnp.arctan2(g[1], g[0]))))
    return dict(det=det, rng=rng, off=off, lev=rs.lamp_level[0], lux=world.medium.ambient_lux, z=rs.pos[2])


def analyse(tr, hk, d0, domain, slot_names, dt, trace_every):
    """tr: Trace of one env [Tt, ...]; hk: hook dict of one env [Ts, ...]. Returns per-target rows and a summary."""
    Tt = tr.t.shape[0]
    nt = tr.gt_id.shape[1]
    ident = np.zeros((Tt, nt), bool)          # a reported track within d0 with the correct class
    found = np.zeros((Tt, nt), bool)          # a reported track within d0, any class
    tracked = np.zeros((Tt, nt), bool)        # any track r > 0.3 within d0 (reported or not)
    for k in range(Tt):
        gp = tr.gt_pos[k][:, :2]
        pp = tr.pr_pos[k][:, :2]
        dd = np.linalg.norm(gp[:, None] - pp[None], axis=-1) < d0               # [NT, NB]
        rep = tr.pr_rep[k][None]
        okc = np.all(tr.gt_cls[k][:, None, :] == tr.pr_cls[k][None, :, :], axis=-1)
        alive = tr.gt_alive[k][:, None]
        ident[k] = np.any(dd & rep & okc & alive, axis=1)
        found[k] = np.any(dd & rep & alive, axis=1)
        tracked[k] = np.any(dd & (tr.pr_r[k][None] > 0.3) & alive, axis=1)
    # close looks: the method's goal within R_CLOSE of a track and the robot heading there (within 3 R_CLOSE)
    rc = R_CLOSE[domain]
    cl_useful = cl_wasted = cl_fa = 0
    for k in range(Tt):
        gm = np.asarray(tr.goal_m[k])[:2]
        pp = tr.pr_pos[k][:, :2]
        live = tr.pr_r[k] > 0.3
        dg = np.where(live, np.linalg.norm(pp - gm[None], axis=1), np.inf)
        j = int(np.argmin(dg))
        if not np.isfinite(dg[j]) or dg[j] > rc or np.linalg.norm(tr.rob_pos[k][:2] - pp[j]) > 3 * rc:
            continue
        gp = tr.gt_pos[k][:, :2]
        dt_ = np.where(tr.gt_alive[k], np.linalg.norm(gp - pp[j][None], axis=1), np.inf)
        i = int(np.argmin(dt_))
        if dt_[i] > d0:
            cl_fa += 1
        elif ident[k, i]:
            cl_wasted += 1
        else:
            cl_useful += 1
    t_tr = tr.t
    rows = []
    det = hk["det"]                     # [Ts, ns, NT]
    rng = hk["rng"]
    ever_alive = tr.gt_alive.any(0)
    t_steps = np.arange(det.shape[0]) * dt + dt
    for i in range(nt):
        if not ever_alive[i]:
            continue
        r = dict(gid=int(tr.gt_id[0, i]), shape=int(tr.gt_cls[0, i, 0]), colour=int(tr.gt_cls[0, i, 1]),
                 t_birth=float(t_tr[np.argmax(tr.gt_alive[:, i])]))
        anyd = det[:, :, i].any(1)
        if anyd.any():
            s = int(np.argmax(anyd))
            r.update(t_det=float(t_steps[s]), r_det=float(rng[s, i]),
                     det_sensor="+".join(n for n, f in zip(slot_names, det[s, :, i]) if f))
        for si, n in enumerate(slot_names):
            dd = det[:, si, i]
            r[f"n_{n}"] = int(dd.sum())
            if dd.any():
                s = int(np.argmax(dd))
                r[f"t_{n}"] = float(t_steps[s])
                r[f"r_{n}"] = float(rng[s, i])
        if found[:, i].any():
            r["t_found"] = float(t_tr[np.argmax(found[:, i])])
        if ident[:, i].any():
            k = int(np.argmax(ident[:, i]))
            r["t_id"] = float(t_tr[k])
            r["r_id_robot"] = float(np.linalg.norm(tr.rob_pos[k][:2] - tr.gt_pos[k, i, :2]))
            # the camera look that carried it: last camera detection at or before t_id
            s_id = min(int(round(t_tr[k] / dt)) - 1, det.shape[0] - 1)
            cd = np.where(det[: s_id + 1, 0, i])[0]
            if len(cd):
                s = cd[-1]
                r.update(r_id_cam=float(rng[s, i]), off_id=float(hk["off"][s, i]), lev_id=float(hk["lev"][s]),
                         n_cam_before_id=int(len(cd)))
            r["id_end"] = bool(ident[-1, i])
        r["found_end"] = bool(found[-1, i])
        r["wrongcls_end"] = bool(found[-1, i] and not ident[-1, i])
        rows.append(r)
    summ = dict(close_useful_s=cl_useful * trace_every * dt, close_wasted_s=cl_wasted * trace_every * dt,
                close_fa_s=cl_fa * trace_every * dt, energy=float(tr.energy[-1]), lux=float(hk["lux"][0]),
                n_id_end=int(ident[-1].sum()), n_id_ever=int(ident.any(0).sum()), n_found_end=int(found[-1].sum()),
                n_tracked_ever=int(tracked.any(0).sum()), n_targets=int(ever_alive.sum()))
    return rows, summ


def run(domain, seeds, t_max, methods, tag, tuned=True, knobs_json="", world_kw=None, key_offset=1000, chunk=16):
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    suite = CP.suite_for(domain, "real")
    robot = __import__("lumen.run.suites", fromlist=["x"]).real_robot(domain)
    bc = BeliefCfg()
    tk = CP.load_tuned(domain) if tuned else {}
    for m, kv in (json.loads(knobs_json) if knobs_json else {}).items():
        tk[m] = {**tk.get(m, {}), **kv}
    names = [s.name for s in suite]
    out_rows, out_sum = [], []
    bc0 = bc
    for mname in methods:
        bc = CP.belief_cfg(bc0, domain, tk.get(mname, {}))
        pol, params, pinit = CP.method(mname, domain, suite, bc, cfg, robot, t_max)
        params = CP.apply_knobs(params, tk.get(mname, {}))
        ec = CP.episode_cfg(mname, domain, t_max, tk.get(mname, {}))
        f = make_runner(cfg, bc, ec, suite, pol, params, pinit, step_hook=hook)
        for c0 in range(0, len(seeds), chunk):
            sd = seeds[c0:c0 + chunk]
            worlds = gen.stack([gen.make_world(cfg, s, t_max=t_max, **(world_kw or {})) for s in sd])
            keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(sd) + key_offset)
            b, rs, trs, hk = f(worlds, robot, keys)
            trs = jax.tree.map(np.asarray, trs)
            os.makedirs(os.path.join(ROOT, "results", "tr"), exist_ok=True)
            np.savez_compressed(os.path.join(ROOT, "results", "tr", f"cuetrace_{tag}_{domain}_{mname}_c{c0}.npz"),
                                seeds=np.asarray(sd), **trs._asdict(), **{"hk_" + k: v for k, v in hk.items()})
            for e, s in enumerate(sd):
                tr = jax.tree.map(lambda a: a[e], trs)
                he = {k: v[e] for k, v in hk.items()}
                sc = B.score(tr, B.D0[domain], domain)
                rows, summ = analyse(tr, he, B.D0[domain], domain, names, cfg.dt, ec.trace_every)
                for r in rows:
                    out_rows.append(dict(method=mname, seed=s, **r))
                lat = [r["t_id"] - r["t_det"] for r in rows if "t_id" in r and "t_det" in r]
                out_sum.append(dict(method=mname, seed=s, key_offset=key_offset, **{k: v for k, v in sc.items() if not k.startswith(("curve", "e_grid"))},
                                    lat_det_id=float(np.median(lat)) if lat else np.nan, lat_det_id_mean=float(np.mean(lat)) if lat else np.nan, **summ))
        report(out_rows, out_sum, mname, names)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    for name, rr in ((f"cuetrace_{tag}_{domain}.csv", out_rows), (f"cuetrace_{tag}_{domain}_sum.csv", out_sum)):
        keys = sorted({k for r in rr for k in r}, key=lambda k: (k not in ("method", "seed"), k))
        with open(os.path.join(ROOT, "results", name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rr)
    return out_rows, out_sum


def _m(rows, k):
    v = [r[k] for r in rows if k in r and r[k] is not None and r[k] == r[k]]
    return (np.mean(v), np.median(v), len(v)) if v else (np.nan, np.nan, 0)


def report(rows, summ, mname, names):
    R = [r for r in rows if r["method"] == mname]
    S = [s for s in summ if s["method"] == mname]
    print(f"--- {mname}: {len(S)} seeds, {len(R)} targets", flush=True)
    for k in ["auc", "auc_any", "energy", "n_targets", "n_tracked_ever", "n_found_end", "n_id_end", "n_id_ever",
              "close_useful_s", "close_wasted_s", "close_fa_s"]:
        print(f"  {k:16s} mean {np.mean([s[k] for s in S]):.3f}")
    print(f"  energy per id_end {np.sum([s['energy'] for s in S]) / max(1, np.sum([s['n_id_end'] for s in S])):.2f} Wh")
    for k in ["t_det", "r_det", "t_found", "t_id", "r_id_robot", "r_id_cam", "lev_id", "off_id", "n_cam_before_id"] + \
             [f"t_{n}" for n in names] + [f"r_{n}" for n in names]:
        m, md, n = _m(R, k)
        print(f"  {k:16s} mean {m:7.2f} median {md:7.2f} n {n}")
    lat = [r["t_id"] - r["t_det"] for r in R if "t_id" in r and "t_det" in r]
    if lat:
        print(f"  det->id latency mean {np.mean(lat):.1f} s median {np.median(lat):.1f} n {len(lat)}")
    first = {}
    for r in R:
        if "det_sensor" in r:
            first[r["det_sensor"]] = first.get(r["det_sensor"], 0) + 1
    print(f"  first-detecting sensor {first}")
    print(f"  wrong class at end {sum(r['wrongcls_end'] for r in R)}  found at end {sum(r['found_end'] for r in R)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="asv")
    ap.add_argument("--seeds", default="0:8")
    ap.add_argument("--t", type=float, default=300.0)
    ap.add_argument("--methods", default="lumen,stack")
    ap.add_argument("--tag", default="ct")
    ap.add_argument("--tuned", action="store_true")
    ap.add_argument("--knobs", default="")
    ap.add_argument("--world", default="")
    ap.add_argument("--key_offset", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=16)
    a = ap.parse_args()
    s0, s1 = map(int, a.seeds.split(":"))
    run(a.domain, list(range(s0, s1)), a.t, a.methods.split(","), a.tag, a.tuned, a.knobs,
        json.loads(a.world) if a.world else None, a.key_offset, a.chunk)
