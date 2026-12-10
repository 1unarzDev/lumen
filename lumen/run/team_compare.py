"""Team experiments: roster x coordination mode x channel -> results/team_<tag>.csv (+ per-seed traces).

    python -m lumen.run.team_compare --roster rov_uneven --modes indep,share,joint,voi --seeds 0:8 --t 1200 --tag dev

The scored picture is the TEAM's fused picture: every robot's reported tracks, each in its own believed frame (so
relative navigation error costs localisation), merged greedily (higher r x q first; a track is dropped when an
accepted one of the same class lies within d0). `auc_leader` scores robot 0's own picture (what a gateway/leader
robot knows through the channel). Map metrics use the summed occupancy log-odds of all robots. Energy is the team
total (incl. modem transmit energy); auc_e is the area under the picture vs the MEAN per-robot energy on the
single-robot budget (batch.E_BUDGET), i.e. a team budget of NR x E_BUDGET. Bits/messages count everything the
channel carried.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from ..belief.pmb import BeliefCfg
from ..metrics import mapq as MQ
from ..world import comms as CM
from ..world import gen
from . import batch as B
from . import compare as CP
from . import suites
from .team_runner import TeamCfg, make_team_runner, team_starts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def fuse_pictures(tr, d0, active=None):
    """tr: team Trace of ONE env, arrays [T, NR, ...]. Returns a single-picture namespace for batch.score.

    Track-to-track fusion centre: every step, reported tracks of all robots are merged greedily (higher r x q first;
    a track is dropped when an accepted one of the same class lies within d0). Team identities are kept across steps
    (an accepted track inherits the team id of the nearest same-class team track of the previous step within d0,
    else a new id), so a switch between robots' copies of one contact is not an identity switch."""
    Tn, NR, NB = tr.pr_rep.shape
    act = np.ones(NR, bool) if active is None else np.asarray(active, bool)
    rep = np.zeros((Tn, NR * NB), bool)
    pos = tr.pr_pos.reshape(Tn, NR * NB, 3)
    cls = tr.pr_cls.reshape(Tn, NR * NB, 2)
    ids = np.full((Tn, NR * NB), -1, np.int64)
    score = (tr.pr_r * tr.pr_q).reshape(Tn, NR * NB)
    cand = (tr.pr_rep & act[None, :, None]).reshape(Tn, NR * NB)
    prev, nxt = [], 0                                   # [(pos, cls, team id)]
    for k in range(Tn):
        idx = np.where(cand[k])[0]
        idx = idx[np.argsort(-score[k, idx])]
        acc = []
        for i in idx:
            if any(np.all(cls[k, i] == cls[k, j]) and np.linalg.norm(pos[k, i] - pos[k, j]) < d0 for j in acc):
                continue
            acc.append(i)
        used, cur = set(), []
        for i in acc:
            best, bd = -1, d0
            for (pp, pc, fid) in prev:
                d = np.linalg.norm(pos[k, i] - pp)
                if fid not in used and np.all(pc == cls[k, i]) and d < bd:
                    best, bd = fid, d
            if best < 0:
                best, nxt = nxt, nxt + 1
            used.add(best)
            ids[k, i] = best
            cur.append((pos[k, i], cls[k, i], best))
        prev = cur
        rep[k, acc] = True
    return SimpleNamespace(t=tr.t[:, 0], gt_alive=tr.gt_alive[:, 0], gt_pos=tr.gt_pos[:, 0], gt_cls=tr.gt_cls[:, 0],
                           gt_id=tr.gt_id[:, 0], pr_rep=rep, pr_pos=pos, pr_cls=cls, pr_id=ids,
                           energy=tr.energy[:, act].sum(1) / act.sum(), n_fa=tr.n_fa[:, act].sum(1))


def robot_view(tr, r):
    return SimpleNamespace(**{k: getattr(tr, k)[:, r] for k in ("t", "gt_alive", "gt_pos", "gt_cls", "gt_id", "pr_rep",
                                                                "pr_pos", "pr_cls", "pr_id", "energy", "n_fa")})


def run(roster, modes, seeds, t_max, tag, chan_name="", kappa=1e-3, share_every=8.0, n_sweeps=2, chunk=8,
        tuned=False, battery_wh=None, world_kw=None, plots=1, predict=True, tuned_tag=""):
    dom, suite, robots, members = suites.roster(roster, battery_wh=battery_wh)
    nr = len(members)
    cfg = gen.ASV_CFG if dom == "asv" else gen.ROV_CFG
    bc = BeliefCfg()
    chan = CM.CHANNELS[chan_name] if chan_name else CM.default_channel(dom)
    robot0 = jax.tree.map(lambda a: a[0], robots)
    pol, params, pinit = CP.method("lumen", dom, suite, bc, cfg, robot0, t_max)
    knobs = CP.load_tuned(dom, tuned_tag).get("lumen", {}) if tuned else {}
    params = CP.apply_knobs(params, knobs)
    ec = CP.episode_cfg("lumen", dom, t_max, knobs)
    d0 = B.D0[dom]
    rows = []
    cost = suites.roster_cost(roster)
    for mode in modes:
        tc = TeamCfg(mode=mode, chan=chan, share_every_s=share_every, n_sweeps=n_sweeps, kappa=kappa, predict=predict)
        f = make_team_runner(cfg, bc, ec, suite, pol, params, pinit, nr, tc)
        t0 = time.time()
        for c0 in range(0, len(seeds), chunk):
            sd = seeds[c0:c0 + chunk]
            wn = [gen.make_world(cfg, s, t_max=t_max, **(world_kw or {})) for s in sd]
            worlds = gen.stack(wn)
            starts = np.stack([team_starts(w, nr, cfg) for w in wn])
            keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(sd) + 1000)
            b, rs, trs, ctr = f(worlds, robots, starts, keys)
            os.makedirs(os.path.join(ROOT, "results", "tr"), exist_ok=True)
            np.savez_compressed(os.path.join(ROOT, "results", "tr", f"team_{tag}_{roster}_{mode}_{chan.name}_sw{n_sweeps}_c{c0}.npz"),
                                seeds=np.asarray(sd), **{k: v for k, v in trs._asdict().items()},
                                **{"cm_" + k: v for k, v in ctr._asdict().items()},
                                **{"dg_" + k: v for k, v in getattr(f, "last_diag", {}).items()})
            occ = np.asarray(b.occ)                                         # [E, NR, ny, nx]
            for e, s in enumerate(sd):
                tr = jax.tree.map(lambda a: a[e], trs)
                fused = fuse_pictures(tr, d0)
                sc = B.score(fused, d0, dom)
                lead = B.score(robot_view(tr, 0), d0, dom)
                occ_t = np.clip(occ[e].sum(0), -4.0, 4.0)
                sc.update(MQ.map_quality(occ_t, np.asarray(wn[e].geom.occ), np.asarray(wn[e].home), cfg.h))
                cm = jax.tree.map(lambda a: a[e, -1], ctr)
                sc["energy_wh"] = float(tr.energy[-1].sum())                 # team total (incl. modem energy)
                row = dict(roster=roster, mode=mode, chan=chan.name, seed=s, n_robots=nr, cost_usd=cost,
                           kappa=kappa, share_every=share_every, n_sweeps=n_sweeps, predict=int(predict),
                           **{k: v for k, v in sc.items() if not k.startswith(("curve", "e_grid"))},
                           auc_leader=lead["auc"], bits=float(cm.bits.sum()), msgs=int(cm.msgs.sum()),
                           msgs_wanted=int(cm.want.sum()), rx=int(cm.rx.sum()), contacts=int(cm.contact.sum()),
                           avoid_steps=int(cm.avoid.sum()), mate_fixes=int(cm.seen.sum()),
                           path_m=float(np.linalg.norm(np.diff(tr.rob_pos, axis=0), axis=-1).sum()))
                rows.append(row)
                if plots and e < plots and c0 == 0:
                    _plot(wn[e], tr, fused, cfg, os.path.join(ROOT, "results", "traces", f"team_{tag}_{roster}_{mode}_s{s}.png"),
                          f"{roster} {mode} s{s} auc={sc['auc']:.3f} bits={row['bits']:.0f}")
        sub = [r for r in rows if r["mode"] == mode]
        print(f"{roster} {mode:6s} {chan.name}: auc {np.mean([r['auc'] for r in sub]):.4f} leader "
              f"{np.mean([r['auc_leader'] for r in sub]):.4f} IDF1 {np.mean([r['IDF1'] for r in sub]):.3f} "
              f"map_cov {np.mean([r['map_cov'] for r in sub]):.3f} E {np.mean([r['energy_wh'] for r in sub]):.1f}Wh "
              f"bits {np.mean([r['bits'] for r in sub]):.0f} msgs {np.mean([r['msgs'] for r in sub]):.1f} "
              f"contacts {np.mean([r['contacts'] for r in sub]):.1f} ({time.time() - t0:.0f}s)", flush=True)
    out = os.path.join(ROOT, "results", f"team_{tag}.csv")
    with open(out, "a+", newline="") as fh:       # parallel lanes append to one file: lock, then read the header
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        head = fh.readline()
        fields = next(csv.reader([head])) if head else list(rows[0].keys())   # columns added later are dropped
        fh.seek(0, os.SEEK_END)
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="")
        if not head:
            w.writeheader()
        w.writerows(rows)
        fcntl.flock(fh, fcntl.LOCK_UN)
    return rows


def _plot(world, tr, fused, cfg, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    W, H = cfg.extent
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(np.asarray(world.geom.occ), origin="lower", extent=(0, W, 0, H), cmap="Greys", alpha=0.5)
    NR = tr.rob_pos.shape[1]
    for r in range(NR):
        ax.plot(tr.rob_pos[:, r, 0], tr.rob_pos[:, r, 1], lw=0.8, label=f"robot {r}")
    ga = tr.gt_alive[-1, 0]
    ax.scatter(tr.gt_pos[-1, 0][ga, 0], tr.gt_pos[-1, 0][ga, 1], marker="x", c="k", s=20, label="truth")
    rp = fused.pr_rep[-1]
    ax.scatter(fused.pr_pos[-1][rp, 0], fused.pr_pos[-1][rp, 1], facecolors="none", edgecolors="r", s=40, label="picture")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=6, loc="upper right")
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--roster", default="rov_uneven")
    ap.add_argument("--modes", default="indep,share,joint,voi")
    ap.add_argument("--seeds", default="0:4")
    ap.add_argument("--fresh", action="store_true", help="fresh-window run (seed guard: lumen/run/seedguard.py)")
    ap.add_argument("--t", type=float, default=600.0)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--chan", default="", help="wl_m64 | evologics_s2cr_18_34 | rfd900x | none (default per domain)")
    ap.add_argument("--kappa", type=float, default=1e-3)
    ap.add_argument("--share_every", type=float, default=8.0)
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--tuned", action="store_true")
    ap.add_argument("--tuned_tag", default="", help="results/tuned_<domain>_<tag>.json (as compare.py)")
    ap.add_argument("--battery", type=float, default=None)
    ap.add_argument("--world", default="")
    ap.add_argument("--plots", type=int, default=1)
    ap.add_argument("--nopredict", action="store_true", help="joint/voi without teammate prediction (ablation)")
    a = ap.parse_args()
    s0, s1 = map(int, a.seeds.split(":"))
    __import__("lumen.run.seedguard", fromlist=["x"]).check(range(s0, s1), "teams", a.fresh)
    run(a.roster, a.modes.split(","), list(range(s0, s1)), a.t, a.tag, a.chan, a.kappa, a.share_every, a.sweeps,
        a.chunk, a.tuned, a.battery, json.loads(a.world) if a.world else None, a.plots, not a.nopredict, a.tuned_tag)
