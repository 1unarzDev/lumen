"""Capture one lumen episode with a read-only hook, for Fig. 1b and Fig. 6 (FIGURES.md §A).

Mirrors lumen.run.compare.run for one (domain, seed, key_offset, method): same suite, robot, BeliefCfg, method(),
tuned knobs (load_tuned / apply_knobs / belief_cfg / episode_cfg) and the split-jit runner. Nothing is fed back: the
step hook only reads (world, rs, sensed, cmd, b) and the epoch hook only copies the belief to the host.

Run from the exported tag (never from ~/lumen), e.g.
    cd /data/lumen/paper_viz/src && systemd-run --user --scope -p MemoryMax=6G nice -n 15 env PYTHONPATH=$PWD \\
      XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 LUMEN_TABLES_CPU=1 \\
      ~/lumen/.venv/bin/python <paper>/viz/capture_episode.py --domain asv --seed 11 --key_offset 1000 --t 300 \\
      [--tuned --tuned_tag mt1] [--phys real] --out /data/lumen/paper_viz/capture/asv_s11_k1000.npz

Output npz: per env step  t, pos, yaw, gaze, lamp_aim, lamp_level (actual), lamp_cmd, det [S, NT] (true-target
detections per sensor slot), tr_r, tr_x, tr_ps, tr_pc, tr_label, tr_seen, gt_pos, gt_alive, gt_cls, lam_sum;
per decision epoch  ep_t, occ (uint8 of the occupancy probability), lam;  plus truth geometry (geom_occ), slot
names, the scored row (auc, HOTA, ...) and the run config.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

import lumen
from lumen.belief.pmb import BeliefCfg
from lumen.run import batch as B
from lumen.run import compare as CP
from lumen.run.runner import make_runner
from lumen.world import gen


def step_hook(world, rs, sensed, cmd, b):
    T = world.targets
    nt = T.gid.shape[0]
    return dict(t=world.t, pos=rs.pos, yaw=rs.yaw, gaze=cmd.gaze, lamp_aim=cmd.lamp_aim, lamp_level=rs.lamp_level,
                lamp_cmd=cmd.lamp_level, cam_pt=rs.cam_pt,
                det=jnp.stack([d.valid[:nt] for d in sensed.dets]),
                tr_r=b.tr.r, tr_x=b.tr.x[:, :2], tr_ps=b.tr.ps, tr_pc=b.tr.pc, tr_label=b.tr.label,
                tr_seen=b.tr.seen, gt_pos=T.pos[:, :2], gt_alive=T.alive,
                gt_cls=jnp.stack([T.phys.shape, T.phys.colour], 1), gt_id=T.gid, lam_sum=b.lam.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="asv")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--key_offset", type=int, default=1000)
    ap.add_argument("--t", type=float, default=300.0)
    ap.add_argument("--method", default="lumen")
    ap.add_argument("--phys", default="real", help="real (suites.real_suite) or stub (compare's default)")
    ap.add_argument("--tuned", action="store_true")
    ap.add_argument("--tuned_tag", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("lumen from", os.path.dirname(lumen.__file__), "backend", jax.default_backend(), flush=True)
    assert "/data/lumen/paper_viz/" in os.path.abspath(lumen.__file__), "run from the exported tag, not ~/lumen"

    domain, t_max = a.domain, a.t
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    suite = CP.suite_for(domain, a.phys)
    if a.phys == "stub":
        robot = B.default_robot(domain)
    else:
        from lumen.run import suites
        robot = suites.real_robot(domain)
    bc0 = BeliefCfg()
    knobs = (CP.load_tuned(domain, a.tuned_tag) if a.tuned else {}).get(a.method, {})
    bc = CP.belief_cfg(bc0, domain, knobs)
    pol, params, pinit = CP.method(a.method, domain, suite, bc, cfg, robot, t_max)
    params = CP.apply_knobs(params, knobs)
    ec = CP.episode_cfg(a.method, domain, t_max, knobs)
    print("knobs", knobs, flush=True)

    epochs = []

    def epoch_hook(ep, b, rs, ctx, ps):
        occ = 1.0 / (1.0 + np.exp(-np.asarray(b.occ[0])))
        epochs.append(dict(ep_t=float(np.asarray(b.t[0])), occ=np.round(occ * 255).astype(np.uint8),
                           lam=np.asarray(b.lam[0], np.float32)))

    run = make_runner(cfg, bc, ec, suite, pol, params, pinit, step_hook=step_hook)
    world = gen.make_world(cfg, a.seed, t_max=t_max)
    worlds = gen.stack([world])
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray([a.seed]) + a.key_offset)
    t0 = time.time()
    b, rs, trs, hk = run(worlds, robot, keys, hook=epoch_hook)
    el = time.time() - t0
    tr = jax.tree.map(lambda x: np.asarray(x)[0], trs)
    sc = B.score(tr, B.D0[domain], domain)
    row = {k: float(v) for k, v in sc.items() if not k.startswith(("curve", "e_grid")) and np.ndim(v) == 0}
    print(f"{domain} {a.method} seed {a.seed} k{a.key_offset}: auc {row['auc']:.4f} HOTA {row['HOTA']:.3f} "
          f"IDF1 {row['IDF1']:.3f} E {row['energy_wh']:.1f} Wh ({el:.0f} s)", flush=True)
    out = {k: np.asarray(v)[0] for k, v in hk.items()}
    for k in ("ep_t", "occ", "lam"):
        out[k] = np.stack([e[k] for e in epochs])
    out["geom_occ"] = np.asarray(worlds.geom.occ[0])
    out["home"] = np.asarray(worlds.home[0])
    out["curve_q"] = np.asarray(sc["curve_q"])
    for k, v in tr._asdict().items():
        out["trace_" + k] = np.asarray(v)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, slots=np.array([s.name for s in suite]), h=cfg.h, nx=cfg.nx, ny=cfg.ny,
                        lam_f=bc.lam_f, dt=cfg.dt, row=json.dumps(row),
                        config=json.dumps(dict(vars(a), knobs=knobs, code=os.path.dirname(lumen.__file__))), **out)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
