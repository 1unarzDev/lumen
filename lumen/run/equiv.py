"""Equivalence harness for speed work: speed must not change results (simspeed brief 2026-12-06).

    python -m lumen.run.equiv save  --tag pre_speed      # reference on this device
    python -m lumen.run.equiv check --ref pre_speed      # after a change: per-array differences vs the reference

Fixed small suite: ASV seeds 0-3 (120 s; lumen, stack) and ROV seeds 0-3 (240 s; lumen, lawn). Saves the per-step
trace arrays and the scored metrics to results/equiv/<tag>_<device>.npz. Integer/boolean arrays must match exactly;
float arrays report max |diff|. A reference is only comparable on the same device kind (float reduction order).
"""
from __future__ import annotations

import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np

from ..belief.pmb import BeliefCfg
from ..world import gen
from . import batch as B
from . import compare as CP
from . import suites
from .runner import make_runner

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUITE = (("asv", 120.0, ("lumen", "stack")), ("rov", 240.0, ("lumen", "lawn")))
SEEDS = (0, 1, 2, 3)
KEYS = ("rob_pos", "pr_rep", "pr_pos", "pr_cls", "pr_r", "gt_pos", "gt_alive", "lam_sum", "energy", "n_det", "n_fa",
        "goal_m", "bump", "n_bad")
METRICS = ("auc", "HOTA", "IDF1")


def collect():
    out = {}
    for domain, t_max, methods in SUITE:
        cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
        suite = suites.real_suite(domain)
        robot = suites.real_robot(domain)
        bc = BeliefCfg()
        worlds = gen.stack([gen.make_world(cfg, s, t_max=t_max) for s in SEEDS])
        keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(SEEDS) + 1000)
        for m in methods:
            pol, params, pinit = CP.method(m, domain, suite, bc, cfg, robot, t_max)
            run = make_runner(cfg, bc, CP.episode_cfg(m, domain, t_max), suite, pol, params, pinit)
            _, _, trs = run(worlds, robot, keys)
            for k in KEYS:
                if hasattr(trs, k):
                    out[f"{domain}/{m}/{k}"] = np.asarray(getattr(trs, k))
            for e, s in enumerate(SEEDS):
                sc = B.score(jax.tree.map(lambda a: a[e], trs), B.D0[domain], domain)
                for k in METRICS:
                    out.setdefault(f"{domain}/{m}/metric_{k}", []).append(sc[k])
            print(f"{domain} {m}: auc " + " ".join(f"{v:.4f}" for v in out[f'{domain}/{m}/metric_auc']), flush=True)
    return {k: np.asarray(v) for k, v in out.items()}


def _path(tag):
    dev = jax.devices()[0].device_kind.replace(" ", "_")
    return os.path.join(ROOT, "results", "equiv", f"{tag}_{dev}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("save", "check"))
    ap.add_argument("--tag", default="ref")
    ap.add_argument("--ref", default="ref")
    ap.add_argument("--tol", type=float, default=1e-4, help="float tolerance (relative to array scale)")
    a = ap.parse_args()
    cur = collect()
    if a.mode == "save":
        os.makedirs(os.path.dirname(_path(a.tag)), exist_ok=True)
        np.savez_compressed(_path(a.tag), **cur)
        print("saved", _path(a.tag))
        return
    ref = dict(np.load(_path(a.ref)))
    bad = 0
    for k in sorted(ref):
        r, c = ref[k], cur.get(k)
        if c is None or c.shape != r.shape:
            print(f"SHAPE  {k}: ref {r.shape} cur {None if c is None else c.shape}")
            bad += 1
            continue
        if r.dtype.kind in "biu":
            n = int((r != c).sum())
            if n:
                print(f"DIFF   {k}: {n} of {r.size} entries differ")
                bad += 1
        else:
            d = float(np.nanmax(np.abs(r - c))) if r.size else 0.0
            scale = float(np.nanmax(np.abs(r))) if r.size else 1.0
            if d > a.tol * max(scale, 1.0):
                print(f"DIFF   {k}: max |diff| {d:.3g} (scale {scale:.3g})")
                bad += 1
    print("EQUIVALENT" if bad == 0 else f"{bad} arrays differ")


if __name__ == "__main__":
    main()
