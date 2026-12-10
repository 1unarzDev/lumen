"""Sensor-combination ablations: the same methods and seeds with sensors removed or added (BRIEF: how sensors and
lights complement each other). A removed sensor's mount is marked absent, so truth sensing and the robot's own
capability tables both drop it.

    python -m lumen.run.ablate --domain asv --seeds 0:16 --methods lumen,stack --tag dev1 [--variants "a,b"]
    python -m lumen.run.ablate --domain asv --seeds 5256:5320 --fresh --tuned_tag mt1 --tag L4 --key_offset 1000
Writes results/ablate_<domain>_<tag>.csv (or --out; the basename must start with ablate_<domain>), one row per
(variant, method, seed) with key_offset and model_env columns, and prints means. Never appends: an existing output
file is refused. Methods run with their tuned knobs (--tuned_tag, required with --fresh) applied as compare.run does.
Default variants = the plan's L4 set (PLAN_VARIANTS); the extra ones (thermal, boom) are dev-only, by --variants.
"""
from __future__ import annotations

import argparse
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from ..belief import model as M
from ..belief.pmb import BeliefCfg
from ..world import gen
from . import batch as B
from . import compare as CP
from . import seedguard
from . import suites
from .runner import make_runner

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VARIANTS = {
    "asv": {
        "cam+lamp+lidar": dict(),                                    # full (analyze.ABL_FULL)
        "cam+lamp": dict(lidar=False),                               # no lidar
        "cam+lidar (lamp off)": dict(lamp=False),                    # lamp off
        "cam (lamp off)": dict(lidar=False, lamp=False),             # camera only (no lidar, no lamp)
        "lidar only": dict(camera=False, lamp=False),
        "cam+lamp+lidar+thermal": dict(thermal=True),
    },
    "rov": {
        "cam+lamps+sonar": dict(),                                   # full (analyze.ABL_FULL)
        "cam+lamps": dict(sonar=False),                              # sonar off
        "cam+sonar (lamps off)": dict(lamps_on=False),
        "sonar only": dict(camera=False, lamps_on=False),
        "cam+lamps(boom 0.75 m)+sonar": dict(boom_m=0.75),
    },
}
# BENCHMARKS L4: full vs no lidar, lamp off, camera only, lidar only (ASV); full vs sonar off (ROV)
PLAN_VARIANTS = {"asv": ("cam+lamp+lidar", "cam+lamp", "cam+lidar (lamp off)", "cam (lamp off)", "lidar only"),
                 "rov": ("cam+lamps+sonar", "cam+lamps")}
T_DEFAULT = {"asv": 300.0, "rov": 1200.0}


def evaluate(domain, method, robot_kw, seeds, t_max, chunk=16, key_offset=1000, tuned_knobs=None):
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    suite = suites.real_suite(domain, with_thermal=bool(robot_kw.get("thermal", False)))
    robot = suites.real_robot(domain, **robot_kw)
    # the arm's knobs exactly as compare.run applies them (belief cfg, params, episode cfg)
    knobs = CP.knobs_for(tuned_knobs or {}, method)
    bc = CP.belief_cfg(BeliefCfg(), domain, knobs)
    pol, params, pinit = CP.method(method, domain, suite, bc, cfg, robot, t_max)
    params = CP.apply_knobs(params, knobs)
    run = make_runner(cfg, bc, CP.episode_cfg(method, domain, t_max, knobs), suite, pol, params, pinit)
    out = []
    for c0 in range(0, len(seeds), chunk):
        sd = seeds[c0:c0 + chunk]
        worlds = gen.stack([gen.make_world(cfg, s, t_max=t_max) for s in sd])
        keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(sd) + key_offset)
        _, _, trs = run(worlds, robot, keys)
        for e, s in enumerate(sd):
            tr = jax.tree.map(lambda a: a[e], trs)
            sc = B.score(tr, B.D0[domain], domain)
            path = float(np.linalg.norm(np.diff(np.asarray(tr.rob_pos)[:, :2], axis=0), axis=1).sum())
            out.append(dict(seed=s, auc=sc["auc"], auc_e=sc.get("auc_e", np.nan), auc_any=sc.get("auc_any", np.nan),
                            HOTA=sc["HOTA"], IDF1=sc["IDF1"], E=float(tr.energy[-1]), path=path,
                            knobs=json.dumps(knobs, sort_keys=True)))
    return out


def out_path(domain, tag="", out=""):
    """Output CSV; refuses an existing file (fresh rows never mix with dev rows) and a name analyze.py cannot read."""
    if not out and not tag:
        raise SystemExit("ablate: give --tag (results/ablate_<domain>_<tag>.csv) or --out")
    path = out or os.path.join(ROOT, "results", f"ablate_{domain}_{tag}.csv")
    if not os.path.basename(path).startswith(f"ablate_{domain}"):
        raise SystemExit(f"ablate: output basename must start with ablate_{domain} (tools/final/analyze.py glob)")
    if os.path.exists(path) or os.path.exists(path + ".part"):
        raise SystemExit(f"ablate: {path} exists; refusing to overwrite or append (pick a new --tag / --out)")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="asv", choices=("asv", "rov"))
    ap.add_argument("--seeds", default="0:16")
    ap.add_argument("--fresh", action="store_true", help="fresh-window run (seed guard: lumen/run/seedguard.py)")
    ap.add_argument("--t", type=float, default=None, help="mission seconds (default ASV 300, ROV 1200)")
    ap.add_argument("--methods", default="lumen")
    ap.add_argument("--variants", default="", help="comma list (default: the plan's L4 set, PLAN_VARIANTS)")
    ap.add_argument("--tuned_tag", default="", help="read results/tuned_<domain>_<tag>.json (required with --fresh)")
    ap.add_argument("--untuned", action="store_true", help="dev only: method defaults instead of tuned knobs")
    ap.add_argument("--tag", default="", help="output results/ablate_<domain>_<tag>.csv")
    ap.add_argument("--out", default="", help="output CSV path instead of --tag (never appended to)")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--key_offset", type=int, default=1000, help="episode PRNG key = seed + offset (plan streams: "
                    "1000, 2000)")
    a = ap.parse_args(argv)
    s0, s1 = map(int, a.seeds.split(":"))
    seeds = list(range(s0, s1))
    seedguard.check(seeds, "single", a.fresh)
    methods = a.methods.split(",")
    if a.fresh and a.untuned:
        raise SystemExit("--fresh runs use the tuned knobs (drop --untuned)")
    tuned = {} if a.untuned else CP.require_tuned(a.domain, a.tuned_tag, methods, a.fresh)
    path = out_path(a.domain, a.tag, a.out)
    t = a.t if a.t is not None else T_DEFAULT[a.domain]
    names = a.variants.split(",") if a.variants else list(PLAN_VARIANTS[a.domain])
    bad = [v for v in names if v not in VARIANTS[a.domain]]
    if bad:
        raise SystemExit(f"unknown variants {bad}; known: {list(VARIANTS[a.domain])}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    env = M.model_env()
    rows = []
    for v in names:
        for m in methods:
            res = evaluate(a.domain, m, VARIANTS[a.domain][v], seeds, t, chunk=a.chunk, key_offset=a.key_offset,
                           tuned_knobs=tuned)
            for r in res:
                rows.append(dict(variant=v, method=m, domain=a.domain, seed=r["seed"], auc=round(r["auc"], 4),
                                 auc_e=round(r["auc_e"], 4), auc_any=round(r["auc_any"], 4), HOTA=round(r["HOTA"], 4),
                                 IDF1=round(r["IDF1"], 4), E=round(r["E"], 2), path=round(r["path"], 1), t=t,
                                 key_offset=a.key_offset, knobs=r["knobs"], **env))
            CP.write_rows(path, rows)          # whole file rewritten atomically after every (variant, method)
            mean = lambda k: np.mean([r[k] for r in res])
            print(f"{a.domain} {v:30s} {m:14s} auc {mean('auc'):.3f} any {mean('auc_any'):.3f} HOTA {mean('HOTA'):.3f} "
                  f"IDF1 {mean('IDF1'):.3f} E {mean('E'):.1f} path {mean('path'):.0f}", flush=True)
    print("wrote", path)
    return path


if __name__ == "__main__":
    main()
