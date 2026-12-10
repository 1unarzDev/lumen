"""Canary cell runner: imports the deps and lumen, runs one short F0 episode with the default planner and one
joint_rh decision, writes canary_<job>.json + metrics.json.

  python -m lumen.cluster.canary_runner --job J --cells cells.json --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    import numba
    import numpy as np
    import scipy
    import yaml
    from lumen.params import load_domain
    from lumen.planners import make_policy
    from lumen.sim import Env, TeamSpec
    from lumen.world import make_scene
    t_imp = time.time() - t0
    W = load_domain("water")
    sc = make_scene("wreck_field", 1000, n_targets=2, clutter_density=0.5, domain=W)
    t1 = time.time()
    env = Env(sc, TeamSpec.from_codes(["LC", "C", "L"], W), W, band="turbid", seed=1000, t_max=300)
    pol = make_policy("headlamp_frontier", {}, 1000)
    pol.reset(env)
    while not env.done:
        env.step(pol.act(env))
    t_ep = time.time() - t1
    env2 = Env(sc, TeamSpec.from_codes(["LC", "C", "L"], W), W, band="turbid", seed=1000, t_max=20)
    pj = make_policy("joint_rh", {}, 1000)
    pj.reset(env2)
    while not env2.done:
        env2.step(pj.act(env2))
    nthreads = int([l for l in open("/proc/self/status") if l.startswith("Threads:")][0].split()[1])
    os.makedirs(a.out, exist_ok=True)
    ok = bool(env.t > 0 and np.isfinite(env.energy).all() and env2.t >= 20)
    res = dict(job=a.job, ttf=float(env.ttf) if np.isfinite(env.ttf) else None, t_end=env.t, ok=ok, import_s=t_imp,
               episode_s=t_ep, total_s=time.time() - t0, host=platform.node(), python=platform.python_version(),
               nproc=os.cpu_count(), threads=nthreads, affinity=len(os.sched_getaffinity(0)),
               versions={m.__name__: getattr(m, "__version__", "?") for m in (np, scipy, numba, yaml)},
               commit=open("COMMIT").read().strip() if os.path.exists("COMMIT") else None)
    json.dump(res, open(os.path.join(a.out, f"canary_{a.job:04d}.json"), "w"), indent=1)
    json.dump(dict(canary_ok=float(ok), import_s=t_imp, episode_s=t_ep, threads=nthreads),
              open(os.path.join(a.out, "metrics.json"), "w"))
    print(json.dumps(res))
    if not ok:
        raise SystemExit("canary failed")


if __name__ == "__main__":
    main()
