"""F0 throughput benchmark: `python -m lumen.sim.bench [--steps N] [--domain water]`.

Reports robot-steps/s (single process, single numba thread recommended) for 4 robots on a 40x40 m map, per medium
band and team, plus peak RSS. JIT compile and LOS build are timed separately and excluded from throughput.
"""
from __future__ import annotations

import argparse
import resource
import time

import numpy as np

from ..params import load_domain
from ..world.scene import make_scene
from .env import Env, TeamSpec


def run(env: Env, steps: int, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    a = env.headlamp_actions()
    n = 0
    t0 = time.perf_counter()
    while n < steps:
        if env.done:
            env.reset()
        a[:, 0] = rng.integers(0, 9, env.N)
        a[:, 2] = env.heading + rng.uniform(-0.5, 0.5, env.N)
        a[:, 3] = rng.integers(0, 4, env.N)
        env.step(a)
        n += 1
    dt = time.perf_counter() - t0
    return n * env.N / dt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--domain", default="water")
    ap.add_argument("--world-hint", action="store_true", help="use the domain world_hint map/cell size")
    ap.add_argument("--bands", default="", help="comma-separated subset of bands")
    args = ap.parse_args(argv)
    d = load_domain(args.domain)
    t0 = time.perf_counter()
    kw = {"domain": d} if args.world_hint else {}
    sc = make_scene("wreck_field", 0, n_wrecks=8, clutter_density=0.5, n_targets=3, **kw)
    _ = sc.grid.los
    t_scene = time.perf_counter() - t0
    mixed = ["LC", "L", "S", "C"] if d.has("sonar") else ["LC", "L", "T", "C"]
    teams = {"LC,LC,LC,LC": ["LC"] * 4, ",".join(mixed): mixed}
    bands = [b for b in d.data["medium_bands"] if not args.bands or b in args.bands.split(",")]
    t0 = time.perf_counter()
    e = Env(sc, TeamSpec.from_codes(teams["LC,LC,LC,LC"], d), d, band=list(d.data["medium_bands"])[0])
    run(e, 5)
    t_jit = time.perf_counter() - t0
    print(f"domain={d.name} map={sc.occ.shape[1] * sc.h:.0f}x{sc.occ.shape[0] * sc.h:.0f} m h={sc.h} "
          f"scene+LOS={t_scene:.2f}s first-env+JIT={t_jit:.2f}s")
    for tname, codes in teams.items():
        for band in bands:
            env = Env(sc, TeamSpec.from_codes(codes, d), d, band=band, seed=1)
            env.t_max = None
            rs = run(env, args.steps)
            print(f"team={tname:12s} band={band:12s} sigma={env.medium[0]:.2f}  {rs:9.0f} robot-steps/s")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"peak RSS {rss:.0f} MB")


if __name__ == "__main__":
    main()
