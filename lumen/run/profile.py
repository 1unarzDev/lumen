"""Full-loop throughput profile (owner 2026-12-06: "optimize its simulator heavily for parallel runs").

Runs one batch of E episodes twice (the first run compiles), then a third time with every piece blocked on and timed
(truth step, belief step, capability tables, decision, final trace copy). Counts recompiles after warm-up (any is a
bug) and appends a row to results/perf.csv.

    python -m lumen.run.profile --domain rov --method lumen --envs 16,64 --t 120
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import subprocess
import time

import jax
import jax.numpy as jnp

from ..belief.pmb import BeliefCfg
from ..world import gen
from . import compare as CP
from . import suites
from .runner import make_runner

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PERF = os.path.join(ROOT, "results", "perf.csv")
FIELDS = ["git", "domain", "method", "envs", "t_s", "device", "wall_s", "env_steps_per_s", "truth_s", "belief_s",
          "tables_s", "decide_s", "trace_copy_s", "other_s", "recompiles", "note"]


class _CompileCounter(logging.Handler):
    def __init__(self):
        super().__init__()
        self.n = 0

    def emit(self, record):
        if "ompiling" in record.getMessage():
            self.n += 1


def _git():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return os.environ.get("LUMEN_GIT", "?")       # code synced to a rented box without .git


def profile(domain, method, E, t_max, note=""):
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    suite = suites.real_suite(domain)
    robot = suites.real_robot(domain)
    bc = BeliefCfg()
    pol, params, pinit = CP.method(method, domain, suite, bc, cfg, robot, t_max)
    run = make_runner(cfg, bc, CP.episode_cfg(method, domain, t_max), suite, pol, params, pinit)
    seeds = list(range(E))
    worlds = gen.stack([gen.make_world(cfg, s, t_max=t_max) for s in seeds])
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds) + 1000)
    t0 = time.perf_counter()
    jax.block_until_ready(run(worlds, robot, keys))           # compile
    t_compile = time.perf_counter() - t0
    cc = _CompileCounter()
    lg = logging.getLogger("jax")
    lg.addHandler(cc)
    jax.config.update("jax_log_compiles", True)
    t0 = time.perf_counter()
    jax.block_until_ready(run(worlds, robot, keys))           # steady state, overlapped (the real throughput)
    wall = time.perf_counter() - t0
    prof = {}
    jax.block_until_ready(run(worlds, robot, keys, prof=prof))  # per-stage split (blocking)
    jax.config.update("jax_log_compiles", False)
    lg.removeHandler(cc)
    steps = E * int(round(t_max / cfg.dt))
    try:
        peak = jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 2 ** 30
    except Exception:
        peak = float("nan")
    split = sum(prof.get(k, 0.0) for k in ("truth", "belief", "tables", "decide", "trace_copy"))
    total_blocked = max(split, 1e-9)
    row = dict(git=_git(), domain=domain, method=method, envs=E, t_s=t_max, device=jax.devices()[0].device_kind,
               wall_s=round(wall, 2), env_steps_per_s=round(steps / wall, 1),
               truth_s=round(prof.get("truth", 0), 2), belief_s=round(prof.get("belief", 0), 2),
               tables_s=round(prof.get("tables", 0), 2), decide_s=round(prof.get("decide", 0), 2),
               trace_copy_s=round(prof.get("trace_copy", 0), 2), other_s=round(max(wall - total_blocked, 0), 2),
               recompiles=cc.n, note=(note + "; " if note else "") + f"compile {t_compile:.0f}s; peak {peak:.1f} GiB")
    new = not os.path.exists(PERF)
    with open(PERF, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    per = {k: prof.get(k, 0.0) / max(prof.get("n_" + k, 1), 1) * 1e3 for k in ("truth", "belief", "tables", "decide")}
    print(f"{domain} {method} E={E}: {row['env_steps_per_s']} env-steps/s; blocked split s: truth {row['truth_s']} "
          f"belief {row['belief_s']} tables {row['tables_s']} decide {row['decide_s']} copy {row['trace_copy_s']}; "
          f"ms/call: " + " ".join(f"{k} {v:.1f}" for k, v in per.items()) + f"; recompiles {cc.n}; compile {t_compile:.0f}s; "
          f"peak {peak:.1f} GiB",
          flush=True)
    return row


def compile_profile(domain, method, E, t_max, knobs=None):
    """Compile-time split per jitted piece (first run of a fresh runner): JAX monitoring events for tracing,
    jaxpr->MLIR lowering and XLA backend compile per function name, plus persistent-cache hits/misses. With a warm
    persistent cache (LUMEN_JAX_CACHE) the backend compile becomes a cache read; the hit count shows it."""
    from jax import monitoring
    from jax._src import dispatch
    rec, cnt = {}, {}
    ev = {dispatch.BACKEND_COMPILE_EVENT: "xla", dispatch.JAXPR_TO_MLIR_MODULE_EVENT: "lower",
          dispatch.JAXPR_TRACE_EVENT: "trace"}

    def dur(event, secs, **kw):
        if event in ev:
            k = (kw.get("fun_name", "?"), ev[event])
            rec[k] = rec.get(k, 0.0) + secs

    def cev(event, **kw):
        if "compilation_cache" in event:
            cnt[event.rsplit("/", 1)[-1]] = cnt.get(event.rsplit("/", 1)[-1], 0) + 1
    monitoring.register_event_duration_secs_listener(dur)
    monitoring.register_event_listener(cev)
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    suite = suites.real_suite(domain)
    robot = suites.real_robot(domain)
    bc = CP.belief_cfg(BeliefCfg(), domain, knobs)
    pol, params, pinit = CP.method(method, domain, suite, bc, cfg, robot, t_max)
    params = CP.apply_knobs(params, knobs)
    run = make_runner(cfg, bc, CP.episode_cfg(method, domain, t_max, knobs), suite, pol, params, pinit)
    seeds = list(range(E))
    worlds = gen.stack([gen.make_world(cfg, s, t_max=t_max) for s in seeds])
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds) + 1000)
    t0 = time.perf_counter()
    jax.block_until_ready(run(worlds, robot, keys))
    wall = time.perf_counter() - t0
    tot = lambda n: sum(rec.get((n, s), 0.0) for s in ("trace", "lower", "xla"))
    names = sorted({k[0] for k in rec}, key=lambda n: -tot(n))
    print(f"COMPILE {domain} {method} E={E} t={t_max} knobs={knobs or {}}: first run {wall:.1f}s; "
          f"xla total {sum(v for k, v in rec.items() if k[1] == 'xla'):.1f}s; cache {cnt}", flush=True)
    for n in names:
        if tot(n) > 0.5:
            print(f"  {n:40s} trace {rec.get((n, 'trace'), 0):7.1f}  lower {rec.get((n, 'lower'), 0):7.1f}  "
                  f"xla {rec.get((n, 'xla'), 0):7.1f}", flush=True)
    return wall, rec, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="rov")
    ap.add_argument("--method", default="lumen")
    ap.add_argument("--envs", default="16")
    ap.add_argument("--t", type=float, default=120.0)
    ap.add_argument("--note", default="")
    ap.add_argument("--compile", action="store_true", help="compile-time split per jitted piece only (no perf row)")
    ap.add_argument("--knobs", default="", help="JSON knobs for --compile (a tuning configuration)")
    a = ap.parse_args()
    if a.compile:
        import json
        for E in map(int, a.envs.split(",")):
            compile_profile(a.domain, a.method, E, a.t, json.loads(a.knobs) if a.knobs else None)
        return
    for E in map(int, a.envs.split(",")):
        profile(a.domain, a.method, E, a.t, a.note)


if __name__ == "__main__":
    main()
