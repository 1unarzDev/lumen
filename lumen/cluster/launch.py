"""Box-side launcher: bound this job's threads, log a pre-flight line, then run the cell runner as __main__.

  python -m lumen.cluster.launch RUNNER_MODULE [runner args...]

Why: XLA (tsl MaxParallelism), LLVM (numba's compiler thread pool) and OpenMP size their pools from the CPUs the
process may run on (sched_getaffinity), not from OMP_NUM_THREADS. With 1-core py_command slots on a 64-128-core box,
dozens of jobs each spawning ~2x128 threads hit the container pid limit ("pthread_create failed: Resource
temporarily unavailable", aborts in jax). Pinning the process to $LUMEN_THREADS cores before anything imports
makes every pool size itself to that many cores. The slot is chosen from $CRANE_ISOLATION_ID (unique per running
job on a worker), so concurrent jobs get disjoint cores when the box has enough of them.
"""
from __future__ import annotations

import atexit
import os
import runpy
import sys
import threading


def _threads():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("Threads:"):
                return int(line.split()[1])
    except OSError:
        pass
    return threading.active_count()


def _pids_max():
    for p in ("/sys/fs/cgroup/pids.max", "/sys/fs/cgroup/pids/pids.max"):
        try:
            return open(p).read().strip()
        except OSError:
            pass
    return "?"


def pin():
    th = os.environ.get("LUMEN_THREADS", "1")
    try:
        avail = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None, 0
    n = len(avail) if th in ("", "all") else max(1, min(int(th), len(avail)))
    if n >= len(avail):
        return avail, len(avail)
    slots = len(avail) // n
    slot = int(os.environ.get("CRANE_ISOLATION_ID", os.getpid())) % slots
    cpus = avail[slot * n:(slot + 1) * n]
    os.sched_setaffinity(0, cpus)
    return cpus, len(avail)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cpus, host = pin()
    try:
        import resource
        nproc = resource.getrlimit(resource.RLIMIT_NPROC)[0]
    except Exception:
        nproc = "?"
    print(f"LUMEN-PREFLIGHT threads={_threads()} active={threading.active_count()} "
          f"affinity={len(os.sched_getaffinity(0))} cpus={cpus[:8] if cpus else None} host_cpus={host} "
          f"cpu_count={os.cpu_count()} LUMEN_THREADS={os.environ.get('LUMEN_THREADS')} "
          f"CRANE_CPUS={os.environ.get('CRANE_CPUS')} iso={os.environ.get('CRANE_ISOLATION_ID')} "
          f"ulimit_u={nproc} pids.max={_pids_max()}", flush=True)
    atexit.register(lambda: print(f"LUMEN-EXIT threads={_threads()}", flush=True))
    runner = sys.argv[1]
    sys.argv = [runner] + sys.argv[2:]
    runpy.run_module(runner, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
