"""GATE-F2 runner.

  python -m lumen.f2.runner plan --out CELLS.json [--n-main 50 --n-retro 5 --seed 0 --jobs 60]
  python -m lumen.f2.runner --job J --cells CELLS.json --out DIR      (renders job J's chunk -> DIR/f2_jobJ.jsonl)
  python -m lumen.f2.runner pilot --n 10 --out DIR [--bands a,b]      (local pilot: plan + run sequentially)
  python -m lumen.f2.runner analyze DIR [DIR ...] [--json OUT]

One output row per (scene, config): F2 full (volpath, multiple scattering) and F2 single-scatter (max_depth 2)
radiances, F0 radiances (forward-scatter model on, and pure single scatter), timings. The analysis applies the same
camera/noise model to both tiers (f0ref.detect), so rankings differ only through photometry.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


def _limits():
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    try:
        os.nice(int(os.environ.get("LUMEN_F2_NICE", "15")))
    except OSError:
        pass


def run_cell(sc: dict, *, rel_tol: float = 0.03, threads: int = 4, ss: bool = True, time_cap_s: float = 90.0):
    from ..photometry import f0 as ph
    from . import cells as C
    from . import f0ref, render
    from . import scene as S
    S.mi_init(threads=threads)
    m, cam, light, tg, dom = C.band_inputs(sc["band"])
    camp = ph.camera_params(cam, dom.sim.get("ambient_e", 0.0))
    nq = int(dom.sim.get("n_quad", 16))
    rows = []
    for name, geom in C.scene_configs(sc):
        full = render.render_config(geom, m, max_depth=128, rel_tol=rel_tol, time_cap_s=time_cap_s)
        row = {"id": sc["id"], "band": sc["band"], "kind": sc["kind"], "config": name, "tau": sc["tau"],
               "r": sc["r"], "rho": sc["rho"], "theta": sc["theta"], "power_frac": sc["power_frac"],
               "geom": geom, "f2": full}
        if ss:
            row["f2_ss"] = render.render_config(geom, m, max_depth=2, rel_tol=rel_tol, time_cap_s=time_cap_s / 4)
        row["f0"] = f0ref.f0_radiance(geom, m, camp, forward=True, n_quad=nq)
        row["f0_ss"] = f0ref.f0_radiance(geom, m, camp, forward=False, n_quad=64)
        row["f0_q64"] = f0ref.f0_radiance(geom, m, camp, forward=True, n_quad=64)
        row["trunc"] = S.beam_truncation(sc["theta"])
        rows.append(row)
    return rows


def run_job(job: int, cells_path: str, out: str, **kw):
    with open(cells_path) as fh:
        plan = json.load(fh)
    chunk = [c for c in plan["cells"] if c["job"] == job]
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"f2_job{job:04d}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            done = {(json.loads(l)["id"]) for l in fh if l.strip()}
    t0 = time.time()
    for sc in chunk:
        if sc["id"] in done:
            continue
        rows = run_cell(sc, **kw)
        with open(path, "a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"[f2] job {job} {sc['id']} {sum(r['f2']['sec'] + r.get('f2_ss', {}).get('sec', 0) for r in rows):.1f}s",
              flush=True)
    print(f"[f2] job {job} done {len(chunk)} cells in {time.time() - t0:.0f}s", flush=True)


def make_plan(n_main, n_retro, seed, jobs, bands=None, sec_per_cell=None):
    from . import cells as C
    cells = C.plan(n_main, n_retro, seed, bands)
    # deal cells round-robin across jobs, interleaving bands so job durations are similar
    order = sorted(range(len(cells)), key=lambda i: (cells[i]["idx"], cells[i]["band"]))
    for k, i in enumerate(order):
        cells[i]["job"] = k % jobs
    return {"n_cells": len(cells), "jobs": jobs, "seed": seed, "cells": cells,
            "sec_per_cell_est": sec_per_cell or {}}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("plan", "pilot", "analyze"):
        cmd = argv.pop(0)
    else:
        cmd = "run"
    ap = argparse.ArgumentParser(prog="lumen.f2.runner")
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--job", type=int)
    ap.add_argument("--cells")
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--n-main", type=int, default=50)
    ap.add_argument("--n-retro", type=int, default=5)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=60)
    ap.add_argument("--bands")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rel-tol", type=float, default=0.03)
    ap.add_argument("--no-ss", action="store_true")
    a = ap.parse_args(argv)
    bands = a.bands.split(",") if a.bands else None
    if cmd == "plan":
        p = make_plan(a.n_main, a.n_retro, a.seed, a.jobs, bands)
        with open(a.out, "w") as fh:
            json.dump(p, fh)
        print(f"{p['n_cells']} cells over {a.jobs} jobs -> {a.out}")
        return
    if cmd == "analyze":
        from . import metrics
        res = metrics.analyze(metrics.load_rows(a.dirs))
        print(metrics.format_report(res))
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(res, fh, indent=1, default=float)
        return
    _limits()
    kw = dict(rel_tol=a.rel_tol, threads=a.threads, ss=not a.no_ss)
    if cmd == "pilot":
        os.makedirs(a.out, exist_ok=True)
        p = make_plan(a.n, max(1, a.n // 5), a.seed + 1000, 1, bands)   # pilot seeds disjoint from the full set
        cp = os.path.join(a.out, "cells_pilot.json")
        with open(cp, "w") as fh:
            json.dump(p, fh)
        run_job(0, cp, a.out, **kw)
        return
    run_job(a.job, a.cells, a.out, **kw)


if __name__ == "__main__":
    main()
