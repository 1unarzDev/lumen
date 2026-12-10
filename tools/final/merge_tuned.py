"""Merge split tuning runs: results/tune_<domain>_<tag>*.csv -> results/tuned_<domain>_<tag>.json (best objective per
method over every config evaluated; same default + n configs per method as one process would draw).

    python tools/final/merge_tuned.py --domain asv --tag mt1
"""
import argparse
import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--objective", default="mix")
    ap.add_argument("--n_eval", type=int, default=9, help="evaluations per method (default + 8 configs)")
    ap.add_argument("--allow_partial", action="store_true", help="dev only: write even if a method is short")
    ap.add_argument("--model_env", default="", help="JSON of model_env() recorded by the tuning processes")
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", f"tune_{a.domain}_{a.tag}_*.csv"))):
        rows += list(csv.DictReader(open(f)))
    if not rows:
        raise SystemExit(f"no tune_{a.domain}_{a.tag}_*.csv in results/: nothing written")
    best, n = {}, {}
    for r in rows:
        m, obj = r["method"], float(r["obj"])
        n[m] = n.get(m, 0) + 1
        if m not in best or obj > best[m]["obj"]:
            best[m] = dict(knobs=json.loads(r["knobs"]), obj=obj, objective=a.objective, seeds=r["seeds"])
    want = ("lumen", "hernandez", "stack", "frontier", "lawn")
    bad = [f"{m}: {n.get(m, 0)}" for m in want if n.get(m, 0) != a.n_eval]
    if bad and not a.allow_partial:
        raise SystemExit(f"equal budget broken (want n_eval {a.n_eval} for every method): {bad}; nothing written")
    env = json.loads(a.model_env) if a.model_env else {}
    for m in best:
        best[m].update(n_eval=n[m], **env)
    out = os.path.join(ROOT, "results", f"tuned_{a.domain}_{a.tag}.json")
    import sys
    sys.path.insert(0, ROOT)
    from lumen.run import tune as TU
    for m, b in sorted(best.items()):
        print(f"{a.domain} {m:10s} n {b['n_eval']:2d} obj {b['obj']:.4f} {b['knobs']}")
        # grid-edge check (DATA_LOOP 3.2): a numeric knob at the end of its grid axis is flagged; every method's flagged
        # axes then get the same extension round (tune --knobs-edge) before the fresh window
        grid = dict(TU.GRIDS.get(m, {}))
        if a.domain == "rov":
            grid.update({k: v for k, v in TU.ROV_OVERRIDE.items() if k in grid})
            if m != "lumen":
                grid["altitude"] = TU.ALT
        edges = [k for k, v in b["knobs"].items() if k in grid and len(grid[k]) > 2
                 and float(v) in (float(min(grid[k])), float(max(grid[k])))]
        b["edges"] = edges
        if edges:
            print(f"   EDGE: {edges}")
    json.dump(best, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
