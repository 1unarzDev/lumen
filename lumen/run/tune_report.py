"""Post-hoc tuning of each method's picture-reporting rule (SYSTEM.md D11: each method tunes its threshold).

The reporting rule (existence r >= report_r and r * q >= report_rq, q = MAP-class confidence) does not change what a
robot does, only what it reports, so it is tuned from saved traces (results/tr/<tag>_<domain>_<method>_c*.npz) on the
same grid for every method (equal tuning budget):

    python -m lumen.run.tune_report --tag real3 --domain asv
Writes results/<tag>_<domain>_report_tuning.csv. Tune on one seed range and score on another (no peeking): the
default splits the saved seeds into halves (tune on the first, report on the second).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np

from . import batch as B
from .episode import Trace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRID_R = (0.3, 0.5, 0.7, 0.9)
GRID_RQ = (0.05, 0.1, 0.2, 0.35, 0.5)


def load(tag, domain):
    out = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "tr", f"{tag}_{domain}_*_c*.npz"))):
        method = os.path.basename(path)[len(f"{tag}_{domain}_"):].rsplit("_c", 1)[0]
        z = np.load(path)
        for e, s in enumerate(z["seeds"]):
            out[method].append((int(s), Trace(**{k: z[k][e] for k in Trace._fields if k in z})))
    return out


def rescore(tr, d0, domain, report_r, report_rq):
    rep = (tr.pr_r >= report_r) & (tr.pr_r * tr.pr_q >= report_rq)
    return B.score(tr._replace(pr_rep=rep), d0, domain)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--domain", default="asv")
    a = ap.parse_args()
    d0 = B.D0[a.domain]
    data = load(a.tag, a.domain)
    rows = []
    for method, items in data.items():
        items.sort(key=lambda x: x[0])
        half = len(items) // 2
        tune, test = items[:half], items[half:]
        best, best_v = None, -1.0
        for rr in GRID_R:
            for rq in GRID_RQ:
                v = np.mean([rescore(tr, d0, a.domain, rr, rq)["auc"] for _, tr in tune])
                if v > best_v:
                    best, best_v = (rr, rq), v
        test_sc = [rescore(tr, d0, a.domain, *best) for _, tr in test]
        dflt_sc = [B.score(tr, d0, a.domain) for _, tr in test]
        row = dict(method=method, report_r=best[0], report_rq=best[1], tune_auc=round(best_v, 4),
                   test_auc=round(float(np.mean([s["auc"] for s in test_sc])), 4),
                   test_auc_default=round(float(np.mean([s["auc"] for s in dflt_sc])), 4),
                   test_HOTA=round(float(np.mean([s["HOTA"] for s in test_sc])), 4),
                   test_IDF1=round(float(np.mean([s["IDF1"] for s in test_sc])), 4),
                   n_tune=len(tune), n_test=len(test))
        rows.append(row)
        print(row, flush=True)
    out = os.path.join(ROOT, "results", f"{a.tag}_{a.domain}_report_tuning.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
