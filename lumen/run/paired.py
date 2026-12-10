"""Paired A/B over seeds x random streams with bootstrap 95 % CIs.

    python -m lumen.run.paired --a 'L_view_k*_asv.csv:lumen' --b 'L_base_k*_asv.csv:lumen' [--metrics auc,auc_e,...]
Globs are under results/. Rows pair on (seed, stream); the stream is the _k<offset> part of the file name (or a
key_offset column).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
METRICS = ("auc", "auc_e", "auc_any", "HOTA", "IDF1", "energy_wh", "lat_det_id")


def load(spec):
    pat, method = spec.rsplit(":", 1)
    out = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "results", pat))):
        m = re.search(r"_k(\d+)", os.path.basename(path))
        for r in csv.DictReader(open(path)):
            if r["method"] != method:
                continue
            ko = r.get("key_offset") or (m.group(1) if m else "0")
            out[(int(r["seed"]), str(ko))] = r
    return out


def boot(d, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ratio_boot(ea, na, eb, nb, n=4000, seed=0):
    """Ratio-of-sums metric (energy per identification held at the end), paired resampling of seeds x streams."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ea), (n, len(ea)))
    r = lambda e, c, i: e[i].sum(-1) / np.maximum(c[i].sum(-1), 1e-9)
    d = r(ea, na, idx) - r(eb, nb, idx)
    full = np.arange(len(ea))
    return float(r(ea, na, full) - r(eb, nb, full)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def compare(a, b, metrics=METRICS):
    A, Bm = load(a), load(b)
    keys = sorted(set(A) & set(Bm))
    res = {}
    for k in metrics:
        if k == "e_per_id":          # cuetrace summaries: energy (Wh) / identifications held at the end
            try:
                ea, na = (np.array([float(A[x][c]) for x in keys]) for c in ("energy", "n_id_end"))
                eb, nb = (np.array([float(Bm[x][c]) for x in keys]) for c in ("energy", "n_id_end"))
            except (KeyError, ValueError):
                continue
            res[k] = (ea.sum() / max(na.sum(), 1e-9), eb.sum() / max(nb.sum(), 1e-9)) + ratio_boot(ea, na, eb, nb)
            continue
        try:
            d = np.array([float(A[x][k]) - float(Bm[x][k]) for x in keys])
            va = np.array([float(A[x][k]) for x in keys])
            vb = np.array([float(Bm[x][k]) for x in keys])
        except (KeyError, ValueError):
            continue
        ok = np.isfinite(d)
        if ok.sum() < 2:
            continue
        res[k] = (float(np.nanmean(va)), float(np.nanmean(vb))) + boot(d[ok])
    return len(keys), res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--metrics", default=",".join(METRICS))
    x = ap.parse_args()
    n, res = compare(x.a, x.b, x.metrics.split(","))
    print(f"A = {x.a}   B = {x.b}   pairs {n}")
    for k, (ma, mb, d, lo, hi) in res.items():
        print(f"  {k:12s} A {ma:8.4f}  B {mb:8.4f}  A-B {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
