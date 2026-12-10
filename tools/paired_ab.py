"""Paired per-family differences (method A - method B) on auc / auc_e with a bootstrap 95 % CI.
usage: paired.py csv A B [metric ...]   (rows keyed by family, seed; A/B may be csv:method to pair across files)"""
import csv
import sys

import numpy as np


def load(spec):
    path, m = spec.split(":") if ":" in spec else (None, spec)
    return path, m


def rows_of(path):
    return list(csv.DictReader(open(path)))


base = sys.argv[1]
A, B = sys.argv[2], sys.argv[3]
metrics = sys.argv[4:] or ["auc", "auc_e"]
pa, ma = load(A)
pb, mb = load(B)
ra = rows_of(pa or base)
rb = rows_of(pb or base)
fa = {(r["family"] if "family" in r else "dev", r["seed"]): r for r in ra if r["method"] == ma}
fb = {(r["family"] if "family" in r else "dev", r["seed"]): r for r in rb if r["method"] == mb}
keys = sorted(set(fa) & set(fb))
fams = sorted(set(k[0] for k in keys))
rng = np.random.default_rng(0)
allk = []
for f in fams + ["ALL"]:
    ks = [k for k in keys if k[0] == f or f == "ALL"]
    out = [f"{f:18s} n {len(ks):2d}"]
    for met in metrics:
        a = np.array([float(fa[k][met]) for k in ks])
        b = np.array([float(fb[k][met]) for k in ks])
        d = a - b
        bs = rng.choice(d, (4000, len(d))).mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append(f"{met} {a.mean():.4f} vs {b.mean():.4f} d {d.mean():+.4f} [{lo:+.4f},{hi:+.4f}] wins {int((d > 0).sum())}/{int((d != 0).sum())}")
    print("  ".join(out))
