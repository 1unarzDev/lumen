"""Offline check of the reporting decision (belief/report.py) on saved traces: the reported set does not change what
the robot does, so the rule can be compared on the same episodes. Approximations against the online rule: no q_loc
(the trace has no track covariance) and the undetected count is the raw lam sum (not free-weighted).

    python -m lumen.run.report_rescore --glob 'cuetrace_ct1_asv_*' --domain asv
"""
from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict

import numpy as np

from ..belief.report import best_set_np
from . import batch as B
from .episode import Trace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def rep_decide(tr, kappa=1.0):
    rep = np.zeros_like(tr.pr_rep)
    for k in range(tr.t.shape[0]):
        r = tr.pr_r[k]
        live = r > 1e-3
        p = np.where(live, r * tr.pr_q[k], 0.0)
        rep[k] = best_set_np(p, r[live].sum() + kappa * float(tr.lam_sum[k]))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--domain", default="asv")
    a = ap.parse_args()
    d0 = B.D0[a.domain]
    res = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "tr", a.glob + ".npz"))):
        method = os.path.basename(path).rsplit("_c", 1)[0].split("_")[-1]
        z = np.load(path)
        for e, s in enumerate(z["seeds"]):
            tr = Trace(**{k: z[k][e] for k in Trace._fields if k in z})
            res[method]["base"].append(B.score(tr, d0, a.domain)["auc"])
            for kap in (0.0, 0.5, 1.0):
                sc = B.score(tr._replace(pr_rep=rep_decide(tr, kap)), d0, a.domain)
                res[method][f"dec_k{kap}"].append(sc["auc"])
    for m, d in res.items():
        base = np.array(d["base"])
        print(m, "n", len(base), "base auc", round(base.mean(), 4),
              {k: (round(np.mean(v), 4), round(float(np.mean(np.array(v) - base)), 4)) for k, v in d.items() if k != "base"},
              flush=True)


if __name__ == "__main__":
    main()
