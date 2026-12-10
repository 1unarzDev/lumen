"""Offline: suppress reports whose MAP-class confidence pr_q is below tau (the robot's behaviour is unchanged, only
the reported set), on saved cuetrace traces. Paired over seeds.
    python tools/cueid/qthr.py <tag> <domain> <methods>"""
import glob
import sys
import numpy as np
from lumen.run import batch as B
from lumen.run.episode import Trace

tag, dom = sys.argv[1], sys.argv[2]
d0 = B.D0[dom]
TAUS = (0.5, 0.7, 0.8, 0.9, 0.95)
for m in sys.argv[3].split(","):
    base, alt = [], {t: [] for t in TAUS}
    hb, ha = [], {t: [] for t in TAUS}
    for f in sorted(glob.glob(f"results/tr/cuetrace_{tag}_{dom}_{m}_c*.npz")):
        z = np.load(f)
        for e in range(len(z["seeds"])):
            tr = Trace(**{k: z[k][e] for k in Trace._fields if k in z})
            s = B.score(tr, d0, dom)
            base.append(s["auc"]); hb.append(s["HOTA"])
            for t in TAUS:
                s2 = B.score(tr._replace(pr_rep=tr.pr_rep & (tr.pr_q >= t)), d0, dom)
                alt[t].append(s2["auc"]); ha[t].append(s2["HOTA"])
    base = np.array(base)
    print(f"--- {m} n {len(base)} base auc {base.mean():.4f} HOTA {np.mean(hb):.4f}")
    rng = np.random.default_rng(0)
    for t in TAUS:
        d = np.array(alt[t]) - base
        bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
        print(f"  q >= {t:.2f}: auc {np.mean(alt[t]):.4f} d {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"
              f"  HOTA d {np.mean(np.array(ha[t]) - np.array(hb)):+.4f}")
