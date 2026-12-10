"""Ceiling of class correctness on saved traces: every reported track within d0 of a true target takes that target's
true class (or only its true colour / only its true shape); positions and the reported set unchanged.
    python tools/cueid/oraclecls.py <tag> <domain> <methods>"""
import glob
import sys
import numpy as np
from lumen.run import batch as B
from lumen.run.episode import Trace

tag, dom = sys.argv[1], sys.argv[2]
d0 = B.D0[dom]


def relabel(tr, which):
    pc = tr.pr_cls.copy()
    for k in range(tr.t.shape[0]):
        ga = tr.gt_alive[k]
        if not ga.any():
            continue
        d = np.linalg.norm(tr.pr_pos[k][:, None, :2] - tr.gt_pos[k][None, :, :2], axis=-1)
        d = np.where(ga[None], d, np.inf)
        j = d.argmin(1)
        ok = (d.min(1) < d0) & tr.pr_rep[k]
        for a in which:
            pc[k, ok, a] = tr.gt_cls[k][j[ok], a]
    return tr._replace(pr_cls=pc)


for m in sys.argv[3].split(","):
    res = {"base": [], "shape": [], "colour": [], "both": []}
    for f in sorted(glob.glob(f"results/tr/cuetrace_{tag}_{dom}_{m}_c*.npz")):
        z = np.load(f)
        for e in range(len(z["seeds"])):
            tr = Trace(**{k: z[k][e] for k in Trace._fields if k in z})
            res["base"].append(B.score(tr, d0, dom)["auc"])
            for nm, w in (("shape", (0,)), ("colour", (1,)), ("both", (0, 1))):
                res[nm].append(B.score(relabel(tr, w), d0, dom)["auc"])
    b = np.array(res["base"])
    print(m, "n", len(b), "base", round(b.mean(), 4),
          {k: round(float(np.mean(np.array(v) - b)), 4) for k, v in res.items() if k != "base"})
