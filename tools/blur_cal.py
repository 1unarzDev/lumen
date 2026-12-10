"""Camera calibration by camera rotation rate from a predcheck CSV: n-weighted predicted pD vs realised detection rate
per w_ex group.   usage: python tools/blur_cal.py results/predcheck_asv_<tag>.csv"""
import csv
import sys
from collections import defaultdict

for path in sys.argv[1:]:
    acc = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for r in csv.DictReader(open(path)):
        if r["group"] == "w_ex" and r["sensor"] == "cam":
            a = acc[r["value"]]
            n = int(r["n"])
            a[0] += float(r["pred"]) * n
            a[1] += float(r["realised"]) * n
            a[2] += float(r["truth"]) * n
            a[3] += n
    print(path)
    for k in sorted(acc, key=lambda s: float(s.split("-")[0])):
        p, q, t, n = acc[k]
        print(f"  cam w_ex {k:8s} n {n:7d}  predicted {p / n:.3f}  truth {t / n:.3f}  realised {q / n:.3f}  "
              f"pred/real {p / max(q, 1e-9):.2f}")
