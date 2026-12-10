"""Map quality of a robot's believed occupancy against truth geometry (evaluation only; truth never reaches planners).

Scored region: truth-free cells 8-connected to the robot's home cell (what the robot could reach). Returns
  map_cov  fraction of reachable free cells the belief holds as free (p_occ < 0.3)
  map_f1   F1 of believed-occupied (p_occ > 0.7) against truth-occupied over the boundary band (truth-occupied cells
           adjacent to the reachable region, plus the reachable cells themselves)
The objective is find + identify + map (BRIEF); before 2026-12-06 the map was not scored at all.
"""
from __future__ import annotations

from collections import deque

import numpy as np


def reachable(occ_true, home_ij):
    ny, nx = occ_true.shape
    seen = np.zeros_like(occ_true, bool)
    i0, j0 = home_ij
    if occ_true[i0, j0]:
        return seen
    q = deque([(i0, j0)])
    seen[i0, j0] = True
    while q:
        i, j = q.popleft()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if 0 <= a < ny and 0 <= b < nx and not seen[a, b] and not occ_true[a, b]:
                    seen[a, b] = True
                    q.append((a, b))
    return seen


def map_quality(occ_logodds, occ_true, home_xy, h):
    """occ_logodds: belief [ny, nx]; occ_true: truth bool [ny, nx]; home_xy: (x, y) m; h: cell size m."""
    occ_true = np.asarray(occ_true, bool)
    p = 1.0 / (1.0 + np.exp(-np.asarray(occ_logodds, np.float64)))
    ny, nx = occ_true.shape
    hi = (min(max(int(home_xy[1] / h), 0), ny - 1), min(max(int(home_xy[0] / h), 0), nx - 1))
    R = reachable(occ_true, hi)
    if R.sum() == 0:
        return dict(map_cov=np.nan, map_f1=np.nan)
    cov = float((p[R] < 0.3).mean())
    grow = R.copy()
    grow[1:, :] |= R[:-1, :]
    grow[:-1, :] |= R[1:, :]
    grow[:, 1:] |= R[:, :-1]
    grow[:, :-1] |= R[:, 1:]
    band = grow & (occ_true | R)
    pred = (p > 0.7) & band
    tru = occ_true & band
    tp = float((pred & tru).sum())
    f1 = 2 * tp / max(float(pred.sum() + tru.sum()), 1.0)
    return dict(map_cov=cov, map_f1=f1)
