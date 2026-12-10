"""Shared helpers for the OP-50 / D0115 held-out map families (lumen.world.water_heldout, lumen.world.air_extra).

Code-path rule (counsel OP-50, docs/v2/PLAN_HETERO_REDTEAM.md item 5): the new families share NO generator code or
parameter table with the used families (scene.py, water_extra.py, air.py). They import only the object and contact
model every family uses: the `Scene` container, the LOS `Grid` and the F0 `occlusion_index`. Rasterisers, the
free-space connectivity cut, start / target / clutter placement and RNG salts below are written fresh.

Conventions kept identical to the used families so Env / planners run unchanged: cell (i, j) centre
x = (j + 0.5) h, y = (i + 0.5) h; start cells = the n_start free cells nearest the free cell closest to (n - 3, 2)
(south-west corner); targets drawn from the prior at >= min_start_dist_m (default 0.15 x map side) from the start;
clutter never on a target cell; all contacts lie in free space.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .grid import Grid
from .scene import Scene, occlusion_index

RNG_SALT = 0xD115           # decision row that ordered the held-out maps; distinct from every used family's salt


def rng_for(seed: int, domain_code: int, family_index: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), RNG_SALT, int(domain_code), int(family_index)])


def centres(n: int, h: float):
    c = (np.arange(n) + 0.5) * h
    return np.broadcast_to(c[None, :], (n, n)), np.broadcast_to(c[:, None], (n, n))      # X, Y


def frame(n: int) -> np.ndarray:
    m = np.zeros((n, n), dtype=bool)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = True
    return m


def _window(n, h, cx, cy, r):
    i0, i1 = max(0, int(math.floor((cy - r) / h))), min(n, int(math.floor((cy + r) / h)) + 2)
    j0, j1 = max(0, int(math.floor((cx - r) / h))), min(n, int(math.floor((cx + r) / h)) + 2)
    i0, j0 = min(i0, n), min(j0, n)
    return slice(i0, max(i0, i1)), slice(j0, max(j0, j1))


def stamp_box(mask, h, cx, cy, length, width, ang, value=True):
    """Set cells whose centre lies in the rotated rectangle (centre cx, cy; long axis `length` at angle ang)."""
    n = mask.shape[0]
    si, sj = _window(n, h, cx, cy, 0.5 * math.hypot(length, width) + h)
    yy, xx = np.mgrid[si, sj]
    dx, dy = (xx + 0.5) * h - cx, (yy + 0.5) * h - cy
    ca, sa = math.cos(ang), math.sin(ang)
    inside = (np.abs(dx * ca + dy * sa) <= 0.5 * length) & (np.abs(-dx * sa + dy * ca) <= 0.5 * width)
    mask[si, sj][inside] = value


def stamp_ellipse(mask, h, cx, cy, a, b, ang, value=True):
    n = mask.shape[0]
    si, sj = _window(n, h, cx, cy, max(a, b) + h)
    yy, xx = np.mgrid[si, sj]
    dx, dy = (xx + 0.5) * h - cx, (yy + 0.5) * h - cy
    ca, sa = math.cos(ang), math.sin(ang)
    u, v = dx * ca + dy * sa, -dx * sa + dy * ca
    inside = (u / max(a, 1e-9)) ** 2 + (v / max(b, 1e-9)) ** 2 <= 1.0
    mask[si, sj][inside] = value


def stamp_convex(mask, h, verts, value=True):
    """Convex polygon (vertices in metres, either winding)."""
    n = mask.shape[0]
    P = np.asarray(verts, float)
    cx, cy = P.mean(0)
    r = float(np.max(np.hypot(P[:, 0] - cx, P[:, 1] - cy)))
    si, sj = _window(n, h, cx, cy, r + h)
    yy, xx = np.mgrid[si, sj]
    X, Y = (xx + 0.5) * h, (yy + 0.5) * h
    sgn = None
    inside = np.ones(X.shape, bool)
    for k in range(len(P)):
        (x0, y0), (x1, y1) = P[k], P[(k + 1) % len(P)]
        cr = (x1 - x0) * (Y - y0) - (y1 - y0) * (X - x0)
        if sgn is None:
            area2 = sum((P[q][0] * P[(q + 1) % len(P)][1] - P[(q + 1) % len(P)][0] * P[q][1]) for q in range(len(P)))
            sgn = 1.0 if area2 >= 0 else -1.0
        inside &= sgn * cr >= 0
    mask[si, sj][inside] = value


def smooth_walk(rng, m: int, corr_cells: float, amp: float) -> np.ndarray:
    """Zero-mean 1-D Gaussian-correlated profile of length m with std `amp` (wall / toe roughness)."""
    if amp <= 0 or m <= 0:
        return np.zeros(max(m, 0))
    w = ndimage.gaussian_filter1d(rng.normal(0.0, 1.0, m + 8 * int(corr_cells + 1)), max(corr_cells, 0.5),
                                  mode="wrap")[: m]
    s = w.std()
    return amp * (w - w.mean()) / (s if s > 0 else 1.0)


def keep_connected_free(occ_raw: np.ndarray):
    """Largest 4-connected free component; everything else becomes occupied. Returns (occ, kept_frac)."""
    lab, k = ndimage.label(~occ_raw, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    if k == 0:
        raise ValueError("map has no free cells")
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    keep = int(np.argmax(counts))
    occ = lab != keep
    return occ, float(counts[keep] / max(1, (~occ_raw).sum()))


def near(mask: np.ndarray, free: np.ndarray, dist_m: float, h: float) -> np.ndarray:
    """Free cells within dist_m (centre distance) of any cell of mask."""
    if not mask.any():
        return np.zeros_like(free)
    d = ndimage.distance_transform_edt(~mask) * h
    return free & (d <= dist_m)


def choose(rng, cand: np.ndarray, weight_flat: np.ndarray, m: int) -> np.ndarray:
    if m <= 0 or cand.size == 0:
        return np.zeros(0, dtype=np.int64)
    w = weight_flat[cand].astype(float)
    p = w / w.sum() if w.sum() > 0 else None
    return rng.choice(cand, size=min(int(m), cand.size), replace=False, p=p).astype(np.int64)


def contacts(rng, occ, prior, h, size_m, n_targets, min_start_dist_m, n_start, clutter_groups):
    """Start cells, targets and clutter in free space.

    clutter_groups: list of (count, bias map (n, n) float >= 0). Groups are drawn in order without replacement and
    never on a target cell. Returns (start, targets, clutter, group_sizes)."""
    n = occ.shape[0]
    free = ~occ
    fi, fj = np.nonzero(free)
    s0 = int(np.argmin((fi - (n - 3)) ** 2 + (fj - 2) ** 2))
    order = np.argsort((fi - fi[s0]) ** 2 + (fj - fj[s0]) ** 2, kind="stable")[:n_start]
    start = np.stack([fi[order], fj[order]], 1).astype(np.int64)
    md = 0.15 * size_m if min_start_dist_m is None else float(min_start_dist_m)
    ii, jj = np.divmod(np.arange(n * n), n)
    pw = prior.ravel() * ((((ii - fi[s0]) ** 2 + (jj - fj[s0]) ** 2) * h * h) >= md * md)
    pw = pw / pw.sum()
    tflat = rng.choice(n * n, size=int(n_targets), replace=False, p=pw).astype(np.int64)
    targets = np.stack(np.divmod(tflat, n), 1).astype(np.int64)
    cand = np.setdiff1d(np.flatnonzero(free.ravel()), tflat)
    picked, sizes = [], []
    for m, bias in clutter_groups:
        got = choose(rng, cand, np.asarray(bias, float).ravel(), m)
        picked.append(got)
        sizes.append(int(got.size))
        cand = np.setdiff1d(cand, got)
    cflat = np.concatenate(picked) if picked else np.zeros(0, np.int64)
    clutter = np.stack(np.divmod(cflat, n), 1).astype(np.int64) if cflat.size else np.zeros((0, 2), np.int64)
    return start, targets, clutter, sizes


def make_scene_obj(occ, prior, targets, clutter, start, h, family, params, seed, target_class, occlusion_r, r_max,
                   index: bool) -> Scene:
    grid = Grid(occ, h, r_max=r_max)
    sc = Scene(occ=occ, prior=prior, targets=targets, clutter=clutter, start=start, h=h, generator=family,
               params=params, seed=int(seed), target_class=target_class, occlusion_r=occlusion_r, grid=grid)
    if index:
        sc.occlusion_index = occlusion_index(sc, occlusion_r)
    return sc
