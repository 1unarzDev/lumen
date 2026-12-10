"""Occupancy grid and precomputed line-of-sight table (f0_spec §2).

Cell (i, j) has centre x = (j + 0.5) h, y = (i + 0.5) h; flat index k = i * nx + j.
LOS is a bit-packed matrix over flat indices: los[a, b >> 3] bit (b & 7) (ncell x ceil(ncell/8) uint8; 0.3 MB for
a 40x40 map, 12.5 MB for 100x100). Read it with `los_get(los, a, b)` (numba) or `Grid.los_row(a)`. Bits are 1 only
for pairs of free cells within r_max whose centre-to-centre supercover ray crosses no occupied cell. At exact corner
crossings both side cells are tested (conservative: no light leaks through diagonal gaps). The table is symmetric.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _ray_clear(occ, i0, j0, i1, j1):
    """Supercover traversal from centre of (i0,j0) to centre of (i1,j1); True if no occupied cell is crossed."""
    if occ[i0, j0] or occ[i1, j1]:
        return False
    di = i1 - i0
    dj = j1 - j0
    si = 1 if di > 0 else -1
    sj = 1 if dj > 0 else -1
    ni = abs(di)
    nj = abs(dj)
    i = i0
    j = j0
    ix = 0
    jx = 0
    # parametric crossing comparison with integers: next j-boundary at (2*jx+1)/(2*nj), i-boundary (2*ix+1)/(2*ni)
    while ix < ni or jx < nj:
        # compare (2jx+1)*ni vs (2ix+1)*nj
        a = (2 * jx + 1) * ni
        b = (2 * ix + 1) * nj
        if jx < nj and (ix >= ni or a < b):
            j += sj
            jx += 1
        elif ix < ni and (jx >= nj or b < a):
            i += si
            ix += 1
        else:
            # exact corner: both side cells must be free, then step diagonally
            if occ[i + si, j] or occ[i, j + sj]:
                return False
            i += si
            j += sj
            ix += 1
            jx += 1
        if occ[i, j]:
            return False
    return True


@nb.njit(cache=True, inline="always")
def los_get(los, a, b):
    return (los[a, b >> 3] >> (b & 7)) & 1


@nb.njit(cache=True, inline="always")
def _los_set(los, a, b):
    los[a, b >> 3] |= np.uint8(1 << (b & 7))


@nb.njit(cache=True)
def _build_los(occ, r_max_cells2):
    ny, nx = occ.shape
    n = ny * nx
    los = np.zeros((n, (n + 7) // 8), dtype=np.uint8)
    for a in range(n):
        ia = a // nx
        ja = a % nx
        if occ[ia, ja]:
            continue
        _los_set(los, a, a)
        R = int(np.sqrt(r_max_cells2)) + 1
        for b in range(a + 1, min(n, (ia + R + 1) * nx)):
            ib = b // nx
            jb = b % nx
            if occ[ib, jb]:
                continue
            d2 = (ib - ia) * (ib - ia) + (jb - ja) * (jb - ja)
            if d2 > r_max_cells2:
                continue
            if _ray_clear(occ, ia, ja, ib, jb):
                _los_set(los, a, b)
                _los_set(los, b, a)
    return los


class Grid:
    """Occupancy grid with LOS table. `occ` is (ny, nx) bool; h is cell size (m)."""

    def __init__(self, occ: np.ndarray, h: float = 1.0, r_max: float | None = None):
        self.occ = np.ascontiguousarray(occ, dtype=np.bool_)
        self.ny, self.nx = self.occ.shape
        self.h = float(h)
        self.ncell = self.ny * self.nx
        if r_max is None:
            r_max = math.hypot(self.nx, self.ny) * self.h
        self.r_max = float(r_max)
        self._los = None

    @property
    def los(self) -> np.ndarray:
        if self._los is None:
            rc = self.r_max / self.h
            self._los = _build_los(self.occ, int(math.floor(rc * rc + 1e-9)))
        return self._los

    def idx(self, i, j):
        return i * self.nx + j

    def ij(self, k):
        return k // self.nx, k % self.nx

    def center(self, i, j):
        return ((j + 0.5) * self.h, (i + 0.5) * self.h)

    def cell_of(self, x, y):
        return int(math.floor(y / self.h)), int(math.floor(x / self.h))

    def visible(self, a: tuple, b: tuple) -> bool:
        ka, kb = self.idx(*a), self.idx(*b)
        return bool((self.los[ka, kb >> 3] >> (kb & 7)) & 1)

    def los_row(self, a: int) -> np.ndarray:
        """Dense bool LOS row for flat cell a (length ncell)."""
        return np.unpackbits(self.los[a], bitorder="little")[: self.ncell].astype(bool)

    @property
    def free_flat(self) -> np.ndarray:
        return np.flatnonzero(~self.occ.ravel())
