"""Seeded scene generators and the occlusion index (f0_spec §2, §5).

Generators: open, wreck_field, harbour, rooms, cave. Each returns a `Scene` with occ, prior, targets, clutter,
start cells, occlusion_index, generator name and params. Occlusion level is driven by a generator parameter
(see `OCCLUSION_KNOB`): wreck_field n_wrecks, harbour n_hulls, rooms room_m (smaller = more occluded), cave fill.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numba as nb
import numpy as np
from scipy import ndimage

from .grid import Grid, los_get

OCCLUSION_KNOB = {"open": None, "wreck_field": "n_wrecks", "harbour": "n_hulls", "rooms": "room_m",
                  "cave": "fill"}


@dataclass
class Scene:
    occ: np.ndarray                 # (ny, nx) bool
    prior: np.ndarray               # (ny, nx) float, sums to 1 over free cells
    targets: np.ndarray             # (K, 2) int cells (i, j)
    clutter: np.ndarray             # (M, 2) int cells
    start: np.ndarray               # (S, 2) int cells
    h: float
    generator: str
    params: dict
    seed: int
    target_class: str = "dark"
    occlusion_index: float = float("nan")
    occlusion_r: float = 10.0
    grid: Grid = field(default=None, repr=False)

    @property
    def shape(self):
        return self.occ.shape

    def describe(self) -> dict:
        return {"generator": self.generator, "params": self.params, "seed": self.seed, "h": self.h,
                "shape": list(self.occ.shape), "n_targets": int(len(self.targets)),
                "n_clutter": int(len(self.clutter)), "target_class": self.target_class,
                "occlusion_index": self.occlusion_index, "occlusion_r": self.occlusion_r}


# ----------------------------------------------------------------------------------------------------------
# occlusion index
# ----------------------------------------------------------------------------------------------------------
@nb.njit(cache=True)
def _hiddenness(occ, los, r2):
    ny, nx = occ.shape
    n = ny * nx
    out = np.zeros(n)
    for a in range(n):
        ia = a // nx
        ja = a % nx
        if occ[ia, ja]:
            continue
        tot = 0
        hid = 0
        R = int(math.sqrt(r2)) + 1
        for ib in range(max(0, ia - R), min(ny, ia + R + 1)):
            for jb in range(max(0, ja - R), min(nx, ja + R + 1)):
                if occ[ib, jb]:
                    continue
                d2 = (ib - ia) ** 2 + (jb - ja) ** 2
                if d2 == 0 or d2 > r2:
                    continue
                tot += 1
                if los_get(los, a, ib * nx + jb) == 0:
                    hid += 1
        if tot > 0:
            out[a] = hid / tot
    return out


def hiddenness_map(scene_or_grid, r: float = 10.0) -> np.ndarray:
    g = scene_or_grid.grid if isinstance(scene_or_grid, Scene) else scene_or_grid
    if g.r_max < r:
        raise ValueError("grid LOS r_max smaller than occlusion radius")
    rc = r / g.h
    return _hiddenness(g.occ, g.los, int(math.floor(rc * rc + 1e-9))).reshape(g.occ.shape)


def occlusion_index(scene: Scene, r: float = 10.0) -> float:
    """Prior-weighted mean over free cells of the fraction of free cells within r from which the cell is hidden."""
    hm = hiddenness_map(scene, r)
    p = scene.prior
    return float((hm * p).sum() / max(p.sum(), 1e-300))


# ----------------------------------------------------------------------------------------------------------
# generators (return occ only; make_scene adds the rest)
# ----------------------------------------------------------------------------------------------------------
def _border(n_y, n_x):
    occ = np.zeros((n_y, n_x), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    return occ


def _rect(occ, cy, cx, length, width, ang, h):
    """Rasterise a rotated rectangle (metres) into occ."""
    ny, nx = occ.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    X = (xx + 0.5) * h - cx
    Y = (yy + 0.5) * h - cy
    u = X * math.cos(ang) + Y * math.sin(ang)
    v = -X * math.sin(ang) + Y * math.cos(ang)
    occ |= (np.abs(u) <= length / 2) & (np.abs(v) <= width / 2)


def _debris(occ, rng, n, h, size=(1, 2)):
    ny, nx = occ.shape
    for _ in range(int(n)):
        s = int(rng.integers(size[0], size[1] + 1))
        i = int(rng.integers(1, ny - s - 1))
        j = int(rng.integers(1, nx - s - 1))
        occ[i:i + s, j:j + s] = True


def gen_open(rng, ny, nx, h):
    return _border(ny, nx)


def gen_wreck_field(rng, ny, nx, h, n_wrecks=6, wreck_len=(6.0, 14.0), wreck_w=(2.0, 4.0), n_debris=8):
    occ = _border(ny, nx)
    W, H = nx * h, ny * h
    for _ in range(int(n_wrecks)):
        L = rng.uniform(*wreck_len)
        w = rng.uniform(*wreck_w)
        _rect(occ, rng.uniform(0.15, 0.9) * H, rng.uniform(0.15, 0.9) * W, L, w, rng.uniform(0, math.pi), h)
    _debris(occ, rng, n_debris, h)
    return occ


def gen_harbour(rng, ny, nx, h, n_piers=3, pier_len=(0.35, 0.6), n_hulls=4, n_debris=10):
    occ = _border(ny, nx)
    occ[: max(2, ny // 14), :] = True  # quay wall along the top
    W, H = nx * h, ny * h
    xs = np.linspace(0.15, 0.85, int(n_piers)) * W if n_piers > 0 else []
    pier_x = []
    for x in xs:
        x = x + rng.uniform(-0.04, 0.04) * W
        L = rng.uniform(*pier_len) * H
        j0 = int(x / h)
        occ[: int(L / h), max(1, j0 - 1): j0 + 1] = True
        pier_x.append((x, L))
    for _ in range(int(n_hulls)):
        if pier_x and rng.random() < 0.7:
            x, L = pier_x[int(rng.integers(len(pier_x)))]
            side = 1 if rng.random() < 0.5 else -1
            hl = rng.uniform(5.0, 10.0)
            _rect(occ, rng.uniform(0.15 * H, max(0.2 * H, L)), x + side * rng.uniform(2.5, 3.5), hl,
                  rng.uniform(2.0, 3.0), math.pi / 2, h)
        else:
            _rect(occ, rng.uniform(0.3, 0.9) * H, rng.uniform(0.1, 0.9) * W, rng.uniform(5.0, 10.0),
                  rng.uniform(2.0, 3.0), rng.uniform(0, math.pi), h)
    _debris(occ, rng, n_debris, h)
    return occ


def gen_rooms(rng, ny, nx, h, room_m=8.0, door_m=2.0, p_merge=0.15, n_debris=4):
    occ = _border(ny, nx)
    step = max(3, int(round(room_m / h)))
    door = max(1, int(round(door_m / h)))
    rows = list(range(step, ny - 1, step))
    cols = list(range(step, nx - 1, step))
    for i in rows:
        occ[i, :] = True
    for j in cols:
        occ[:, j] = True
    edges_i = [0] + rows + [ny - 1]
    edges_j = [0] + cols + [nx - 1]
    # doors in each wall segment between neighbouring rooms
    for i in rows:
        for a, b in zip(edges_j[:-1], edges_j[1:]):
            if b - a - 1 <= door:
                occ[i, a + 1:b] = False
                continue
            if rng.random() < p_merge:
                occ[i, a + 1:b] = False
            else:
                d0 = int(rng.integers(a + 1, b - door + 1))
                occ[i, d0:d0 + door] = False
    for j in cols:
        for a, b in zip(edges_i[:-1], edges_i[1:]):
            if b - a - 1 <= door:
                occ[a + 1:b, j] = False
                continue
            if rng.random() < p_merge:
                occ[a + 1:b, j] = False
            else:
                d0 = int(rng.integers(a + 1, b - door + 1))
                occ[d0:d0 + door, j] = False
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    _debris(occ, rng, n_debris, h)
    return occ


def gen_cave(rng, ny, nx, h, fill=0.45, iters=5):
    occ = rng.random((ny, nx)) < fill
    k = np.ones((3, 3), dtype=int)
    for _ in range(int(iters)):
        nb_ = ndimage.convolve(occ.astype(int), k, mode="constant", cval=1)
        occ = nb_ >= 5
    occ |= _border(ny, nx)
    return occ


GENERATORS = {"open": gen_open, "wreck_field": gen_wreck_field, "harbour": gen_harbour, "rooms": gen_rooms,
              "cave": gen_cave}


def _largest_component(occ):
    lab, n = ndimage.label(~occ, structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    if n == 0:
        raise ValueError("scene has no free cells")
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = 1 + int(np.argmax(sizes))
    return lab != keep


def make_scene(gen: str, seed: int, size_m: float | None = None, h: float | None = None, n_targets: int = 1,
               clutter_density: float = 0.5, prior: str = "uniform", target_class: str = "dark",
               occlusion_r: float = 10.0, min_start_dist_m: float = 5.0, n_start: int = 8,
               r_max: float | None = None, domain=None, **kw) -> Scene:
    """Build a seeded scene.

    gen: one of GENERATORS. kw: generator parameters (see gen_* signatures).
    prior: 'uniform' or 'structure' (mass x3 on free cells adjacent to occluders, i.e. near wrecks/walls).
    clutter_density: false-alarm objects per 100 m^2 of free area.
    size_m / h default to the domain's world_hint (map_m, cell_m) when `domain` (DomainProfile or name) is given,
    else 40 m and 1 m. r_max: LOS table radius (default: whole map).
    """
    if domain is not None:
        from ..params import load_domain
        dom = load_domain(domain) if isinstance(domain, str) else domain
        wh = dom.data.get("world_hint") or {}
        size_m = float(wh.get("map_m", 40.0)) if size_m is None else size_m
        h = float(wh.get("cell_m", 1.0)) if h is None else h
    size_m = 40.0 if size_m is None else float(size_m)
    h = 1.0 if h is None else float(h)
    if gen not in GENERATORS:
        raise KeyError(f"unknown generator {gen!r}")
    rng = np.random.default_rng(seed)
    n = int(round(size_m / h))
    occ = GENERATORS[gen](rng, n, n, h, **kw)
    occ = _largest_component(occ)
    free = ~occ
    if prior == "uniform":
        w = free.astype(float)
    elif prior == "structure":
        adj = ndimage.binary_dilation(occ, structure=np.ones((3, 3))) & free
        w = free * (1.0 + 2.0 * adj)
    else:
        raise KeyError(prior)
    w = w / w.sum()
    # start: the free cell nearest the lower-left corner and its nearest free neighbours
    fi, fj = np.nonzero(free)
    d0 = (fi - (n - 3)) ** 2 + (fj - 2) ** 2
    s0 = int(np.argmin(d0))
    dd = (fi - fi[s0]) ** 2 + (fj - fj[s0]) ** 2
    order = np.argsort(dd, kind="stable")[:n_start]
    start = np.stack([fi[order], fj[order]], 1).astype(np.int64)
    # targets from prior, away from start
    pw = w.ravel().copy()
    ii, jj = np.divmod(np.arange(pw.size), n)
    far = ((ii - fi[s0]) ** 2 + (jj - fj[s0]) ** 2) * h * h >= min_start_dist_m ** 2
    pw = pw * far
    pw /= pw.sum()
    tflat = rng.choice(pw.size, size=n_targets, replace=False, p=pw)
    targets = np.stack(np.divmod(tflat, n), 1).astype(np.int64)
    # clutter: uniform over remaining free cells
    m = int(round(clutter_density * free.sum() * h * h / 100.0))
    cand = np.setdiff1d(np.flatnonzero(free.ravel()), tflat)
    cflat = rng.choice(cand, size=min(m, cand.size), replace=False) if m > 0 else np.zeros(0, dtype=np.int64)
    clutter = np.stack(np.divmod(cflat, n), 1).astype(np.int64) if m > 0 else np.zeros((0, 2), dtype=np.int64)
    grid = Grid(occ, h, r_max=r_max)
    sc = Scene(occ=occ, prior=w, targets=targets, clutter=clutter, start=start, h=h, generator=gen,
               params=dict(kw, size_m=size_m, h=h, n_targets=n_targets, clutter_density=clutter_density, prior=prior),
               seed=int(seed), target_class=target_class, occlusion_r=occlusion_r, grid=grid)
    sc.occlusion_index = occlusion_index(sc, occlusion_r)
    return sc
