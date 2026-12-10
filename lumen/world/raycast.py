"""3-D rays against the 2.5-D raster (SYSTEM.md D5), in JAX.

`ray_vis(geom, fields [F, ny, nx], h, p0, p1)` -> (clear in {0,1}, [F] path means of the medium fields): sampled march, fixed sample count.
A sample is blocked if it lies in an occupied column below the column's top, or below the seabed. The last
`end_skip` metres before p1 are not tested, so a target touching an obstacle (a sign on a dock face) stays visible.
`ray_first_hit(...)` returns the range to the first blocked sample (map evidence for lidar/sonar beams).
The same functions serve the planner on a believed raster (occupancy probability instead of a bool) through
`ray_pclear`, which returns the probability that the path is clear.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def _cells(h, ny, nx, pts):
    j = jnp.clip(jnp.floor(pts[..., 0] / h).astype(jnp.int32), 0, nx - 1)
    i = jnp.clip(jnp.floor(pts[..., 1] / h).astype(jnp.int32), 0, ny - 1)
    inside = (pts[..., 0] >= 0) & (pts[..., 1] >= 0) & (pts[..., 0] < nx * h) & (pts[..., 1] < ny * h)
    return i, j, inside


def _samples(p0, p1, n):
    ts = (jnp.arange(n) + 0.5) / n
    return p0[None, :] + ts[:, None] * (p1 - p0)[None, :], ts


def ray_vis(geom, fields, h, p0, p1, n=192, end_skip=0.75):
    ny, nx = geom.occ.shape
    pts, ts = _samples(p0, p1, n)
    i, j, inside = _cells(h, ny, nx, pts)
    L = jnp.linalg.norm(p1 - p0)
    test = ts * L < (L - end_skip)
    blocked = (geom.occ[i, j] & (pts[:, 2] <= geom.top[i, j])) | (pts[:, 2] <= geom.floor[i, j]) | ~inside
    clear = 1.0 - jnp.any(blocked & test).astype(jnp.float32)
    return clear, jnp.mean(fields[:, i, j], axis=1)


def ray_first_hit(geom, h, p0, direction, r_max, n=192):
    """Range to the first blocked sample along a unit direction, r_max if none. Returns (r, hit)."""
    ny, nx = geom.occ.shape
    ts = (jnp.arange(n) + 0.5) / n * r_max
    pts = p0[None, :] + ts[:, None] * direction[None, :]
    i, j, inside = _cells(h, ny, nx, pts)
    blocked = (geom.occ[i, j] & (pts[:, 2] <= geom.top[i, j])) | (pts[:, 2] <= geom.floor[i, j]) | ~inside
    k = jnp.argmax(blocked)
    hit = jnp.any(blocked)
    return jnp.where(hit, ts[k], r_max), hit


def ray_pclear(p_occ, h, p0, p1, n=96, end_skip=0.75):
    """Planner version on a believed 2-D occupancy probability raster: P(path clear), cells counted once."""
    ny, nx = p_occ.shape
    pts, ts = _samples(p0, p1, n)
    i, j, inside = _cells(h, ny, nx, pts)
    L = jnp.linalg.norm(p1 - p0)
    test = (ts * L < (L - end_skip)) & inside
    k = i * nx + j
    # count each cell once: a sample whose cell equals the previous sample's cell adds nothing
    new = jnp.concatenate([jnp.ones(1, bool), k[1:] != k[:-1]])
    lp = jnp.where(test & new, jnp.log1p(-jnp.clip(p_occ[i, j], 0.0, 0.999)), 0.0)
    return jnp.exp(jnp.sum(lp))


ray_vis_many = jax.vmap(ray_vis, in_axes=(None, None, None, None, 0, None, None))
