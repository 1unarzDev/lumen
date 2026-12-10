"""Macro-action building blocks shared by the scheduler and the baselines: frontiers (map frontiers on the
believed occupancy, Yamauchi 1997: known-free cells next to unknown cells), approach points for tracks,
lawnmower lanes. All in the robot's believed frame.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..belief import pmb

FREE_LO, OCC_LO = -0.6, 0.6     # log-odds thresholds for known free / known occupied


def frontier_mask(b, coarse=2):
    """Coarse-cell frontier mask [cy, cx] and centres [cy*cx, 2] scale factor `coarse` over the map raster."""
    lo = b.occ
    known_free = lo < FREE_LO
    unknown = jnp.abs(lo) <= OCC_LO          # neither known free nor known occupied
    u = jnp.pad(unknown, 1, constant_values=False)          # the map edge is not a frontier
    nb_unknown = u[:-2, 1:-1] | u[2:, 1:-1] | u[1:-1, :-2] | u[1:-1, 2:]
    fr = known_free & nb_unknown
    ny, nx = fr.shape
    c = coarse
    frc = fr[: ny // c * c, : nx // c * c].reshape(ny // c, c, nx // c, c).any(axis=(1, 3))
    return frc


def nearest_frontier(b, h, pos_xy, min_dist=4.0, coarse=2, default=None):
    fr = frontier_mask(b, coarse)
    cy, cx = fr.shape
    s = h * coarse
    ys, xs = jnp.meshgrid((jnp.arange(cy) + 0.5) * s, (jnp.arange(cx) + 0.5) * s, indexing="ij")
    d = jnp.hypot(xs - pos_xy[0], ys - pos_xy[1])
    from . import nav                       # path distance on the believed map (Yamauchi 1997 uses BFS distance)
    dp, _ = nav.path_dist_from(b, h, pos_xy, coarse)
    dp = dp[:cy, :cx]
    cost = jnp.where(fr & (d > min_dist), dp, jnp.inf)
    k = jnp.argmin(cost)
    found = jnp.isfinite(cost.ravel()[k])
    goal = jnp.array([xs.ravel()[k], ys.ravel()[k]])
    return jnp.where(found, goal, pos_xy if default is None else default), found


def lawnmower_goal(t, origin, extent, spacing, speed):
    """Boustrophedon over the operating box [origin, origin+extent] at lane spacing, as a function of time."""
    W, H = extent[0], extent[1]
    lane_len = W
    per_lane = (lane_len + spacing) / jnp.maximum(speed, 1e-3)
    n_lanes = jnp.maximum(1.0, jnp.floor(H / spacing))
    k = jnp.floor(t / per_lane)
    k = jnp.mod(k, 2 * n_lanes)
    lane = jnp.where(k < n_lanes, k, 2 * n_lanes - 1 - k)
    go_right = jnp.mod(lane, 2) == 0
    x = jnp.where(go_right, origin[0] + W, origin[0])
    y = origin[1] + (lane + 0.5) * spacing
    return jnp.array([x, y])
