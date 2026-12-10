"""Shared autopilot (SYSTEM.md D15): every method's goal goes through the same obstacle-aware routing, as on a field
vehicle where any mission planner sits on top of a path planner with a costmap (ROS Nav2 / move_base, MOOS-IvP
obstacle avoidance). Without it a straight-line goal behind a shoreline or pier pins the robot against the obstacle
for the rest of the mission (real3 diagnosis, LOG 2026-12-06).

Everything here reads the robot's BELIEVED map (log-odds b.occ and the stall map b.stall), never the true map.

    cost_grid(b)                 coarse costmap: lethal (believed occupied or stalled) = inf; an inflation band of
                                 INFL_M around lethal cells costs INFL_W x (hull half-width + localisation error, the
                                 Nav2 inflation layer); free and unknown cost 1 (unknown traversable = Nav2
                                 `allow_unknown`, Yamauchi 1997)
    field_from(b, h, src_xy)     8-connected wavefront path cost (m-equivalent) from src; the source cell is open
    route(b, h, me_xy, goal_xy)  waypoint `look` m (in cells) along the cheapest believed path; an unreachable goal is replaced by
                                 the reachable cell nearest to it (never a straight line into an obstacle)
    mark_bump(b, h, xy, bumped)  proprioceptive collision memory: a stalled step marks the contacted cell as a
                                 persistent stall cell (a real autopilot sees thrust without motion in its odometry)
"""
from __future__ import annotations

import math
import os

import jax
import jax.numpy as jnp

from .macro import OCC_LO

COARSE = 2                    # fine cells per coarse routing cell (ASV 2 m, ROV 1 m)
N_ITERS = 256                 # wavefront relaxation cap (cells); farther cells are treated as unreachable
INFL_M = 2.0                  # inflation radius (m): hull half-width ~0.5 m + GNSS/DVL position error ~1.5 m
INFL_W = 5.0                  # cost multiplier inside the inflation band
# Any-angle waypoint (default on; LUMEN_NAV_ANY=0 restores the 8-connected grid waypoint): the waypoint is the farthest cell of the cheapest grid path, up
# to ANY_MAX cells from the robot, that the robot sees along a clear believed straight line (every coarse cell on the
# segment free or unknown: not lethal, not inflated; the robot's and the target's own cells only need to be
# non-lethal). In open water that is the goal itself. Line-of-sight string pulling on the 8-connected grid path
# (Theta*, Daniel et al. 2010, JAIR 39; Nav2 path smoothers): an 8-connected path's heading is quantized to 45 deg,
# so the hull of a fixed-camera ASV yawed up to 22.5 deg off the straight line the planner's rollout and gaze assume
# (qdec5, 2026-12-07: executed vs planned hull yaw 19 deg, camera in-FOV fraction 0.69 vs 0.95 planned).
ANY_ANGLE = os.environ.get("LUMEN_NAV_ANY", "1") == "1"
ANY_MAX = 32                  # cells from the robot searched for a line-of-sight shortcut (ASV 64 m, ROV 32 m)
_SQ2 = 1.41421356
_NB = jnp.array([[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]])


def lethal_mask(b, coarse=COARSE):
    """Coarse cell is lethal if any fine cell in it is believed occupied or a stall cell."""
    occ = (b.occ > OCC_LO) | b.stall
    ny, nx = occ.shape
    c = coarse
    return occ[: ny // c * c, : nx // c * c].reshape(ny // c, c, nx // c, c).any(axis=(1, 3))


blocked_mask = lethal_mask


def cost_grid(b, h, coarse=COARSE):
    lethal = lethal_mask(b, coarse)
    n = max(1, int(math.ceil(INFL_M / (h * coarse))))
    infl = lethal
    for _ in range(n):                                   # n-cell 8-neighbour dilation
        P = jnp.pad(infl, 1, constant_values=False)
        infl = infl | P[:-2, 1:-1] | P[2:, 1:-1] | P[1:-1, :-2] | P[1:-1, 2:] | P[:-2, :-2] | P[:-2, 2:] | P[2:, :-2] | P[2:, 2:]
    return jnp.where(lethal, jnp.inf, jnp.where(infl, INFL_W, 1.0))


def _cell(xy, s, shape):
    cy, cx = shape
    j = jnp.clip(jnp.floor(xy[0] / s).astype(jnp.int32), 0, cx - 1)
    i = jnp.clip(jnp.floor(xy[1] / s).astype(jnp.int32), 0, cy - 1)
    return i, j


def _relax(D, w, s):
    """One Bellman-Ford sweep: entering cell c from a neighbour costs step_length * w[c]."""
    P = jnp.pad(D, 1, constant_values=jnp.inf)
    straight = jnp.minimum(jnp.minimum(P[:-2, 1:-1], P[2:, 1:-1]), jnp.minimum(P[1:-1, :-2], P[1:-1, 2:])) + s * w
    diag = jnp.minimum(jnp.minimum(P[:-2, :-2], P[:-2, 2:]), jnp.minimum(P[2:, :-2], P[2:, 2:])) + _SQ2 * s * w
    return jnp.minimum(D, jnp.minimum(straight, diag))


def field(w, s, src_xy, n_iters=N_ITERS):
    """Path-cost field from src over the cost grid w; the source cell is always open (the robot may be pressed
    against the obstacle it just touched)."""
    i, j = _cell(src_xy, s, w.shape)
    w = w.at[i, j].set(1.0)
    D0 = jnp.full(w.shape, jnp.inf).at[i, j].set(0.0)

    def cond(c):
        D, Dp, k = c
        return (k < n_iters) & jnp.any(D != Dp)

    def body(c):
        D, _, k = c
        return _relax(D, w, s), D, k + 1

    D, _, _ = jax.lax.while_loop(cond, body, (_relax(D0, w, s), D0, jnp.ones((), jnp.int32)))
    return D


def field_from(b, h, src_xy, coarse=COARSE):
    s = h * coarse
    return field(cost_grid(b, h, coarse), s, src_xy), s


def path_dist_from(b, h, me_xy, coarse=COARSE):
    """Path-cost field from the robot on the coarse routing grid (nearest-frontier selection)."""
    return field_from(b, h, me_xy, coarse)


def _los_clear(w, s, a_xy, b_xy, n=3 * ANY_MAX + 2):
    """Clear believed straight line from a to b on the coarse cost grid w: every sampled cell (half-cell spacing up to
    ANY_MAX cells) has cost 1 (free/unknown, not inflated); the end cells only need to be non-lethal."""
    t = jnp.linspace(0.0, 1.0, n)
    pts = a_xy[None] + t[:, None] * (b_xy - a_xy)[None]
    i, j = jax.vmap(lambda p: _cell(p, s, w.shape))(pts)
    ia, ja = _cell(a_xy, s, w.shape)
    ib, jb = _cell(b_xy, s, w.shape)
    end = ((i == ia) & (j == ja)) | ((i == ib) & (j == jb))
    wc = w[i, j]
    ok = jnp.where(end, jnp.isfinite(wc), wc <= 1.0)
    span = jnp.hypot(*(b_xy - a_xy)) <= (1.42 * ANY_MAX + 0.5) * s   # samples stay within half a cell of each other
    return jnp.all(ok) & span


def route(b, h, me_xy, goal_xy, look=None, coarse=COARSE, any_angle=None):
    """Next waypoint (believed frame, xy) on the cheapest believed path from me toward goal. Returns (wp, reachable).
    any_angle (default: LUMEN_NAV_ANY): the farthest path cell within ANY_MAX cells in clear believed line of sight
    (the goal itself when it is in sight), else the grid waypoint below."""
    any_angle = ANY_ANGLE if any_angle is None else any_angle
    s = h * coarse
    look = 3.0 * s if look is None else look
    D, _ = field_from(b, h, me_xy, coarse)
    cy, cx = D.shape
    gi, gj = _cell(goal_xy, s, D.shape)
    reachable = jnp.isfinite(D[gi, gj])
    # target cell: the goal's, or (unreachable goal) the reachable cell nearest to the goal, ties by path cost
    ys, xs = jnp.meshgrid((jnp.arange(cy) + 0.5) * s, (jnp.arange(cx) + 0.5) * s, indexing="ij")
    d_goal = jnp.hypot(xs - goal_xy[0], ys - goal_xy[1])
    alt = jnp.argmin(jnp.where(jnp.isfinite(D), d_goal + 1e-3 * D, jnp.inf))
    ti = jnp.where(reachable, gi, alt // cx)
    tj = jnp.where(reachable, gj, alt % cx)

    # the cheapest path is the downhill walk from the target to the robot; the waypoint is the path cell n_look
    # cells from the robot (counted in cells, not cost: inside the inflation band a cost horizon shrinks to one cell
    # and a non-holonomic hull orbits a waypoint it cannot turn onto)
    n_look = max(1, int(round(look / s)))

    def down(i, j):
        ni = jnp.clip(i + _NB[:, 0], 0, cy - 1)
        nj = jnp.clip(j + _NB[:, 1], 0, cx - 1)
        k = jnp.argmin(D[ni, nj])
        ok = D[ni[k], nj[k]] < D[i, j]
        return jnp.where(ok, ni[k], i), jnp.where(ok, nj[k], j), ok

    def count(_, c):
        i, j, L = c
        i, j, ok = down(i, j)
        return i, j, L + ok.astype(jnp.int32)

    _, _, L = jax.lax.fori_loop(0, N_ITERS, count, (ti, tj, jnp.zeros((), jnp.int32)))
    n_walk = jnp.maximum(L - n_look, 0)

    def walk(k, c):
        i, j = c
        i2, j2, _ = down(i, j)
        go = k < n_walk
        return jnp.where(go, i2, i), jnp.where(go, j2, j)

    wi, wj = jax.lax.fori_loop(0, N_ITERS, walk, (ti, tj))
    wp = jnp.array([(wj + 0.5) * s, (wi + 0.5) * s])
    at_goal_cell = reachable & (wi == gi) & (wj == gj)
    wp = jnp.where(at_goal_cell, goal_xy, wp)
    if not any_angle:
        return wp, reachable
    # string pulling: walk the path from its far end toward the robot; the first cell within ANY_MAX path cells of the
    # robot with a clear believed line from the robot is the farthest visible path cell
    w = cost_grid(b, h, coarse)
    tgt_xy = jnp.where(reachable, goal_xy, jnp.array([(tj + 0.5) * s, (ti + 0.5) * s]))

    def pull(k, c):
        i, j, found, bi, bj = c
        r = L - k                                           # path cells between this cell and the robot
        xy = jnp.where((k == 0) & reachable, goal_xy, jnp.array([(j + 0.5) * s, (i + 0.5) * s]))
        ok = (~found) & (r >= 1) & (r <= ANY_MAX) & _los_clear(w, s, me_xy, xy)
        bi, bj = jnp.where(ok, i, bi), jnp.where(ok, j, bj)
        i2, j2, _ = down(i, j)
        return i2, j2, found | ok, bi, bj

    _, _, found, bi, bj = jax.lax.fori_loop(0, N_ITERS, pull, (ti, tj, jnp.zeros((), bool), ti, tj))
    at_tgt = (bi == ti) & (bj == tj)
    vis = jnp.where(at_tgt, tgt_xy, jnp.array([(bj + 0.5) * s, (bi + 0.5) * s]))
    # pure-pursuit carrot: along the straight line to the farthest visible path point, at the grid waypoint's own
    # distance, so only the heading changes. A far carrot alone also removed robot.step's arrival braking (the 6 m
    # grid carrot is reached within an ASV epoch): +60 % energy for lumen, +70 % hernandez with auc unchanged (x18 v1)
    d_grid = jnp.linalg.norm(wp - me_xy)
    dv = vis - me_xy
    n_v = jnp.linalg.norm(dv)
    wp_any = me_xy + dv * (jnp.minimum(n_v, d_grid) / jnp.maximum(n_v, 1e-6))
    return jnp.where(found, wp_any, wp), reachable


def mark_bump(b, h, contact_xy, bumped):
    """Collision memory: when bumped, the believed contact cell becomes a persistent stall cell. Only the contacted
    cell is marked (marking along the heading sealed a turning robot in, LOG 2026-12-06). Kept out of the log-odds
    map because lidar rays grazing a cell corner keep marking it free and would erase the memory."""
    ny, nx = b.occ.shape
    j = jnp.clip((contact_xy[0] / h).astype(jnp.int32), 0, nx - 1)
    i = jnp.clip((contact_xy[1] / h).astype(jnp.int32), 0, ny - 1)
    return b._replace(stall=b.stall.at[i, j].max(bumped))


def autopilot(cmd, b, h, rs):
    """Replace the method's goal by the next waypoint on the believed cheapest path (z untouched)."""
    me = (rs.pos + rs.nav_err)[:2]
    wp, _ = route(b, h, me, cmd.goal[:2])
    return cmd._replace(goal=cmd.goal.at[:2].set(wp))
