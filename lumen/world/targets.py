"""Target motion, births, departures and intermittent exposure (REALITY §1 "moving and intermittent targets").

One `step(world, key, cfg)` advances every target slot by cfg.dt:
- MOORED: offset from the anchor follows an Ornstein-Uhlenbeck process pulled down-current to the watch circle.
- DRIFT: current + leeway * wind + OU velocity noise (leeway coefficient per target in `speed`).
- SWIM: heads for its waypoint at `speed`; picks a new random free waypoint on arrival or when blocked.
- STATIC: does not move.
Targets that would enter an occupied cell stop; targets that leave the raster depart (alive = False for good).
`exposed` flips by a two-state Markov chain (hide_rate, show_rate). Count, births and departures are never
given to planners.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .state import MOT_DRIFT, MOT_MOORED, MOT_SWIM

# Constants (docs/SOURCES.md rows world.targets.*)
WATCH_RADIUS = 1.0     # m, moored buoy excursion scale
OU_TAU = 20.0          # s, velocity/offset decorrelation time
DRIFT_NOISE = 0.05     # m/s, OU velocity noise of drifting objects
WAYPOINT_R = 25.0      # m, swimmer waypoint radius


def _occupied(geom, h, p):
    ny, nx = geom.occ.shape
    j = jnp.floor(p[..., 0] / h).astype(jnp.int32)
    i = jnp.floor(p[..., 1] / h).astype(jnp.int32)
    inside = (j >= 0) & (i >= 0) & (j < nx) & (i < ny)
    ic, jc = jnp.clip(i, 0, ny - 1), jnp.clip(j, 0, nx - 1)
    return geom.occ[ic, jc] & inside, inside


def step(world, key, cfg):
    T = world.targets
    g = world.geom
    m = world.medium
    dt, h = cfg.dt, cfg.h
    n = T.pos.shape[0]
    k1, k2, k3, k4 = jax.random.split(key, 4)
    a = jnp.exp(-dt / OU_TAU)
    cur = jnp.concatenate([m.current, jnp.zeros(1)])
    wind = jnp.concatenate([m.wind, jnp.zeros(1)])

    # moored: OU offset around anchor + down-current mean
    off = T.pos - T.anchor
    mean_off = WATCH_RADIUS * cur / (jnp.linalg.norm(cur) + 1e-3)
    off_n = mean_off + a * (off - mean_off) + jnp.sqrt(1 - a * a) * 0.3 * WATCH_RADIUS * jax.random.normal(k1, (n, 3)) * jnp.array([1., 1., 0.])
    p_moor = T.anchor + off_n

    # drift: current + leeway*wind + OU velocity
    v_mean = cur[None, :] + T.speed[:, None] * wind[None, :]
    v_dr = v_mean + a * (T.vel - v_mean) + jnp.sqrt(1 - a * a) * DRIFT_NOISE * jax.random.normal(k2, (n, 3)) * jnp.array([1., 1., 0.])
    p_drift = T.pos + v_dr * dt

    # swim toward waypoint
    d = T.anchor - T.pos
    dist = jnp.linalg.norm(d[:, :2], axis=1, keepdims=True)
    v_sw = jnp.where(dist > 1e-6, d / jnp.maximum(dist, 1e-6), 0.0) * T.speed[:, None] + cur[None, :]
    v_sw = v_sw.at[:, 2].set(jnp.clip(d[:, 2], -0.3, 0.3))
    p_swim = T.pos + v_sw * dt

    mot = T.motion[:, None]
    p_new = jnp.where(mot == MOT_MOORED, p_moor, jnp.where(mot == MOT_DRIFT, p_drift, jnp.where(mot == MOT_SWIM, p_swim, T.pos)))
    v_new = jnp.where(mot == MOT_DRIFT, v_dr, jnp.where(mot == MOT_SWIM, v_sw, (p_new - T.pos) / dt))

    blocked, inside = _occupied(g, h, p_new)
    p_new = jnp.where(blocked[:, None], T.pos, p_new)
    v_new = jnp.where(blocked[:, None], 0.0, v_new)

    # swimmers: new waypoint on arrival or when blocked (only if the candidate is free)
    W, H = cfg.extent
    cand = T.pos[:, :2] + jax.random.uniform(k3, (n, 2), minval=-WAYPOINT_R, maxval=WAYPOINT_R)
    cand = jnp.clip(cand, h, jnp.array([W - h, H - h]))
    cand3 = jnp.concatenate([cand, T.anchor[:, 2:3]], axis=1)
    cand_ok = ~_occupied(g, h, cand3)[0]
    need = (T.motion == MOT_SWIM) & ((dist[:, 0] < 1.0) | blocked) & cand_ok
    anchor = jnp.where(need[:, None], cand3, T.anchor)

    t1 = world.t + dt
    departed = T.alive & ~inside
    alive = T.used & (t1 >= T.t_birth) & (t1 < T.t_death) & ~departed
    t_death = jnp.where(departed, t1, T.t_death)

    u = jax.random.uniform(k4, (n,))
    p_flip = jnp.where(T.exposed, 1 - jnp.exp(-T.hide_rate * dt), 1 - jnp.exp(-T.show_rate * dt))
    exposed = jnp.where(u < p_flip, ~T.exposed, T.exposed)

    T2 = T._replace(pos=p_new, vel=v_new, anchor=anchor, alive=alive, exposed=exposed, t_death=t_death)
    return world._replace(targets=T2, t=t1)
