"""Thruster-stirred sediment: a truth-side local turbidity source (REALITY §1, SYSTEM.md D4 "thruster-stirred
sediment near the bottom (local source)").

`stir(world, pos, cfg, vel=None)` advances MediumField.c_stir by one step and keeps c530 = base + c_stir, so every
truth reader of c530 (ray casts in sense/measure.py, the robot's own local turbidity reading) sees the cloud. Planners
never read it (REALITY §2); the robot's believed medium only changes through its own local measurement.

Model per step dt (fixed shapes, traceable, vmappable):
  1. existing cloud: settles/dilutes with time constant TAU_STIR, is advected by the water current (semi-Lagrangian,
     bilinear) and spreads by horizontal eddy diffusion K_DIFF;
  2. source: every robot below H_STIR altitude above the true seabed lifts the cloud toward
     C_STIR * w(alt) * exp(-d^2 / 2 R_PLUME^2) around a point OFFSET_AFT behind it (wash goes aft/down), with rise
     time T_RISE; w ramps linearly from 0 at H_STIR to 1 at H_FULL.
Constants (rows for docs/SOURCES.md, world.sediment.*):
  H_STIR 2.0 m, SWEPT 1-4: altitude where the wash still exceeds the critical bed shear. Wall-jet estimate: T200
    thruster (Blue Robotics, 76 mm propeller) at a hover/trim thrust of 3-10 N (ASSUMED) has efflux u0 =
    sqrt(T / (rho A)) = 0.8-1.5 m/s; centreline decay u(x) = 6.2 D / x * u0 (Albertson et al. 1950, Trans. ASCE
    115:639); bed shear rho c_f u^2 (c_f 0.003, Soulsby 1997 Dynamics of Marine Sands) exceeds 0.1 N/m^2, the
    resuspension threshold of recently settled fines (Nature Comms 2025, doi 10.1038/s41467-025-56311-0), up to
    x = 2.1-3.8 m. Field: resuspended plumes stay within ~2 m of the bed near the source (Malaga Bight mining test,
    Mar. Geol. 2022; abyssal collector: 92-98 % of mass below 2 m, PMC9491711).
  H_FULL 0.3 m: ASSUMED (skid height of a small ROV).
  C_STIR 3.0 1/m, SWEPT 1-20: excess beam attenuation in the stirred cloud = SSC x mass-specific attenuation
    c_p/SSC ~0.5 m^2/g (mineral particles 0.2-1 m^2/g, Boss et al. 2009 Opt. Express 17:9408) at SSC ~6 mg/L
    (ASSUMED); upper sweep end = trawl-plume mean 50 mg/L x 0.4 (Durrieu de Madron et al. 2005, Cont. Shelf Res.).
  T_RISE 5 s: ASSUMED (wash reaches the bed within seconds), SWEPT 2-20.
  TAU_STIR 600 s, SWEPT 120-2000: settling of a ~1 m cloud at floc settling speeds 0.5-8 mm/s (ASSUMED range).
  R_PLUME 1.0 m, SWEPT 0.5-2: ASSUMED footprint (vehicle length ~0.5 m plus jet spread).
  OFFSET_AFT 0.5 m: ASSUMED (aft thrusters).
  K_DIFF 0.01 m^2/s: ASSUMED near-bed horizontal eddy diffusivity (order 1e-3-1e-1), SWEPT 0-0.1.
"""
from __future__ import annotations

import jax.numpy as jnp
from jax.scipy.ndimage import map_coordinates

H_STIR = 2.0
H_FULL = 0.3
C_STIR = 3.0
T_RISE = 5.0
TAU_STIR = 600.0
R_PLUME = 1.0
OFFSET_AFT = 0.5
K_DIFF = 0.01


def stir(world, pos, cfg, vel=None, h_stir=H_STIR, c_stir=C_STIR, tau=TAU_STIR):
    """One step of the stirred-sediment field. pos [3] or [N, 3] true robot positions; vel same shape (optional).
    No-op for air domains or worlds without a c_stir field."""
    m = world.medium
    if cfg.domain != "rov" or m.c_stir is None:
        return world
    dt, h = cfg.dt, cfg.h
    ny, nx = m.c_stir.shape
    p = jnp.reshape(pos, (-1, 3))
    v = jnp.zeros_like(p) if vel is None else jnp.reshape(vel, (-1, 3))
    # 1. existing cloud: decay, advection by the current, diffusion
    cs = m.c_stir * jnp.exp(-dt / tau)
    ii, jj = jnp.meshgrid(jnp.arange(ny, dtype=jnp.float32), jnp.arange(nx, dtype=jnp.float32), indexing="ij")
    src_i = ii - m.current[1] * dt / h
    src_j = jj - m.current[0] * dt / h
    cs = map_coordinates(cs, [src_i, src_j], order=1, mode="constant", cval=0.0)
    lap = (jnp.pad(cs, 1, mode="edge")[2:, 1:-1] + jnp.pad(cs, 1, mode="edge")[:-2, 1:-1]
           + jnp.pad(cs, 1, mode="edge")[1:-1, 2:] + jnp.pad(cs, 1, mode="edge")[1:-1, :-2] - 4.0 * cs)
    cs = cs + jnp.minimum(K_DIFF * dt / (h * h), 0.2) * lap
    # 2. sources: robots near the true seabed
    jr = jnp.clip((p[:, 0] / h).astype(jnp.int32), 0, nx - 1)
    ir = jnp.clip((p[:, 1] / h).astype(jnp.int32), 0, ny - 1)
    alt = p[:, 2] - world.geom.floor[ir, jr]
    w = jnp.clip((h_stir - alt) / (h_stir - H_FULL), 0.0, 1.0)
    sp = jnp.linalg.norm(v[:, :2], axis=1, keepdims=True)
    aft = jnp.where(sp > 0.05, -v[:, :2] / jnp.maximum(sp, 1e-6), 0.0) * OFFSET_AFT
    cxy = p[:, :2] + aft
    xs = (jj + 0.5) * h
    ys = (ii + 0.5) * h
    d2 = (xs[None] - cxy[:, 0, None, None]) ** 2 + (ys[None] - cxy[:, 1, None, None]) ** 2
    target = c_stir * jnp.max(w[:, None, None] * jnp.exp(-d2 / (2.0 * R_PLUME ** 2)), axis=0)
    cs = cs + jnp.minimum(dt / T_RISE, 1.0) * jnp.maximum(target - cs, 0.0)
    c530 = jnp.maximum(m.c530 - m.c_stir, 0.0) + cs
    return world._replace(medium=m._replace(c530=c530, c_stir=cs))
