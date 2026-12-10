"""TEMPORARY scaffolding: crude capability models so the pipeline can be built while workers write the real
lumen/phys/{camera,lidar,sonar,thermal}.py. Not physics; never used for any reported number. Delete on integration.
Same protocol as the real modules (types.py docstring + fov + power_w)."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from ..core.types import Capability, N_ATTR


class StubSpec(NamedTuple):
    kind: int          # 0 camera, 1 lidar, 2 sonar, 3 thermal
    half_h: float
    half_v: float
    r_min: float
    r_max: float
    r50: float         # clear-condition 50 % detection range
    power: float


CAM = StubSpec(0, 0.57, 0.35, 0.3, 80.0, 25.0, 2.0)
LIDAR = StubSpec(1, jnp.pi, 0.26, 1.0, 100.0, 60.0, 8.0)
SONAR = StubSpec(2, 1.13, 0.17, 0.1, 40.0, 25.0, 20.0)
THERMAL = StubSpec(3, 0.28, 0.22, 0.5, 200.0, 80.0, 1.0)


def _in_fov(spec, pose, p):
    d = pose.R.T @ (p - pose.pos)
    r = jnp.linalg.norm(d)
    az = jnp.arctan2(d[1], d[0])
    el = jnp.arctan2(d[2], jnp.hypot(d[0], d[1]))
    ok = (jnp.abs(az) <= spec.half_h) & (jnp.abs(el) <= spec.half_v) & (r >= spec.r_min) & (r <= spec.r_max)
    return ok, r


def capability(spec, pose, lights, light_vis, tgt_pos, tgt, medium):
    ok, r = _in_fov(spec, pose, tgt_pos)
    c = medium.c[1]
    if spec.kind == 0:
        # light at target from lamps (1/r^2, attenuation) plus ambient
        dl = jnp.linalg.norm(lights.pos - tgt_pos[None], axis=1)
        E = jnp.sum(lights.on * light_vis * lights.flux_lm / (2 * jnp.pi * (1 - jnp.cos(lights.half_angle)))
                    * jnp.exp(-c * dl) / jnp.maximum(dl, 0.3) ** 2) + medium.ambient_lux
        snr = E * jnp.mean(tgt.rho) * jnp.exp(-c * r) * 50.0
        p_light = 1 - jnp.exp(-snr / 4.0)
        r50 = spec.r50 * tgt.width
        p_px = 1 / (1 + (r / r50) ** 4)
        p = p_light * p_px
        p_attr = jnp.array([p_px, p_light * jnp.exp(-0.5 * c * r), 0.0])
        sig = (0.15 * r, 0.01 * r + 0.05, 0.01 * r + 0.05)
    elif spec.kind == 1:
        r50 = spec.r50 * jnp.exp(-0.5 * medium.c_nir * spec.r50) * jnp.clip(tgt.height / 0.5, 0.3, 2.0)
        p = 1 / (1 + (r / r50) ** 6)
        p_attr = jnp.zeros(N_ATTR)
        snr = r50 / r
        sig = (0.03, 0.003 * r + 0.05, 0.03 * r + 0.1)
    elif spec.kind == 2:
        p = 0.9 / (1 + jnp.exp((r - spec.r50) / 4.0))
        p_attr = jnp.zeros(N_ATTR)
        snr = spec.r50 / r
        sig = (0.05, 0.017 * r + 0.05, 0.17 * r + 0.1)
    else:
        p = (1 - medium.is_water) * (tgt.dT_K > 2.0) / (1 + (r / spec.r50) ** 4) * jnp.exp(-medium.c_lwir * r)
        p_attr = jnp.array([0.0, 0.0, p])
        snr = spec.r50 / r
        sig = (0.2 * r, 0.003 * r + 0.1, 0.003 * r + 0.1)
    p = jnp.where(ok, p, 0.0)
    return Capability(p_det=p, p_attr=p_attr, sigma_r=jnp.asarray(sig[0]), sigma_xr=jnp.asarray(sig[1]),
                      sigma_z=jnp.asarray(sig[2]), in_fov=ok.astype(jnp.float32), snr=jnp.asarray(snr),
                      n_px=jnp.zeros(()))


def clutter_density(spec, pose, medium, ctx, r):
    base = jnp.where(spec.kind == 1, 2e-5 * (1 + ctx.rain_mm_h) * (r < 15.0), jnp.where(spec.kind == 2, 1e-4, 1e-6))
    return base * jnp.ones_like(r)


def max_map_range(spec, pose, medium, surface):
    return jnp.where(spec.kind == 1, spec.r_max * jnp.exp(-0.3 * medium.c_nir * spec.r_max), spec.r_max)


def fov(spec):
    return spec.half_h, spec.half_v, spec.r_min, spec.r_max


def power_w(spec):
    return spec.power
