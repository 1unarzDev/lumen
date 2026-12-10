"""Traceable medium construction for the simulator and planner (wraps lumen/phys/medium.py, which is host-side).

water(c530, ambient): W2's Jerlov-interpolated water (`medium.water_from_c530`, coastal family) tabulated on a
log grid of c530 at import and interpolated linearly in log c530 (all leaves are smooth in c530).
air(inv_vis, kind, ambient): Koschmieder + the aerosol kind's constants, linear in 1/V, computed directly.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ..core.types import Medium
from ..phys import medium as PM

# 48 log points 0.05-4 /m, extended with the same spacing to ~26 /m (20 more) so thruster-stirred sediment clouds
# (world/sediment.py, c up to base + C_STIR) are not clipped at 4 /m; values <= 4 /m interpolate exactly as before.
_DLC = (np.log(4.0) - np.log(0.05)) / 47
_C_GRID = np.exp(np.log(0.05) + _DLC * np.arange(48 + 20)).astype(np.float32)


def water_table(**kw):
    """Medium leaves tabulated on _C_GRID; kw go to medium.water_from_c530 (e.g. omega_g=0.65, red_nm=615 for sweeps;
    default = medium.py defaults: Petzold-regression albedo, R 630 nm)."""
    tab = [PM.water_from_c530(float(c), **kw) for c in _C_GRID]
    return Medium(*[jnp.asarray(np.stack([np.asarray(getattr(m, f), np.float32) for m in tab])) for f in Medium._fields])


_W = water_table()


def set_water_table(**kw):
    """Rebuild the module table (call before tracing/jitting anything that uses `water`)."""
    global _W
    _W = water_table(**kw)
_LOGC = jnp.log(jnp.asarray(_C_GRID))
_WL = jnp.asarray(PM.CHANNEL_NM, jnp.float32)     # band centres (W8: R 630 nm)
_KIND = {"fog": 0, "haze": 1, "smoke": 2}
_AIR = jnp.asarray(np.array([PM.AIR_KINDS[k] for k in ("fog", "haze", "smoke")], np.float32))  # [3, 8]


def water(c530, ambient_lux, alpha_ac=0.0):
    x = jnp.clip(jnp.log(jnp.maximum(c530, 1e-6)), _LOGC[0], _LOGC[-1])
    i = jnp.clip(jnp.searchsorted(_LOGC, x) - 1, 0, _LOGC.shape[0] - 2)
    w = (x - _LOGC[i]) / (_LOGC[i + 1] - _LOGC[i])
    m = Medium(*[(1 - w) * a[i] + w * a[i + 1] for a in _W])
    return m._replace(ambient_lux=jnp.asarray(ambient_lux, jnp.float32), alpha_ac=jnp.asarray(alpha_ac, jnp.float32),
                      is_water=jnp.asarray(1.0, jnp.float32))


def air(inv_vis, kind, ambient_lux):
    ang, om, g, bb, bg2, k905, bpi, klw = [_AIR[kind, j] for j in range(8)]
    c550 = PM.KOSCHMIEDER * inv_vis
    c = c550 * (_WL / 550.0) ** (-ang)
    return Medium(c=c, omega=jnp.full(3, om), g=g, back_beta=bb, back_g2=bg2, c_nir=c550 * k905,
                  beta_pi_nir=bpi * c550 * k905, c_lwir=PM.LWIR_CLEAR_FLOOR + klw * c550,
                  alpha_ac=jnp.asarray(0.0), ambient_lux=jnp.asarray(ambient_lux, jnp.float32), is_water=jnp.asarray(0.0))


def medium_from(is_water, c530, inv_vis, ambient_lux, kind=0, alpha_ac=0.0):
    """is_water is a static Python float (1.0 water / 0.0 air)."""
    if is_water:
        return water(c530, ambient_lux, alpha_ac)
    return air(inv_vis, kind, ambient_lux)
