"""Illuminant-biased colour errors (truth side; LOG open item: under ambient-only light real colour errors are biased
toward the illuminant colour, crane-ml-e3 P1: 23 lamp-off red->green, while lumen spread them uniformly).

Model. The camera is colour-balanced for its own lamp (white LED, camera.LAMP_CCT_K; no auto white balance toward
the ambient, AWB_ADAPT = 0). A target lit by a mix of lamp light E_lamp and ambient light E_amb of another colour
appears with band ratios rho * e, where e = (E_lamp * 1 + E_amb * e_amb) / (E_lamp + E_amb) per band and e_amb is the
ambient illuminant's band response relative to the lamp's (blackbody at the ambient CCT through the camera's R/G/B
channels; underwater the ambient is further filtered by depth, Kd per band proportional to absorption c(1 - omega),
ASSUMED). When the colour report is wrong (probability 1 - p_colour from the camera's capability, unchanged), the
wrong value is drawn as a mix:
    P(j) = (1 - a) * uniform(j != true) + a * softmax_j(-|chr(rho_true * e) - chr(rho_j)|^2 / (2 SIGMA_CHR^2)),
with a = E_amb / (E_amb + E_lamp) the ambient share of the target's illuminance and chr(x) = x / sum(x) the band
chromaticity. Lamp-lit targets (a -> 0) keep the uniform error law exactly. Ambient-only (a = 1), mean P(j) over the
seven true colours: sodium 2000 K -> red 0.35 / orange 0.36 / yellow 0.15; underwater 8 m at c530 1.5 (green
ambient) -> green 0.83, and red is reported green with P 0.91 (the crane-ml-e3 lamp-off red->green pattern).
Constants: SIGMA_CHR 0.2 (ASSUMED, chromaticity units; SWEPT 0.1-0.3, large = uniform); AWB_ADAPT 0 (ASSUMED,
SWEPT 0-0.7: fraction of the cast the camera's white balance removes, applied as e^(1 - AWB_ADAPT)).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..phys import camera as _CAM
from ..world import catalog as C

SIGMA_CHR = 0.2
AWB_ADAPT = 0.0
CCT_DEFAULT = float(_CAM.AMBIENT_CCT_K)

_CCT = np.linspace(1500.0, 10000.0, 86).astype(np.float32)
_E_LAMP = _CAM.electrons_per_lumen(np.ones(3), _CAM.LAMP_CCT_K)
_E_REL = np.stack([_CAM.electrons_per_lumen(np.ones(3), float(t)) / _E_LAMP for t in _CCT]).astype(np.float32)
_RHO = jnp.asarray(C.RHO)
_CHR = _RHO / jnp.sum(_RHO, axis=1, keepdims=True)


def ambient_rgb(cct, depth=0.0, c_band=None, kd=0.0, omega=0.0):
    """[3] ambient band response relative to the lamp's (per lumen), normalised to mean 1. Underwater (depth > 0,
    c_band [3] / omega [3] = path beam attenuation / albedo per band) the sky light is filtered by
    exp(-kd * a_b / a_G * depth), a_b = c_b (1 - omega_b): the world's scalar Kd (green) scaled per band by
    absorption."""
    cct = jnp.clip(jnp.asarray(cct, jnp.float32), _CCT[0], _CCT[-1])
    e = jnp.stack([jnp.interp(cct, jnp.asarray(_CCT), jnp.asarray(_E_REL[:, b])) for b in range(3)])
    if c_band is not None:
        a = c_band * (1.0 - omega)               # absorption per band (Kd is absorption-dominated)
        e = e * jnp.exp(-kd * a / jnp.maximum(a[1], 1e-6) * jnp.maximum(depth, 0.0))
    e = e ** (1.0 - AWB_ADAPT)
    return e / jnp.maximum(jnp.mean(e), 1e-12)


def lamp_lux(lights, light_vis, p, c_g):
    """Lamp illuminance at point p (lux): top-hat cone of each on lamp, path visibility light_vis, extinction c_g."""
    from ..phys import optics
    d = p[None, :] - lights.pos
    r = jnp.maximum(jnp.linalg.norm(d, axis=1), 0.05)
    cosang = jnp.sum(lights.axis * d, axis=1) / r
    i0 = lights.flux_lm * lights.on * lights.duty / optics.omega(lights.half_angle)
    inside = (cosang >= jnp.cos(lights.half_angle)).astype(jnp.float32)
    return jnp.sum(i0 * inside * light_vis * jnp.exp(-c_g * r) / (r * r))


def wrong_colour_probs(true_colour, e_amb, amb_share, sigma=None):
    """[N_COLOUR] distribution of the reported colour given that the report is wrong."""
    sigma = SIGMA_CHR if sigma is None else sigma
    e = (1.0 - amb_share) + amb_share * e_amb
    obs = _RHO[true_colour] * e
    chr_o = obs / jnp.maximum(jnp.sum(obs), 1e-12)
    d2 = jnp.sum((chr_o[None, :] - _CHR) ** 2, axis=1)
    other = jnp.arange(C.N_COLOUR) != true_colour
    biased = jax.nn.softmax(jnp.where(other, -d2 / (2.0 * sigma ** 2), -jnp.inf))
    uni = other / (C.N_COLOUR - 1.0)
    return (1.0 - amb_share) * uni + amb_share * biased
