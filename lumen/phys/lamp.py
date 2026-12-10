"""Lamps: datasheet specs, electrical power vs dimming and strobe duty, `types.Lights` builders, and the two glare
terms a lamp produces in a camera image (SYSTEM.md D4):

* lens veiling glare from a lamp inside the field of view (own or teammate's): CIE disability-glare form
  L_veil = k E_lens / theta_deg^2 (Stiles-Holladay; CIE 146:2002 uses k = 10 for the young eye). For a camera lens
  k is set from the lens veiling-glare index VGI (ISO 9358: VGI = veil in a small black patch at the centre of a
  uniform field of luminance L, as a fraction of L): integrating k / theta^2 over a uniform field of half-angle
  Theta outside a black patch of half-angle theta0 gives VGI = k (2 pi / 57.3^2) ln(Theta / theta0), so
  k = VGI / ((2 pi / 3283) ln(Theta / theta0)). VGI 1-5 % for multi-coated lenses (SWEPT).
* specular reflection of a searchlight off the sea surface toward an ASV camera: Cox-Munk glint radiance
  L = rho_F(w) E_n p(zx, zy) / (4 cos(theta_v) cos^4(beta)) with E_n the lamp irradiance normal to its rays at the
  surface point, p the isotropic Gaussian slope pdf with variance 0.003 + 5.12e-3 U (Cox & Munk 1954, clean
  surface), Fresnel reflectance of water (n = 1.34) at the facet incidence angle w.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from lumen.core.types import Lights
from lumen.phys import optics


class LampSpec(NamedTuple):
    """One lamp model. Every field traced in .tmp/W2_sources.md (-> docs/SOURCES.md)."""
    flux_lm_max: jnp.ndarray      # luminous flux at full drive in the stated medium (lm)
    half_water: jnp.ndarray       # half-power half-angle in water (rad)
    half_air: jnp.ndarray         # half-power half-angle in air (rad)
    power_w_max: jnp.ndarray      # electrical input at full drive (W)
    standby_w: jnp.ndarray        # electrical draw when on at zero output (driver overhead) (W)
    cct_k: jnp.ndarray            # correlated colour temperature (K) (camera band photon factors)
    overdrive_max: jnp.ndarray    # allowed pulse flux / continuous flux when strobed (1 = no datasheet support)
    droop: jnp.ndarray            # efficacy-vs-drive exponent d: P = P_max level^(1/(1-d)) (0 = PWM, constant)
    dimmable: jnp.ndarray         # 1 if the output can be dimmed, 0 = on/off only
    cost_usd: jnp.ndarray
    mass_kg: jnp.ndarray


def _spec(**kw) -> LampSpec:
    return LampSpec(**{k: jnp.float32(v) for k, v in kw.items()})


# Blue Robotics Lumen Subsea Light R2: >1500 lm at 15 W, 135 deg beam "consistent in both air and water" (half =
# 67.5 deg, beam angle taken as full width at half intensity: ASSUMED), 6200 K, PWM servo dimming, 118 g, $175 ea.
# https://bluerobotics.com/store/thrusters/lights/lumen-r2-rp/
LUMEN_R2 = _spec(flux_lm_max=1500.0, half_water=math.radians(67.5), half_air=math.radians(67.5), power_w_max=15.0,
                 standby_w=0.0, cct_k=6200.0, overdrive_max=1.0, droop=0.0, dimmable=1.0, cost_usd=175.0,
                 mass_kg=0.118)
# DeepSea Power & Light SeaLite Sphere SLS-5150 (150 Series manual): 9,000 lm typical in water, 112 lm/W true,
# 80 W (3.3 A @ 24 VDC), flood FWHP 85 deg in water (appendix C measured sample: 8,530 lm, 4,200 lux peak, 88 deg),
# 5000-6500 K (5750 used), 0-5 V analog dimming, 835 g. Air beam taken = water beam (sphere window; ASSUMED).
# https://www.deepsea.com/wp-content/uploads/SeaLiteSphere150Series_Manual.pdf
SEALITE_SPHERE_5150 = _spec(flux_lm_max=9000.0, half_water=math.radians(42.5), half_air=math.radians(42.5),
                            power_w_max=80.0, standby_w=0.0, cct_k=5750.0, overdrive_max=1.0, droop=0.0,
                            dimmable=1.0, cost_usd=0.0, mass_kg=0.835)
# ACR RCL-100 LED marine searchlight: 220,000 cd peak, 7 x 7 deg beam (half 3.5 deg), max 3.5 A (42 W at 12 V),
# 12/24 V, no dimming, pan 360 deg at 20/31 deg/s, tilt +9/-17 deg at 2.8 deg/s, 3.2 kg, $1,964.
# Flux is not published: DERIVED Phi = I0 Omega(3.5 deg) = 220,000 x 0.0169 sr = 3.7 klm (Gaussian beam model).
# https://www.acrartex.com/products/rcl-100-led-searchlight/
_RCL_I0 = 220000.0
ACR_RCL100 = _spec(flux_lm_max=float(_RCL_I0 * optics.omega(math.radians(3.5))), half_water=math.radians(3.5),
                   half_air=math.radians(3.5), power_w_max=42.0, standby_w=0.0, cct_k=5700.0, overdrive_max=1.0,
                   droop=0.0, dimmable=0.0, cost_usd=1963.85, mass_kg=3.2)

LAMPS = {"lumen_r2": LUMEN_R2, "sealite_sphere_5150": SEALITE_SPHERE_5150, "acr_rcl100": ACR_RCL100}


def stack(specs) -> LampSpec:
    """Stack a list of LampSpec into one with [L] fields (for `lights_from`)."""
    return LampSpec(*[jnp.stack([getattr(s, f) for s in specs]) for f in LampSpec._fields])


def flux(spec: LampSpec, level, duty=1.0):
    """Luminous flux while on (lm). level in [0, 1]; non-dimmable lamps snap to on/off at level 0.5. A strobed lamp
    (duty < 1) may be overdriven during its pulse only up to spec.overdrive_max (1 unless a datasheet supports more):
    pulse flux = level x Phi_max x min(overdrive_max, 1 / duty)."""
    lv = jnp.clip(level, 0.0, 1.0)
    lv = jnp.where(spec.dimmable > 0.5, lv, jnp.where(lv >= 0.5, 1.0, 0.0))
    od = jnp.minimum(spec.overdrive_max, 1.0 / jnp.maximum(duty, 1e-6))
    return lv * spec.flux_lm_max * od


def electrical_w(spec: LampSpec, level, duty=1.0):
    """Mean electrical draw (W) at dimming level and duty: duty x (standby + P_max x drive^(1/(1-droop))),
    drive = level x pulse overdrive. With PWM dimming (constant LED current, droop = 0) efficacy is constant."""
    lv = jnp.clip(level, 0.0, 1.0)
    lv = jnp.where(spec.dimmable > 0.5, lv, jnp.where(lv >= 0.5, 1.0, 0.0))
    od = jnp.minimum(spec.overdrive_max, 1.0 / jnp.maximum(duty, 1e-6))
    drive = lv * od
    p = spec.standby_w * (lv > 0) + spec.power_w_max * drive ** (1.0 / (1.0 - spec.droop))
    return jnp.clip(duty, 0.0, 1.0) * p


def strobe_duty(t_exp, fps):
    """Duty of a lamp pulsed once per frame for the exposure time (synced strobe): t_exp x fps (<= 1)."""
    return jnp.clip(t_exp * fps, 0.0, 1.0)


def lights_from(lamp_specs: LampSpec, poses_pos, axes, level, duty, sync_id, on, in_water=1.0) -> Lights:
    """types.Lights from stacked lamp specs ([L] fields), positions [L, 3], aim axes [L, 3] (normalised here),
    dimming level [L], duty [L], sync ids [L] (int) and on mask [L]. Half-angles are taken in the medium."""
    ax = jnp.asarray(axes, jnp.float32)
    ax = ax / jnp.linalg.norm(ax, axis=-1, keepdims=True)
    half = jnp.where(jnp.asarray(in_water) > 0.5, lamp_specs.half_water, lamp_specs.half_air)
    fl = jax.vmap(flux)(lamp_specs, jnp.asarray(level, jnp.float32), jnp.asarray(duty, jnp.float32))
    return Lights(pos=jnp.asarray(poses_pos, jnp.float32), axis=ax, half_angle=half, flux_lm=fl,
                  duty=jnp.asarray(duty, jnp.float32), sync_id=jnp.asarray(sync_id, jnp.int32),
                  on=jnp.asarray(on, jnp.float32))


def lights_power_w(lamp_specs: LampSpec, level, duty, on):
    return jnp.sum(jax.vmap(electrical_w)(lamp_specs, level, duty) * on)


# ------------------------------------------------------------------------------------------------------ glare
VGI_DEFAULT = 0.02       # lens veiling glare index, SWEPT [0.01, 0.05] (ISO 9358; multi-coated lenses)
GLARE_THETA0_DEG = 0.5   # black-patch half angle of the VGI measurement / GSF core (ASSUMED, enters via ln only)
GLARE_FIELD_DEG = 30.0   # uniform-field half angle of the VGI definition (ASSUMED)


def lens_glare_k(vgi=VGI_DEFAULT, field_deg=GLARE_FIELD_DEG, theta0_deg=GLARE_THETA0_DEG):
    """Coefficient k of L_veil = k E_lens / theta_deg^2 from a lens veiling glare index."""
    return vgi / ((2.0 * math.pi / 3282.8) * math.log(field_deg / theta0_deg))


def lamp_illuminance_at(p, lpos, laxis, th, i0, c, cq, phi2):
    """Illuminance (lux) normal to the lamp's rays at point p (beam pattern, forward-scatter spread, 1/r^2)."""
    d = p - lpos
    r = jnp.maximum(jnp.sqrt(jnp.sum(d * d) + 1e-12), 0.05)
    psi = optics.angle3(d, laxis)
    return i0 * optics.beam_T(psi, r, th, c, cq, phi2) / (r * r)


def glare_veil(cam, view_dir, lpos, laxis, th, i0, lamp_in_fov, c, cq, phi2, k_lens, theta_min_rad):
    """Veiling luminance (cd/m^2) in image direction view_dir from lamps whose image is inside the field of view.
    [L] lamp arrays; lamp_in_fov [L] in {0, 1}. theta floored at theta_min (lamp core / pixel)."""
    def one(lp, la, t, i):
        e = lamp_illuminance_at(cam, lp, la, t, i, c, cq, phi2)
        th_deg = jnp.degrees(jnp.maximum(optics.angle3(view_dir, lp - cam), theta_min_rad))
        return k_lens * e / (th_deg * th_deg)
    return jnp.sum(jax.vmap(one)(lpos, laxis, th, i0) * lamp_in_fov)


def glare_halo_peak(cam, lpos, laxis, th, i0, lamp_in_fov, c, cq, phi2, k_lens, theta_sig_rad):
    """Veil luminance at the edge of a 'significant' image patch around each in-view lamp (AE metering)."""
    def one(lp, la, t, i):
        e = lamp_illuminance_at(cam, lp, la, t, i, c, cq, phi2)
        th_deg = jnp.degrees(theta_sig_rad)
        return k_lens * e / (th_deg * th_deg)
    return jnp.max(jax.vmap(one)(lpos, laxis, th, i0) * lamp_in_fov)


# ----------------------------------------------------------------------------------------- sea-surface glint
N_SEA = 1.34


def _unit(v):
    """Gradient-safe normalisation (zero vector -> zero, finite gradient)."""
    return v / jnp.sqrt(jnp.sum(v * v) + 1e-12)


def fresnel_unpolarized(cos_i, n=N_SEA):
    ci = jnp.clip(cos_i, 1e-6, 1.0)
    st = jnp.sqrt(jnp.maximum(1.0 - ci * ci, 1e-12)) / n
    ct = jnp.sqrt(jnp.maximum(1.0 - st * st, 1e-12))
    rs = ((ci - n * ct) / (ci + n * ct)) ** 2
    rp = ((ct - n * ci) / (ct + n * ci)) ** 2
    return 0.5 * (rs + rp)


def cox_munk_sigma2(wind_mps):
    """Total mean-square sea-surface slope, clean surface (Cox & Munk 1954): 0.003 + 5.12e-3 U."""
    return 0.003 + 5.12e-3 * jnp.maximum(wind_mps, 0.0)


def sea_glint_luminance(x_surf, cam, lpos, laxis, th, i0, wind_mps, c, cq, phi2):
    """Glint luminance (cd/m^2) of sea-surface point x_surf (z = 0) seen from cam, lit by one lamp (all in air,
    above the surface). Zero when the lamp or camera is below the surface."""
    s = lpos - x_surf
    v = cam - x_surf
    s_hat = _unit(s)
    v_hat = _unit(v)
    n_hat = _unit(s_hat + v_hat)
    cos_b = jnp.clip(n_hat[2], 1e-3, 1.0)
    tan2 = (1.0 - cos_b * cos_b) / (cos_b * cos_b)
    s2 = cox_munk_sigma2(wind_mps)
    p = jnp.exp(-tan2 / s2) / (jnp.pi * s2)
    cos_w = jnp.dot(s_hat, n_hat)
    cos_v = jnp.clip(v_hat[2], 1e-3, 1.0)
    En = lamp_illuminance_at(x_surf, lpos, laxis, th, i0, c, cq, phi2)
    L = fresnel_unpolarized(cos_w) * En * p / (4.0 * cos_v * cos_b ** 4)
    return jnp.where((lpos[2] > 0.0) & (cam[2] > 0.0), L, 0.0)
