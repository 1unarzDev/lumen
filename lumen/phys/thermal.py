"""Thermal (LWIR microbolometer) capability model (SYSTEM.md D1, D4 "Thermal").

One sensor x one target per call, pure jax.numpy. Sensor frame x boresight, y left, z up; `tgt_pos` is the centre of
the target's vertical extent (as lidar/sonar). Only the part above the water is visible: a person in the water shows
only head and shoulders, i.e. the caller gives that target its above-water height, and a sensor in water sees nothing
(LWIR absorption in water ~1e3 /m).

    n_across = d_c / (r * IFOV)                     pixels across the critical dimension d_c = sqrt(w * h_vis)
    dT_app   = |dT| exp(-c_lwir r) * f_px           f_px = pixel fill: min(1, w/(r IFOV)) min(1, h_vis/(r IFOV))
    SNR      = dT_app / sqrt(NETD^2 + sigma_clutter^2)    sigma_clutter = target-scale background (scene) spread
    p_det    = p_max * TTPF(n_across / N50_DET) * Phi(SNR - z_th),  z_th = Phi^-1(1 - p_fa_px)
    p_attr[ATTR_WARM] = 0.5 + 0.5 * TTPF(n_across / N50_REC) * Phi(SNR - z_th)   (binary call; chance = 0.5)
TTPF (Johnson target transfer probability function, NVESD): P = x^E / (1 + x^E), E = 2.7 + 0.7 x, x = N / N50.
N50 detection is the automated-detector value fitted on real maritime LWIR (Pohang Canal, radiometric 640 x 512,
YOLO11s fine-tuned on PoLaRIS TIR labels, held out; CHECK_camera_maritime.md §5/§10): 13.9 [8.7, 21.3] px across
sqrt(w h) (twilight + night pooled, n 1686; night 16.5, twilight 9.8). The detector was weak (val mAP50 0.33), so this is an upper
bound on what a good detector needs; its ceiling (A 0.58 [0.44, 0.73]) is NOT carried over (p_max = 1). FLIR TN_0002's 1.5 px
(detection) / 6 px (recognition) are human-observer numbers; recognition keeps their ratio (4) on top of the fitted
detection N50. The clutter term: real maritime scenes are clutter-limited, target-scale background spread 0.24 K
(night buoys) - 0.73 K (day ships) vs NETD 0.05 K. It applies to small uniform targets, whose cue is their mean
contrast (lumen's catalog); structured vessels in the data are detected regardless of mean dT (no gate measurable).
This module uses the NVESD sqrt(area) convention for the critical dimension.
Thermal has no range measurement: sigma_r comes from intersecting the bearing with the water/ground plane (sensor
height h above the target): sigma_r = (r^2 + h^2) / h * sigma_dep; sigma_dep = sqrt(IFOV^2/12 + sigma_att^2).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr, ndtri

from ..core.types import ATTR_WARM, N_ATTR, Capability, ClutterCtx, Lights, Medium, SensorPose, SurfacePhys, TargetPhys

Array = jnp.ndarray
D2R = math.pi / 180.0
N50_DETECT_FLIR, N50_RECOG_FLIR, N50_IDENT_FLIR = 1.5, 6.0, 12.0   # FLIR TN_0002, human observer (px across d_c)
N50_DETECT = 13.9          # automated detector, px across sqrt(w h): Pohang LWIR twilight + night pooled fit (CHECK §10)
REC_RATIO = N50_RECOG_FLIR / N50_DETECT_FLIR          # 4: recognition / detection (FLIR TN_0002, = Johnson 4.0 / 1.0)
N50_RECOG = REC_RATIO * N50_DETECT
SIGMA_CLUTTER_K = 0.25     # target-scale LWIR background spread (K): Pohang night buoys 0.235 (p75 0.41); night ships
                           # 0.39, day ships 0.73 (port). SWEPT [0.05 (NETD-limited), 0.7]
TTPF_E = (2.7, 0.7)                                   # Johnson TTPF exponent E = 2.7 + 0.7 N/N50 (NVESD)
P_FA_PX = 1e-4             # per-pixel hot-spot false-alarm probability of the detector threshold (SWEPT 1e-6-1e-2)
SIGMA_ATT = 0.2 * D2R      # platform attitude/pointing error, 1 sigma (SWEPT 0.05-1 deg)
WARM_CLUTTER_FRAC = 0.1    # fraction of ClutterCtx discrete clutter that is warm (SWEPT 0-0.5)


class ThermalSpec(NamedTuple):
    n_h: Array          # pixels horizontally
    n_v: Array          # pixels vertically
    ifov: Array         # rad per pixel (pitch / focal length)
    netd: Array         # K
    sigma_clutter: Array    # K, target-scale background spread (added in quadrature to NETD)
    p_max: Array        # detector ceiling for large targets (1: the measured weak-detector ceiling is not carried over)
    frame_hz: Array
    n50_det: Array
    n50_rec: Array
    p_fa_px: Array
    sigma_att: Array
    power: Array        # W


def _spec(n_h, n_v, ifov, netd_mk, frame_hz, power, sigma_clutter=SIGMA_CLUTTER_K, n50_det=N50_DETECT, p_max=1.0):
    f = lambda x: jnp.asarray(x, jnp.float32)
    return ThermalSpec(f(n_h), f(n_v), f(ifov), f(netd_mk * 1e-3), f(sigma_clutter), f(p_max), f(frame_hz),
                       f(n50_det), f(REC_RATIO * n50_det), f(P_FA_PX), f(SIGMA_ATT), f(power))


# Teledyne FLIR Boson 640 datasheet 102-2013-40 Rel 340 (03/2021): 640 x 512, 12 um VOx; 14 mm lens = 32 deg HFOV
# (Table 11); NETD industrial <40 / professional <50 / consumer <60 mK (Table 13); 60 Hz (8.6 Hz export);
# 500-1550 mW (1.0 W used). IFOV = 12 um / 14 mm = 0.857 mrad.
def boson640(focal_mm: float = 14.0, netd_mk: float = 50.0, **kw):
    return _spec(640, 512, 12e-6 / (focal_mm * 1e-3), netd_mk, 60.0, 1.0, **kw)


# Teledyne FLIR Lepton 3.5 (datasheet / lit:E in drone.yaml): 160 x 120, 12 um, 57 deg HFOV, <50 mK, 8.7 Hz,
# 150 mW (650 mW during shutter). IFOV from the HFOV: 2 tan(28.5 deg) / 160 = 6.79 mrad (centre pixel).
def lepton35(netd_mk: float = 50.0, **kw):
    return _spec(160, 120, 2.0 * math.tan(28.5 * D2R) / 160.0, netd_mk, 8.7, 0.15, **kw)


BOSON640 = boson640()
LEPTON35 = lepton35()


def fov(spec: ThermalSpec):
    """(half_h, half_v, r_min, r_max): tangent-plane half angles; no hard range window (inf)."""
    hh = jnp.arctan(0.5 * spec.n_h * spec.ifov)
    hv = jnp.arctan(0.5 * spec.n_v * spec.ifov)
    return hh, hv, jnp.asarray(0.0, jnp.float32), jnp.asarray(jnp.inf, jnp.float32)


def revisit_s(spec: ThermalSpec, range_setting=None):
    return 1.0 / spec.frame_hz


def power_w(spec: ThermalSpec):
    return spec.power


def ttpf(n, n50):
    """x^E / (1 + x^E) evaluated as sigmoid(E log x): the ratio form overflowed to inf/inf = NaN in float32 once
    x > ~33 (a ball inside ~10 m), which made the thermal capability table NaN and, through the belief's undetected
    intensity, killed every track of a suite carrying a thermal camera (ablation 2026-12-06)."""
    x = jnp.maximum(n / n50, 0.0)
    xc = jnp.clip(x, 1e-12, 30.0)
    v = jax.nn.sigmoid((TTPF_E[0] + TTPF_E[1] * xc) * jnp.log(xc))
    return jnp.where(x > 30.0, 1.0, jnp.where(x <= 0.0, 0.0, v))


def capability(spec: ThermalSpec, pose: SensorPose, lights: Lights, light_vis, tgt_pos, tgt: TargetPhys,
               medium: Medium) -> Capability:
    air = 1.0 - medium.is_water
    half = 0.5 * tgt.height
    z_lo = jnp.maximum(tgt_pos[2] - half, 0.0)
    z_hi = tgt_pos[2] + half
    h_vis = jnp.maximum(z_hi - z_lo, 0.0)
    p_vis = jnp.array([tgt_pos[0], tgt_pos[1], 0.5 * (z_lo + z_hi)])
    d = pose.R.T @ (p_vis - pose.pos)
    r = jnp.maximum(jnp.linalg.norm(d), 1e-3)
    hh, hv, _, _ = fov(spec)
    tan_h = d[1] / jnp.maximum(d[0], 1e-6)
    tan_v = d[2] / jnp.maximum(d[0], 1e-6)
    in_fov = ((d[0] > 0.0) & (jnp.abs(tan_h) <= jnp.tan(hh)) & (jnp.abs(tan_v) <= jnp.tan(hv))
              & (h_vis > 0.0)).astype(jnp.float32) * air
    px = r * spec.ifov                                    # pixel footprint at the target (m)
    d_c = jnp.sqrt(tgt.width * h_vis)
    n_across = d_c / px
    fill = jnp.minimum(1.0, tgt.width / px) * jnp.minimum(1.0, h_vis / px)
    dT = jnp.abs(tgt.dT_K) * jnp.exp(-medium.c_lwir * r) * fill
    snr = dT / jnp.sqrt(spec.netd ** 2 + spec.sigma_clutter ** 2)
    z_th = ndtri(1.0 - spec.p_fa_px)
    p_snr = ndtr(snr - z_th)
    p_det = spec.p_max * ttpf(n_across, spec.n50_det) * p_snr * in_fov
    p_warm = (0.5 + 0.5 * ttpf(n_across, spec.n50_rec) * p_snr) * in_fov
    p_attr = jnp.zeros(N_ATTR).at[ATTR_WARM].set(p_warm)
    h = pose.pos[2] - p_vis[2]
    s_dep = jnp.sqrt(spec.ifov ** 2 / 12.0 + spec.sigma_att ** 2)
    sigma_r = jnp.where(h > 0.1, jnp.minimum((r * r + h * h) / jnp.maximum(h, 0.1) * s_dep, 1e3), 1e3)
    s_ang = r * s_dep
    return Capability(p_det=p_det, p_attr=p_attr, sigma_r=sigma_r, sigma_xr=s_ang, sigma_z=s_ang, in_fov=in_fov,
                      snr=snr, n_px=tgt.width * h_vis / (px * px))


def clutter_density(spec: ThermalSpec, pose: SensorPose, medium: Medium, ctx: ClutterCtx, r):
    """False hot spots per m^2 per look at horizontal ground ranges r [NR]: per-pixel threshold crossings over the
    pixel's ground footprint (r IFOV) x (r IFOV / sin grazing) plus warm discrete clutter. 0 underwater."""
    r = jnp.maximum(jnp.asarray(r, jnp.float32), 0.1)
    h = jnp.maximum(pose.pos[2], 0.1)
    sl = jnp.sqrt(r * r + h * h)
    sin_g = h / sl
    a_px = (sl * spec.ifov) ** 2 / sin_g
    noise = spec.p_fa_px / a_px
    return (noise + WARM_CLUTTER_FRAC * ctx.clutter_density) * (1.0 - medium.is_water)


def max_map_range(spec: ThermalSpec, pose: SensorPose, medium: Medium, surface: SurfacePhys):
    """Thermal returns no geometry (passive, no range)."""
    return jnp.asarray(0.0, jnp.float32)
