"""Camera + lamp capability model (SYSTEM.md D1, D4): `capability`, `clutter_density`, `max_map_range`, `fov`,
`power_w`, and the camera specs.

Per colour band b in (R, G, B):
  radiometry   lamp-lit target radiance, single-scatter veil in front of AND behind the target (the target occludes
               the veil behind it, so an unlit target still shows as a silhouette), forward-scatter glow, ambient light
               (Duntley: target and background seen through path radiance L_inf (1 - e^{-cr})), lens veiling glare
               from lamps in view, sea-surface glint of searchlights (ASV); optics.py does the F0 physics.
  photons      electrons/s per pixel = k_b L, k_b = (pi tau / 4N^2) A_px N_b / n^2 (flat port underwater: radiance
               crossing water->air drops by n^2), N_b = photo-electrons per lumen in band b for the source spectrum
               (blackbody at a CCT through a Gaussian channel response with the datasheet QE).
  exposure     auto-exposure (default): exposure first, then gain, so that the brightest SIGNIFICANT image region
               (area >= a_sig of the frame: the veil along the boresight or a lamp beam, the halo of a lamp in view,
               a glint patch, or the target itself if it is large) sits at setpoint x full scale. Clipping when even
               t_min cannot hold it. Manual mode: fixed (t, gain). Motion blur = angular rate x t x f_px.
  noise        shot + read + quantization (output bit depth at the chosen gain) + PRNU, plus background structure
               k_struct x background (veil/space-light non-uniformity at the target scale; does not average out).
               The last term is the physical replacement of the invented contrast gate C_L: at high photon counts
               SNR -> sqrt(3) C / k_struct over the three bands, i.e. a liminal contrast ~ z k_struct / sqrt(3).
               k_struct is fitted on small uniform targets (Pohang day buoys, K_STRUCT) and SWEPT.
  detection    p_det = p_max x TTPF(cycles across min(w, h); N50) x P(SNR > threshold) (automated detector, not a
               human observer): N50 and the detector ceiling p_max depend on the scene light level (sky/ambient
               illuminance medium.ambient_lux, log-interpolated between night / twilight / day anchors), fitted on a
               domain-trained CNN detector on real maritime frames (CHECK_camera_maritime.md: N50 9.1 day, 8.8
               twilight, 16.1 night cycles; p_max 0.95 / 0.67 / 0.79). Threshold from a per-frame false-alarm
               budget over the frame's resolution cells (Rose-type criterion derived, not assumed:
               z = Phi^-1(1 - FA_frame / N_cells), ~5 for 1 % FA/frame on a 2 MP frame).
  identity     shape: TTPF(cycles; id_ratio x N50) x the same SNR factor (id_ratio 1.5: a trained detector names
               what it detects, see ID_RATIO; Johnson's human 4.0 is the pessimistic sweep end); colour: best band-pair
               chromatic SNR (a red buoy whose red band is lost to the medium reads as unknown); warm: 0.
  position     bearing from pixel quantisation, blur and centroid noise; range from the monocular size cue unless
               the spec is stereo (sigma_r = r^2 sigma_d / (f b)).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from lumen.core.types import ATTR_COLOUR, ATTR_SHAPE, N_ATTR, Capability, ClutterCtx, Lights, Medium, SensorPose
from lumen.core.types import SurfacePhys, TargetPhys
from lumen.phys import lamp as lampmod
from lumen.phys import medium as mediummod
from lumen.world.catalog import N_COLOUR, N_SHAPE
from lumen.phys import optics

H_PLANCK, C_LIGHT = 6.62607015e-34, 2.99792458e8
# R, G, B Gaussian channel centres and width, shared with the water band model (medium.band_weights) so the camera
# sees the same bands the medium attenuates. R 630 nm = IMX265 EMVA red test wavelength (W8; was 600, SWEPT 600-650
# via make_spec(red_nm=...)); G/B 530/460 = Sony colour CFA peaks (ASSUMED).
CHANNEL_NM = mediummod.CHANNEL_NM
CHANNEL_SIGMA_NM = mediummod.CHANNEL_SIGMA_NM
LAMP_CCT_K = 6000.0     # common white-LED spectrum for lamp light (Lights carries no spectrum): Lumen 6200 K,
                        # SeaLite 5000-6500 K
AMBIENT_CCT_K = 4100.0  # moonlight colour temperature (ASSUMED; twilight is bluer)
RETRO_CONE = math.radians(1.0)   # retroreflector observation half-width (water.yaml targets; ASSUMED)

# Automated-detector constants (CHECK_camera_maritime.md, Pohang Canal + PoLaRIS, YOLO11s fine-tuned on PoLaRIS,
# held-out frames; Bernoulli MLE of p_max x TTPF(min(w, h) / 2 / N50), 1-min block bootstrap CIs). The light level
# is the sky (ambient) illuminance from the sun elevation of the frames (NOAA formula; Schlyter twilight values):
# night frames sun -6.2..-7.1 deg = 1.1-2.9 lx sky (the canal itself was lit, >= 0.3-3 lx on targets), twilight
# -5.0..-5.8 deg = 4.3-8.6 lx, day 33-35 deg (3e4 lx, ASSUMED level). Anchors: night at the night frames' upper end
# (3 lx, just below civil-twilight end 3.41 lx), twilight at its lower end (4.5 lx), day 3e4 lx. Below the night
# anchor (lumen's moonless or moonlit nights, lamp-lit targets) the night values hold (jnp.interp clamps): the
# data's night is a dark scene with locally lit targets, which is what a lamp gives. Twilight p_max < night p_max
# is significant (shared-A fit: delta nll 8.7, LR 17).
LIGHT_LUX = (3.0, 4.5, 3.0e4)          # night, twilight, day anchors (lx, medium.ambient_lux)
N50_DET_LIGHT = (16.1, 8.8, 9.1)       # cycles across min(w, h): night [4.7, 26.9], twilight [6.0, 15.9], day [8.2, 10.5]
P_MAX_LIGHT = (0.79, 0.67, 0.95)       # detector ceiling: night [0.69, 0.98], twilight [0.57, 1], day [0.93, 0.97]
ID_RATIO = 1.5                         # identification N50 / detection N50 for a trained detector's class call.
                                       # Evidence: the PoLaRIS CNN's class was right 93-100 % of the time at detection
                                       # size (CHECK_camera_maritime §2); RoboBoat/RobotX practice trusts camera labels
                                       # (colour + shape of buoys) out to 30 m by day (UF-MIL vrx_classifier.py:175,
                                       # RESEARCH_detect_far_identify_near.md), ~1-1.5x the detection N50 for a 0.45 m
                                       # ball. Johnson 1958 recognition (4.0) is a human-observer criterion and the
                                       # pessimistic end (lead decision 2026-12-06 ~23:45Z; SWEPT [1, 4])
# Off-domain sensitivity (COCO YOLO11x 'boat' on the same frames, min(w, h)): day N50 29.8 [26, 34.5], p_max 0.83;
# twilight/night recall <= 0.9 % (blind: domain effect, not photons). Use via make_spec(**DETECTOR_COCO).
DETECTOR_COCO = dict(n50_det=(39.5, 39.5, 29.8), p_max=(0.013, 0.013, 0.83))
# Background-structure noise for small uniform targets (the detection cue is their mean contrast): profile
# likelihood of camera.capability's own SNR form on Pohang day buoys (CHECK §10): 0.050 [0.040, 0.063] (= 0.032 in
# the single-band form C / k of the CHECK §3 fit; camera.py sums three bands). With c_min_dn raised to 10-13 DN the
# DN gate explains the same buoys about as well (13.3 DN + k 0.016: delta nll -2.4), but DN in 8-bit sRGB does not
# carry over to a 12-bit linear pipeline, so c_min_dn stays 2 and 10-13 DN is the sensitivity.
# Large structured targets (ships) show no such gate (< 2e-4); surfaces in max_map_range keep K_STRUCT_SURFACE.
K_STRUCT = 0.05
K_STRUCT_SURFACE = 0.01


def _planck(lam_m, T):
    return 1.0 / (lam_m ** 5 * (np.exp(H_PLANCK * C_LIGHT / (lam_m * 1.380649e-23 * T)) - 1.0))


def electrons_per_lumen(qe, cct_k, centres=None):
    """Photo-electrons per lumen of a blackbody(cct) source in each Gaussian channel with peak QE qe[3]."""
    cen = CHANNEL_NM if centres is None else np.asarray(centres, float)
    lam = np.linspace(380e-9, 760e-9, 1521)
    S = _planck(lam, cct_k)
    V = 1.019 * np.exp(-285.4 * (lam * 1e6 - 0.559) ** 2)       # Gaussian fit to CIE V (Agrawal 1996)
    lm = 683.0 * np.trapezoid(S * V, lam)
    out = []
    for b in range(3):
        G = np.exp(-0.5 * ((lam * 1e9 - cen[b]) / CHANNEL_SIGMA_NM) ** 2)
        out.append(np.trapezoid(S * qe[b] * G * lam / (H_PLANCK * C_LIGHT), lam) / lm)
    return np.array(out)


class CameraSpec(NamedTuple):
    """Camera hardware + detector settings. All fields are arrays (pytree). Sources: .tmp/W2_sources.md."""
    f_px_air: jnp.ndarray       # focal length in pixels in air (focal / pixel pitch)
    n_h: jnp.ndarray            # active pixels horizontal
    n_v: jnp.ndarray            # active pixels vertical
    flat_port: jnp.ndarray      # 1: underwater housing with a flat port (FOV / f_px / radiance refraction)
    k_lamp: jnp.ndarray         # [3] e-/s per pixel per cd/m^2 of lamp-spectrum radiance, in air (unity gain)
    k_amb: jnp.ndarray          # [3] same for the ambient spectrum
    cfa: jnp.ndarray            # [3] fraction of pixels of each colour (Bayer 0.25, 0.5, 0.25)
    fw_e: jnp.ndarray           # full-well / saturation capacity (e-)
    out_bits: jnp.ndarray       # bit depth of the data the detector sees (8 for H.264/MJPEG, 12 raw)
    read_e: jnp.ndarray         # temporal dark (read) noise (e-)
    prnu: jnp.ndarray           # photo-response non-uniformity (fraction)
    fps: jnp.ndarray
    t_min: jnp.ndarray          # shortest exposure (s)
    t_max: jnp.ndarray          # longest exposure the AE may use (s) (frame period or blur cap)
    g_max: jnp.ndarray          # maximum analog gain (linear)
    ae_manual: jnp.ndarray      # 0 = auto-exposure, 1 = fixed t_fixed / g_fixed
    t_fixed: jnp.ndarray
    g_fixed: jnp.ndarray
    ae_setpoint: jnp.ndarray    # brightest significant region target level (fraction of full scale)
    a_sig: jnp.ndarray          # 'significant' area for AE metering (fraction of the frame)
    k_struct: jnp.ndarray       # background structure noise (fraction of background), fitted (K_STRUCT), SWEPT
    fa_frame: jnp.ndarray       # false alarms per frame the detector threshold allows, SWEPT
    n50_det: jnp.ndarray        # [3] cycles across min(w, h) for 50 % of p_max, at the LIGHT_LUX anchors
    id_ratio: jnp.ndarray       # identification N50 / detection N50 (1.5, ID_RATIO; SWEPT [1, 4])
    n_cap: jnp.ndarray          # max pixels a detector integrates (matched-filter cap), SWEPT
    size_cv: jnp.ndarray        # relative uncertainty of the assumed target size (monocular range), SWEPT
    baseline_m: jnp.ndarray     # stereo baseline (0 = monocular)
    disp_sigma_px: jnp.ndarray  # stereo disparity noise (px)
    n_colour: jnp.ndarray       # number of colour classes (chance level of the colour attribute)
    n_shape: jnp.ndarray        # number of shape classes
    rho_bg: jnp.ndarray         # ambient background radiance factor L_inf = rho_bg E_amb / pi, SWEPT
    vgi: jnp.ndarray            # lens veiling glare index (ISO 9358), SWEPT
    r_min: jnp.ndarray
    r_max: jnp.ndarray          # generous geometric cap (m)
    power_w: jnp.ndarray        # electrical draw (W)
    c_min_dn: jnp.ndarray = jnp.float32(2.0)   # min target-background difference (DN, best band) a detector needs, SWEPT
    oetf: jnp.ndarray = jnp.float32(0.0)       # transfer curve of the data the detector sees: 0 linear (raw), 1 ITU-R BT.709 (encoded video), 2 sRGB (IEC 61966-2-1)
    p_max: jnp.ndarray = jnp.asarray(P_MAX_LIGHT, jnp.float32)      # [3] detector ceiling at the LIGHT_LUX anchors
    light_lux: jnp.ndarray = jnp.asarray(LIGHT_LUX, jnp.float32)    # [3] night / twilight / day anchors (lx)


def _bt709(x):
    """ITU-R BT.709-6 opto-electronic transfer function on normalised linear signal x in [0, 1]."""
    x = jnp.clip(x, 0.0, 1.0)
    return jnp.where(x < 0.018, 4.5 * x, 1.099 * jnp.power(jnp.maximum(x, 0.018), 0.45) - 0.099)


def _srgb(x):
    """IEC 61966-2-1 sRGB encoding on normalised linear signal x in [0, 1]."""
    x = jnp.clip(x, 0.0, 1.0)
    return jnp.where(x <= 0.0031308, 12.92 * x, 1.055 * jnp.power(jnp.maximum(x, 0.0031308), 1 / 2.4) - 0.055)


def _encode(x, oetf):
    return jnp.where(oetf > 1.5, _srgb(x), _bt709(x))


def make_spec(*, pixel_um, n_h, n_v, focal_mm, f_number, qe, fw_e, out_bits, read_e, fps, t_min, t_max, g_max,
              power_w, flat_port=0.0, tau=0.9, prnu=0.01, ae_manual=0.0, t_fixed=None, g_fixed=1.0,
              ae_setpoint=0.8, a_sig=0.01, k_struct=K_STRUCT, fa_frame=0.01, n50_det=N50_DET_LIGHT,
              id_ratio=ID_RATIO, n_cap=1e4, size_cv=0.3, baseline_m=0.0, disp_sigma_px=0.2, n_colour=float(N_COLOUR), n_shape=float(N_SHAPE),
              rho_bg=0.05, vgi=0.02, r_min=0.1, r_max=300.0, cfa=(0.25, 0.5, 0.25), red_nm=None, c_min_dn=2.0,
              oetf=0.0, p_max=P_MAX_LIGHT, light_lux=LIGHT_LUX) -> CameraSpec:
    """n50_det and p_max: a scalar (light-independent) or 3 values at the light_lux anchors (night, twilight, day)."""
    a_px = (pixel_um * 1e-6) ** 2
    cen = None if red_nm is None else (red_nm, CHANNEL_NM[1], CHANNEL_NM[2])   # pair with medium red_nm in sweeps
    geo = math.pi * tau / (4.0 * f_number ** 2) * a_px
    f = jnp.float32
    return CameraSpec(
        f_px_air=f(focal_mm * 1e-3 / (pixel_um * 1e-6)), n_h=f(n_h), n_v=f(n_v), flat_port=f(flat_port),
        k_lamp=jnp.asarray(geo * electrons_per_lumen(qe, LAMP_CCT_K, cen), f),
        k_amb=jnp.asarray(geo * electrons_per_lumen(qe, AMBIENT_CCT_K, cen), f), cfa=jnp.asarray(cfa, f),
        fw_e=f(fw_e), out_bits=f(out_bits), read_e=f(read_e), prnu=f(prnu), fps=f(fps), t_min=f(t_min),
        t_max=f(t_max), g_max=f(g_max), ae_manual=f(ae_manual), t_fixed=f(t_max if t_fixed is None else t_fixed),
        g_fixed=f(g_fixed), ae_setpoint=f(ae_setpoint), a_sig=f(a_sig), k_struct=f(k_struct), fa_frame=f(fa_frame),
        n50_det=_three(n50_det), id_ratio=f(id_ratio), n_cap=f(n_cap), size_cv=f(size_cv), baseline_m=f(baseline_m),
        disp_sigma_px=f(disp_sigma_px), n_colour=f(n_colour), n_shape=f(n_shape), rho_bg=f(rho_bg), vgi=f(vgi),
        r_min=f(r_min), r_max=f(r_max), power_w=f(power_w), c_min_dn=f(c_min_dn), oetf=f(oetf), p_max=_three(p_max),
        light_lux=_three(light_lux))


def _three(x):
    return jnp.broadcast_to(jnp.asarray(x, jnp.float32), (3,))


def detector_at(spec: CameraSpec, ambient_lux):
    """(N50_det, p_max) of the spec's detector at a scene (sky/ambient) illuminance: linear in log10(lux) between
    the night / twilight / day anchors, clamped outside them."""
    x = jnp.log10(jnp.maximum(ambient_lux, 1e-6))
    xp = jnp.log10(spec.light_lux)
    return jnp.interp(x, xp, spec.n50_det), jnp.interp(x, xp, spec.p_max)


# Sony colour-CFA band QE template: FLIR BFS-PGE-31S4C (IMX265) EMVA 1288: B 49.39 % @470, G 58.82 % @525,
# R 45.62 % @630 nm (softwareservices.flir.com/BFS-PGE-31S4/latest/EMVA/EMVA.html).
QE_IMX265 = (0.4562, 0.5882, 0.4939)
# IMX462: QHY5III462 'peak QE over 80 %' (mono) vs IMX265 mono 63.89 % @525 -> scale the template by 0.80/0.639
QE_IMX462 = tuple(q * 0.80 / 0.6389 for q in QE_IMX265)

# Underwater low-light camera: Blue Robotics Low-Light HD USB camera geometry (Sony IMX322/323, 2.8 um, 1920x1080,
# 2.97 mm lens, 80 deg HFOV in air, 30 fps, 5 V x 220 mA) with IMX462-class radiometry (QHY5III462: FW 12 ke-,
# 12-bit ADC, 0.5 e- read noise at high gain, exposure 7 us - 900 s). Output is 8-bit H.264/MJPEG (UVC). f/2.0,
# tau, gain range: ASSUMED. https://bluerobotics.com/store/sensors-cameras/cameras/cam-usb-low-light-r1/,
# https://www.qhyccd.com/planetary-camera-qhy5iii462c/
UW_LOWLIGHT_HD = make_spec(pixel_um=2.8, n_h=1920, n_v=1080, focal_mm=2.97, f_number=2.0, qe=QE_IMX462,
                           fw_e=12000.0, out_bits=8, read_e=0.5, fps=30.0, t_min=7e-6, t_max=1 / 30, g_max=31.6,
                           power_w=1.1, flat_port=1.0, tau=0.9 * 0.92, r_max=60.0, oetf=1.0)
# ASV machine-vision camera: FLIR Blackfly S BFS-PGE-31S4C-C (IMX265, 3.45 um, 2048x1536, 35 fps, 12-bit,
# saturation 10,970 e-, read 2.32 e-, EMVA above), 6 mm f/1.4 C-mount lens (ASSUMED; HFOV 61 deg), PoE ~3 W.
ASV_BFS31S4C = make_spec(pixel_um=3.45, n_h=2048, n_v=1536, focal_mm=6.0, f_number=1.4, qe=QE_IMX265,
                         fw_e=10970.0, out_bits=12, read_e=2.32, fps=35.0, t_min=13e-6, t_max=1 / 35, g_max=15.8,
                         power_w=3.0, r_max=500.0)
# Drone gimbal camera: IMX462-class module with a 60 deg HFOV lens (drone.yaml modalities.camera: f/1.4, 1/60 s
# exposure cap against motion blur), 8-bit stream.
DRONE_IMX462_60 = make_spec(pixel_um=2.9, n_h=1920, n_v=1080, focal_mm=1920 * 2.9e-3 / 2 / math.tan(math.radians(30)),
                            f_number=1.4, qe=QE_IMX462, fw_e=12000.0, out_bits=8, read_e=0.5, fps=60.0, t_min=7e-6,
                            t_max=1 / 60, g_max=31.6, power_w=1.5, r_max=500.0, oetf=1.0)
CAMERAS = {"uw_lowlight_hd": UW_LOWLIGHT_HD, "asv_bfs31s4c": ASV_BFS31S4C, "drone_imx462_60": DRONE_IMX462_60}


# ------------------------------------------------------------------------------------------------ geometry
def _n_medium(spec, medium):
    return jnp.where((spec.flat_port > 0.5) & (medium.is_water > 0.5), optics_n_water(), 1.0)


def optics_n_water():
    return jnp.float32(1.333)


def _half_angles(spec, n):
    """Half FOV in the medium: air half-angle refracted at a flat port, sin(th_w) = sin(th_a) / n."""
    ha = jnp.arctan(0.5 * spec.n_h / spec.f_px_air)
    va = jnp.arctan(0.5 * spec.n_v / spec.f_px_air)
    return jnp.arcsin(jnp.sin(ha) / n), jnp.arcsin(jnp.sin(va) / n)


def fov(spec: CameraSpec):
    """(half_h, half_v, r_min, r_max): half angles in the medium the camera is built for (flat-port housings are
    underwater cameras: refracted FOV)."""
    n = jnp.where(spec.flat_port > 0.5, optics_n_water(), 1.0)
    hh, hv = _half_angles(spec, n)
    return hh, hv, spec.r_min, spec.r_max


def power_w(spec: CameraSpec):
    return spec.power_w


def _in_view(R, cam, p, hh, hv):
    v = R.T @ (p - cam)
    az = jnp.arctan2(v[1], v[0])
    el = jnp.arctan2(v[2], jnp.sqrt(v[0] ** 2 + v[1] ** 2))
    return ((v[0] > 0.0) & (jnp.abs(az) <= hh) & (jnp.abs(el) <= hv)).astype(jnp.float32)


def _ncdf(z):
    return 0.5 * (1.0 + jax.scipy.special.erf(z / jnp.sqrt(2.0)))


def _p_snr(snr, z):
    z0 = _ncdf(-z)
    return jnp.maximum((_ncdf(snr - z) - z0) / (1.0 - z0), 0.0)


# ---------------------------------------------------------------------------------------------- capability
def _band_terms(spec, cam, R, u, rc, r_far, tgt_pos, lights_pos, lights_axis, th, i0, vis, lamp_in_fov, meter_dirs,
                meter_ok, c, om, g, beta, g2, rho, retro, size, kglare, th_min, th_sig, wind, is_air):
    """Radiances (cd/m^2) of one band: lamp-origin terms for the target pixel, background pixel and AE metering."""
    cq, phi2 = optics.forward_params(c, om, g, beta, g2)
    E, rad = optics.target_radiance(tgt_pos, cam, lights_pos, lights_axis, th, i0, vis, c, cq, phi2, rho, retro,
                                    RETRO_CONE, 1.0)
    bs = lambda d, Rr: optics.backscatter(cam, d, Rr, lights_pos, lights_axis, th, i0, c, om, g, cq, phi2, beta, g2)
    B_t = bs(u, rc)
    B_f = bs(u, r_far)
    glow = rad * optics.glow_frac(rc, size, c, cq, phi2)
    gl_t = lampmod.glare_veil(cam, u, lights_pos, lights_axis, th, i0, lamp_in_fov, c, cq, phi2, kglare, th_min)
    # sea glint at the target's waterline (ASV / air above water)
    x_wl = jnp.array([tgt_pos[0], tgt_pos[1], 0.0])
    glint = jax.vmap(lampmod.sea_glint_luminance, in_axes=(None, None, 0, 0, 0, 0, None, None, None, None))
    gli_t = jnp.sum(glint(x_wl, cam, lights_pos, lights_axis, th, i0, wind, c, cq, phi2)) * is_air
    gli_t = gli_t * jnp.exp(-c * jnp.linalg.norm(cam - x_wl))
    # AE metering: veil along metering rays (to r_far) + glare in those directions, glare halos, glint patches
    m_veil = jax.vmap(lambda d: bs(d, r_far))(meter_dirs)
    m_glare = jax.vmap(lambda d: lampmod.glare_veil(cam, d, lights_pos, lights_axis, th, i0, lamp_in_fov, c, cq,
                                                    phi2, kglare, th_min))(meter_dirs)
    meter_rays = jnp.max((m_veil + m_glare) * meter_ok)
    halo = lampmod.glare_halo_peak(cam, lights_pos, lights_axis, th, i0, lamp_in_fov, c, cq, phi2, kglare, th_sig)
    # glint where each lamp axis meets the sea (if it points down and the spot is in view)
    tt = jnp.where(lights_axis[:, 2] < -1e-3, -lights_pos[:, 2] / jnp.minimum(lights_axis[:, 2], -1e-3), 0.0)
    hits = lights_pos + tt[:, None] * lights_axis
    hits = hits.at[:, 2].set(0.0)

    def glint_at(x):
        return jnp.sum(glint(x, cam, lights_pos, lights_axis, th, i0, wind, c, cq, phi2))
    gl_hits = jax.vmap(glint_at)(hits) * (tt > 0.0) * is_air     # in-view mask applied by the caller
    return dict(rad=rad, E=E, B_t=B_t, B_f=B_f, glow=glow, glare_t=gl_t + gli_t, meter=jnp.maximum(meter_rays, halo),
                glint_hits=gl_hits, hits=hits)


def capability(spec: CameraSpec, pose: SensorPose, lights: Lights, light_vis, tgt_pos, tgt: TargetPhys,
               medium: Medium, ang_rate=0.0, sync_id=0, wind_mps=0.0, return_diag=False):
    """Capability of one look of one camera at one target (types.py contract). Extra keyword inputs not carried by
    the interface types: ang_rate (rad/s platform angular rate -> motion blur), sync_id (the camera's strobe sync
    id, matched against Lights.sync_id), wind_mps (sea glint slope statistics). return_diag adds a dict."""
    f32 = jnp.float32
    cam = pose.pos
    R = pose.R
    n = _n_medium(spec, medium)
    hh, hv = _half_angles(spec, n)
    f_px = spec.f_px_air * n                                    # paraxial focal length in the medium
    d = tgt_pos - cam
    r = jnp.sqrt(jnp.sum(d * d) + 1e-12)
    rc = jnp.maximum(r, 0.1)
    u = d / rc
    in_fov = _in_view(R, cam, tgt_pos, hh, hv) * (r >= spec.r_min) * (r <= spec.r_max)
    # effective lamp intensity for this camera (strobes: full flux if synced, else time-averaged)
    synced = (lights.sync_id == sync_id) & (lights.duty < 1.0)
    flux_eff = lights.flux_lm * lights.on * jnp.where(synced, 1.0, lights.duty)
    i0 = flux_eff / optics.omega(lights.half_angle)
    t_cap = jnp.min(jnp.where(synced & (lights.on > 0.5), lights.duty / spec.fps, 1e9))   # exposure within pulse
    t_max = jnp.minimum(spec.t_max, t_cap)
    lamp_in_fov = jax.vmap(lambda p: _in_view(R, cam, p, hh, hv))(lights.pos) * \
        (jnp.linalg.norm(lights.pos - cam, axis=1) > 0.05)
    # metering rays: boresight + each lamp's beam 1 m out (both only if in view)
    aim_pts = lights.pos + lights.axis * 1.0
    mdirs = jnp.concatenate([R[:, 0][None, :], aim_pts - cam], axis=0)
    mdirs = mdirs / jnp.maximum(jnp.linalg.norm(mdirs, axis=1, keepdims=True), 1e-9)
    mok = jnp.concatenate([jnp.ones(1, f32), jax.vmap(lambda p: _in_view(R, cam, p, hh, hv))(aim_pts) * lights.on])
    c_min = jnp.maximum(jnp.min(medium.c), 1e-4)
    r_far = jnp.clip(5.0 / c_min, rc + 0.1, 100.0)
    w_px = tgt.width * f_px / rc
    h_px = tgt.height * f_px / rc
    n_px = w_px * h_px
    n_pix = spec.n_h * spec.n_v
    omega_fov = 4.0 * hh * hv
    th_sig = jnp.sqrt(spec.a_sig * omega_fov / jnp.pi)
    th_min = jnp.maximum(1.0 / f_px, jnp.radians(0.1))
    kglare = lampmod.lens_glare_k(1.0) * spec.vgi
    is_air = 1.0 - medium.is_water
    size = jnp.sqrt(tgt.width * tgt.height)

    bt = jax.vmap(_band_terms, in_axes=(None, None, None, None, None, None, None, None, None, None, None, None, None,
                                        None, None, 0, 0, None, None, None, 0, None, None, None, None, None, None,
                                        None))(
        spec, cam, R, u, rc, r_far, tgt_pos, lights.pos, lights.axis, lights.half_angle, i0, light_vis, lamp_in_fov,
        mdirs, mok, medium.c, medium.omega, medium.g, medium.back_beta, medium.back_g2, tgt.rho, tgt.retro, size,
        kglare, th_min, th_sig, wind_mps, is_air)
    # glint hit spots count for metering only if in view
    hit_view = jax.vmap(lambda p: _in_view(R, cam, p, hh, hv))(bt["hits"][0])
    glint_meter = jnp.max(bt["glint_hits"] * hit_view[None, :], axis=1)          # [3]

    T = jnp.exp(-medium.c * rc)
    fill = jnp.minimum(n_px, 1.0)
    rad_scale = 1.0 / (n * n)                                    # radiance into the housing (n^2 law)
    k_l = spec.k_lamp * rad_scale
    k_a = spec.k_amb * rad_scale
    E_amb = medium.ambient_lux
    L_inf = spec.rho_bg * E_amb / jnp.pi
    L_t_amb = tgt.rho * E_amb / jnp.pi
    # electron RATES per pixel (e-/s at unity gain), per band
    tgt_rate = k_l * (fill * bt["rad"] * T + bt["glow"] * fill + bt["B_t"] + (1.0 - fill) * (bt["B_f"] - bt["B_t"])
                      + bt["glare_t"]) \
        + k_a * (fill * L_t_amb * T + (1.0 - fill) * L_inf * T + L_inf * (1.0 - T))
    bg_rate = k_l * (bt["B_f"] + bt["glare_t"]) + k_a * L_inf
    meter_rate = k_l * jnp.maximum(bt["meter"], glint_meter) + k_a * L_inf
    tgt_sig = (n_px >= spec.a_sig * n_pix).astype(f32)
    bright = jnp.max(jnp.maximum(meter_rate, tgt_rate * tgt_sig))
    bright = jnp.maximum(bright, 1e-12)
    # ---- exposure
    t_need = spec.ae_setpoint * spec.fw_e / bright
    t_ae = jnp.clip(t_need, spec.t_min, t_max)
    g_ae = jnp.clip(t_need / t_ae, 1.0, spec.g_max)
    t = jnp.where(spec.ae_manual > 0.5, jnp.minimum(spec.t_fixed, t_max), t_ae)
    gain = jnp.where(spec.ae_manual > 0.5, spec.g_fixed, g_ae)
    e_sat = spec.fw_e / gain
    blur_px = jnp.abs(ang_rate) * t * f_px
    e_t = tgt_rate * t
    e_b = bg_rate * t
    clip_t = (e_t >= e_sat).astype(f32)
    e_tc = jnp.minimum(e_t, e_sat)
    e_bc = jnp.minimum(e_b, e_sat)
    blur_fill = w_px / (w_px + blur_px + 1e-9)
    de = jnp.abs(e_tc - e_bc) * blur_fill
    q_step = e_sat / (2.0 ** spec.out_bits)
    var_px = e_tc + spec.read_e ** 2 + q_step ** 2 / 12.0 + (spec.prnu * e_tc) ** 2
    n_b = jnp.clip(n_px * spec.cfa, spec.cfa, spec.n_cap * spec.cfa)
    snr_b = de * jnp.sqrt(n_b) / jnp.sqrt(var_px + n_b * (spec.k_struct * e_bc) ** 2)
    snr = jnp.sqrt(jnp.sum(snr_b ** 2) + 1e-20)
    # ---- detection
    n_cells = n_pix / jnp.maximum(n_px, 1.0)
    p_fa_cell = jnp.clip(spec.fa_frame / n_cells, 1e-12, 0.5)
    z_fa = jax.scipy.special.ndtri(1.0 - p_fa_cell)
    # cycles across the minimum dimension (Johnson; the fitted N50 uses min(w, h)); motion blur smears the width
    cycles = jnp.minimum(w_px / jnp.sqrt(1.0 + blur_px ** 2), h_px) / 2.0
    n50, p_max = detector_at(spec, E_amb)
    n50_id = spec.id_ratio * n50
    # minimum digital contrast: summed-pixel SNR alone lets ~1 DN of contrast over thousands of pixels "detect" a
    # target in a frame that looks black; a real detector needs a few DN in its best band (soft gate, SWEPT 1-5 DN;
    # crane-dark P1 cross-check 2026-12-06)
    # DN difference in the code values the detector sees: linear raw, or BT.709-encoded 8-bit video, where gamma
    # expands dark-level differences and compresses differences on a bright veil (ITU-R BT.709-6 OETF; W10 finding)
    xb = e_bc / e_sat
    xt = jnp.clip(xb + (e_tc - e_bc) * blur_fill / e_sat, 0.0, 1.0)
    dn_enc = jnp.abs(_encode(xt, spec.oetf) - _encode(xb, spec.oetf)) * 2.0 ** spec.out_bits
    dn = jnp.max(jnp.where(spec.oetf > 0.5, dn_enc, de / jnp.maximum(q_step, 1e-12)))
    p_dn = _ncdf((dn - spec.c_min_dn) / (0.3 * spec.c_min_dn + 1e-6))
    p_snr = _p_snr(snr, z_fa) * p_dn
    p_det = p_max * optics.ttpf(cycles, n50) * p_snr * in_fov
    # ---- identity
    gs = 1.0 / spec.n_shape
    p_shape = gs + (1.0 - gs) * optics.ttpf(cycles, n50_id) * p_snr
    rho = tgt.rho
    snr_c = jnp.where(clip_t > 0.5, 0.0, snr_b)                 # a clipped band carries no colour ratio
    sig_rho = rho / jnp.maximum(snr_c, 1e-6)
    ii, jj = jnp.array([0, 0, 1]), jnp.array([1, 2, 2])
    d_rho = jnp.abs(rho[ii] - rho[jj])
    pair = d_rho / jnp.sqrt(sig_rho[ii] ** 2 + sig_rho[jj] ** 2 + 1e-12)
    chroma = jnp.max(d_rho) / jnp.maximum(jnp.mean(rho), 1e-6)
    snr_col = jnp.where(chroma > 0.1, jnp.max(pair), jnp.sqrt(jnp.sum(snr_c ** 2)) * 0.5)
    gc = 1.0 / spec.n_colour
    p_colour = gc + (1.0 - gc) * (2.0 * _ncdf(snr_col / 2.0) - 1.0) * optics.ttpf(cycles, n50)
    p_attr = jnp.zeros(N_ATTR, f32).at[ATTR_SHAPE].set(p_shape).at[ATTR_COLOUR].set(p_colour)
    # ---- position
    s_px = jnp.sqrt(1.0 / 12.0 + blur_px ** 2 / 12.0 + (0.5 * w_px / jnp.maximum(snr, 1.0)) ** 2)
    sigma_xr = rc * s_px / f_px
    sigma_z = rc * jnp.sqrt(1.0 / 12.0 + (0.5 * h_px / jnp.maximum(snr, 1.0)) ** 2) / f_px
    var_mono = (rc * spec.size_cv) ** 2 + (rc * s_px * jnp.sqrt(2.0) / jnp.maximum(w_px, 1e-3)) ** 2
    var_st = (rc * rc * spec.disp_sigma_px / (f_px * jnp.maximum(spec.baseline_m, 1e-6))) ** 2
    var_r = jnp.where(spec.baseline_m > 0.0, 1.0 / (1.0 / var_mono + 1.0 / var_st), var_mono)
    cap = Capability(p_det=p_det, p_attr=p_attr * (p_det > 0), sigma_r=jnp.sqrt(var_r), sigma_xr=sigma_xr,
                     sigma_z=sigma_z, in_fov=in_fov, snr=snr, n_px=n_px)
    if not return_diag:
        return cap
    diag = dict(t=t, gain=gain, bright_rate=bright, e_t=e_t, e_b=e_b, de=de, snr_b=snr_b, clip=clip_t, z_fa=z_fa,
                blur_px=blur_px, B_t=bt["B_t"], B_f=bt["B_f"], rad=bt["rad"], E=bt["E"], glare=bt["glare_t"],
                meter=meter_rate, tgt_rate=tgt_rate, bg_rate=bg_rate, cycles=cycles, n50_det=n50, n50_id=n50_id,
                p_max=p_max, p_dn=p_dn,
                contrast=jnp.abs(tgt_rate - bg_rate) / jnp.maximum(bg_rate + tgt_rate, 1e-30))
    return cap, diag


# --------------------------------------------------------------------------------------- clutter / map range
K_GLINT_FA = 0.0   # glint false alarms per frame per unit Cox-Munk slope variance, SWEPT [0, 1] (no source)


def clutter_density(spec: CameraSpec, pose: SensorPose, medium: Medium, ctx: ClutterCtx, r):
    """False detections per m^2 of footprint per look at ranges r [NR]: the detector's per-frame false-alarm budget
    spread uniformly over the frame's solid angle (fa_frame / (Omega_fov r^2)), plus sea-glint spots (SWEPT)."""
    n = _n_medium(spec, medium)
    hh, hv = _half_angles(spec, n)
    om = 4.0 * hh * hv
    wind = 2.0 * jnp.maximum(ctx.sea_state, 0.0)        # rough Douglas sea state -> wind (m/s); only for the swept term
    fa = spec.fa_frame + K_GLINT_FA * lampmod.cox_munk_sigma2(wind) * (1.0 - medium.is_water)
    rr = jnp.maximum(jnp.asarray(r), 0.1)
    return fa / (om * rr * rr)


def max_map_range(spec: CameraSpec, pose: SensorPose, medium: Medium, surface: SurfacePhys):
    """Range at which a large diffuse surface (visible reflectance 0.3, ASSUMED: SurfacePhys has no visible albedo)
    is still seen by ambient light alone (lamps are not in this signature): Duntley contrast C(r) = C0 e^{-cr} must
    exceed the camera's liminal contrast z K_STRUCT_SURFACE (large structured surfaces: no small-target gate), and
    the photon SNR must clear z. 0 in darkness."""
    rho_s = 0.3
    E = medium.ambient_lux
    n = _n_medium(spec, medium)
    k = spec.k_amb[1] / (n * n)
    L = rho_s * E / jnp.pi
    e = k * L * spec.t_max * spec.g_max                          # brightest the camera can make it
    e = jnp.minimum(e, spec.fw_e)
    c0 = jnp.abs(rho_s - spec.rho_bg) / jnp.maximum(spec.rho_bg, 1e-3)
    z = 5.0
    snr0 = e * c0 / jnp.sqrt(e + spec.read_e ** 2 + 1e-9) * jnp.sqrt(spec.n_cap)
    c_g = jnp.maximum(medium.c[1], 1e-6)
    r_con = jnp.log(jnp.maximum(c0 / (z * K_STRUCT_SURFACE), 1.0)) / c_g
    r_snr = jnp.log(jnp.maximum(snr0 / z, 1.0)) / c_g
    return jnp.minimum(jnp.minimum(r_con, r_snr), spec.r_max)


MAP_SURF_M = 1.0     # side of the surface patch for lit map range (m); a piling/wall face seen as >= 1 m^2 (ASSUMED)


def map_range_lit(spec: CameraSpec, pose: SensorPose, lights: Lights, medium: Medium, n: int = 16):
    """Slant range along the boresight out to which a large diffuse surface (MAP_SURF_M square, grey reflectance 0.3
    as max_map_range) is detected with p >= 0.5 under the robot's own lamps plus ambient light: the camera's free-space
    evidence range (SYSTEM.md D7, 'lit camera free space'). A camera that would have seen a piling or wall there and
    did not is evidence the space is open. Max over a log range grid (0.3 m .. min(r_max, 100 m))."""
    f32 = jnp.float32
    r_hi = jnp.minimum(spec.r_max, 100.0)
    r = 0.3 * (r_hi / 0.3) ** jnp.linspace(0.0, 1.0, n)
    tgt = TargetPhys(width=f32(MAP_SURF_M), height=f32(MAP_SURF_M), rho=jnp.full(3, 0.3, f32), rho_nir=f32(0.3),
                     retro=f32(0.0), ts_db=f32(0.0), dT_K=f32(0.0), shape=jnp.int32(0), colour=jnp.int32(-1),
                     warm=jnp.int32(0))
    lv = jnp.ones(lights.pos.shape[0], f32)
    pd = jax.vmap(lambda rr: capability(spec, pose, lights, lv, pose.pos + rr * pose.R[:, 0], tgt, medium).p_det)(r)
    return jnp.max(jnp.where(pd >= 0.5, r, 0.0))
