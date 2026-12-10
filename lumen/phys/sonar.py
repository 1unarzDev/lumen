"""Active sonar capability model (SYSTEM.md D1, D4 "Sonar"; REALITY.md §1 "Sonar locates but doesn't identify").

One sensor x one target per call, pure jax.numpy, vmapped by callers. Levels in dB re 1 uPa @ 1 m; TS in dB re 1 m^2.
Sensor frame: x boresight, y left, z up. `tgt_pos` is the centre of the target's vertical extent (as lidar); the
acoustic point is that centre clipped to the water (z <= 0), so a floating buoy echoes at its waterline.

Sonar equation in energy (matched-filter) form, which holds for CW and chirp pulses alike:
    SNR = E_s / (N + E_r)
    E_s = ESL - 2 TL + TS                      ESL = SL + 10 log10(tau): source energy level (dB re 1 uPa^2 s @ 1 m)
    N   = NSD - DI                             NSD: noise spectral density (dB re 1 uPa^2/Hz); DI of the receive beam
    E_r = ESL - 2 TL + S_b + 10 log10(A)       bottom reverberation, only where the vertical beam reaches the seabed
    TL  = 20 log10 r + alpha r                 alpha = Medium.alpha_ac (dB/m; fill it with alpha_fg() for the
                                               sonar's frequency, Francois & Garrison 1982)
    NSD = 10 log10(10^(Nth/10) + 10^(Nw/10)),  Nth = -15 + 20 log f (Mellen 1952 thermal noise),
                                               Nw = 50 + 7.5 w^0.5 + 20 log f - 40 log(f + 0.4) (Coates 1990 wind
                                               noise, the Wenz sea-state curves), f in kHz, w wind speed (m/s)
    DI  = 10 log10(4 pi / (theta_h theta_v))   receive beam widths (rad)
    S_b = mu + 10 log10(sin^2 theta_g)         Lambert's law, mu = ClutterCtx.bottom_sb_db (Mackenzie 1961: -27 dB)
    A   = dr r theta_h / cos(theta_g)          insonified seabed patch of one resolution cell
Detection (a CFAR detector at the per-cell P_fa setting, SWEPT). The image background, normalised to its mean
B = N + E_r, follows the statistics measured on real Gemini 720is / 1200ik frames (UATD, docs/knowledge/
CHECK_sonar_uatd.md, results/real/sonar_uatd_cfar.csv), in both noise- and reverberation-dominated regions:
    body:      K-distributed, I = g E, E ~ Exp(1), texture g ~ Gamma(nu, 1/nu), nu = k_shape (default 4, SWEPT 2-8;
               k_shape <= 0 gives the Rayleigh body). UATD per-cell ML: nu 4.3 (720 kHz), 4.0 (1200 kHz).
    discretes: unlabelled point-like returns (floats, ropes, fish, ghosts) with a power-law tail in SBR x = I / B:
               P_disc(x) = disc_q (x / 10^1.9)^(-10 / disc_db_dec) per cell. Fitted (nu = 4) to the UATD CA-CFAR
               threshold table at P_fa 1e-3..1e-6: 720 kHz band disc_q 5e-6, 4.0 dB/decade; 1200 kHz band 2e-5,
               6.0 dB/decade. SWEPT x0.3-3 via disc_scale; disc_q = 0 removes the term.
The detector's normalised threshold x_T solves P_body(x_T) + P_disc(x_T) = P_fa (bisection in log x; spec-only, so
vmapped callers compute it once). A Rayleigh (Swerling-1-like) target on the textured background:
    P_d = E_g[exp(-x_T / (g + SNR))].
Rayleigh-only reference: P_d = P_fa^(1/(1+SNR)) (used for the datasheet max-range convention, see below).
False clusters per m^2 (clutter_density) = [P_body(x_T) + P_disc(x_T) / xr_spread] / (dr r theta_h): a speckle
exceedance is one resolution cell, a discrete spans its echo width of xr_spread cells. UATD: ~0.7 per 100 m^2 at
P_fa 1e-5.
Localisation: a point target's echo is xr_spread x the spec beamwidth wide in cross-range (UATD ball -6 dB width
2.1-2.35 deg at 720 kHz vs 1.0 spec; 1.05-1.2 deg at 1200 kHz vs 0.6), so sigma_xr = xr_spread r theta_h / sqrt(12)
(xr_spread default 2.1, SWEPT 1.5-2.5). Imaging FLS has no elevation resolution: sigma_z = r theta_v / sqrt(12).
Sonar reports no identity (p_attr = 0; UATD class echoes differ by only -2..+5 dB re a ball). Optical turbidity does
not enter.

Effective image background (floor_w; default 1 = UATD-calibrated, conservative; 0 = thermal noise + reverberation,
the optimistic end). Thermal noise alone gives a TS -19 dB ball an SNR of ~100 dB at 3-6 m with the Gemini; real
Gemini images show a peak signal-to-background ratio (SBR) of only 27-32 dB there and ~18-19 dB at 6.5 m. The
background therefore adds two terms to N + E_r:
    F    = ESL + floor_rel_db         a constant-level (noise-like) floor; the target's SBR falls 40 log r + 2 alpha r
    E_sc = 10^(sl_db/10) E_s           self-clutter re the target's own echo (beam sidelobes in the same range rows,
                                       image dynamic range), which caps the SBR at -sl_db (flat at 3-5 m in UATD)
fitted to the UATD ball (TS -19 dB) median peak SBR in five range bins at 2.8-6.7 m, with fresh-water absorption
(99 % of the UATD ball frames have c < 1490 m/s): 720 kHz floor_rel_db -76.0, sl_db -30.5 (model 29.9 / 28.9 / 27.7 / 25.2 / 21.6 dB vs UATD
28.9 / 27.3 / 31.1 / 26.8 / 19.1 at 2.8 / 3.6 / 4.2 / 5.3 / 6.7 m); 1200 kHz fitted separately: -77.0, -35.0.
floor_rel_db is defined re the source level, so the fit needs no absolute level: it applies to any sonar in the band
as "the same image quality relative to its own source level". floor_w in (0, 1) lowers both terms by
(1 - floor_w) x 100 dB; floor_w = 0 removes them exactly. The sweep floor_w in [0, 1] is the reported uncertainty.
What UATD can and cannot calibrate: frames are 8-bit, gain-set by the operator (no gain field), TVG range-compensated
and resampled, so absolute levels (SL, TS, noise, floor in uPa) are not measurable. Gain cancels in ratios, so the
SBR, its range trend and the CFAR statistics are usable. The ball's local background is only 1-2 counts, so
quantisation biases the SBR (direction unknown, probably a few dB). The range law beyond the 2.8-6.7 m bins is an
extrapolation (40 log r for a constant raw-level floor). The data fall faster than that at 5-7 m in both bands
(rope-hung targets leaving the vertical main lobe is one candidate; lumen's vertical beam is a hard edge). Not
applied in max_map_range (see there).

Known gap (UATD): CA-CFAR self-masking. A target wider than the guard window (r < ~3 m for 0.5 m targets with a
+-1.9 deg guard) raises its own training mean, and UATD P_d dips to 0.68 / 0.46 at < 3 m. It is not modelled because
it depends on the detector's windows and the target's extended-echo profile. The same mechanism probably drives
UATD's class P_d: extended or sparse targets (plane, cages, bucket) are detected less often than the ball despite
equal or stronger echoes.

Interface note: reverberation and wind noise need ClutterCtx (bottom depth, mu, sea state), which the types.py
capability signature does not carry. `capability` therefore takes an optional keyword `ctx`; without it the model is
noise-limited with thermal noise only (sea state 0, no seabed).

Source levels: only the Gemini 720is SL is published (~198 dB re 1 uPa @ 1 m at 720 kHz, Tritech data in SMRU 2013;
~200 dB and a 70 us pulse in "Imaging Marine Fauna with a Tritech Gemini
720i Sonar", ResearchGate 313237769). Its datasheet max range then defines the reference target the
manufacturers' "max range" means (TS_REF, noise-limited, P_d 0.5 at P_FA_REF, REF_* water, Rayleigh reference
detector: the convention only fixes TS_REF; the ESLs are independent of the detector used for it). The other sonars' ESL is
backed out from their datasheet max range for that same reference target (derive_esl); this is a lower bound where the
datasheet range is a firmware/range-setting cap (Ping360). Every constant: .tmp/W3_sources.md.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.types import N_ATTR, Capability, ClutterCtx, Lights, Medium, SensorPose, SurfacePhys, TargetPhys

Array = jnp.ndarray
D2R = math.pi / 180.0
C_SOUND = 1500.0
G = 9.81
SS_HS = np.array([0.0, 0.05, 0.3, 0.875, 1.875, 3.25, 5.0, 7.5, 11.5, 14.0])   # WMO 3700 mid H_s (m)
PM_COEF = 0.21                                                                 # Pierson-Moskowitz 1964

# reference conditions for "datasheet max range"
REF_T, REF_S, REF_D, REF_PH = 10.0, 35.0, 10.0, 8.0
REF_SEA_STATE = 2.0
P_FA_REF = 1e-6
P_D_REF = 0.5
GEMINI_SL = 198.0            # dB re 1 uPa @ 1 m at 720 kHz (SMRU 2013, Tritech data); ~200 elsewhere (SWEPT 198-200)
GEMINI_TAU = 70e-6           # s, Gemini 720i pulse length ("Imaging Marine Fauna with a Tritech Gemini 720i Sonar")
MACKENZIE_MU = -27.0         # Lambert mu (dB), Mackenzie 1961 JASA 33:1498 (default for ClutterCtx.bottom_sb_db)
K_SHAPE_DEFAULT = 4.0        # K-distribution shape of the image background (UATD 4.3 / 4.0; SWEPT 2-8); <= 0 Rayleigh
N_GAMMA = 96                 # quadrature nodes for the K texture
DISC_X_REF_DB = 19.0         # reference SBR (dB re background mean) at which disc_q is quoted
DISC_Q_720, DISC_DB_DEC_720 = 5e-6, 4.0      # UATD 720 kHz CA-CFAR fit (nu = 4), used for f < 1000 kHz
DISC_Q_1200, DISC_DB_DEC_1200 = 2e-5, 6.0    # UATD 1200 kHz fit, used for f >= 1000 kHz
XR_SPREAD_DEFAULT = 2.1      # echo cross-range width / spec beamwidth (UATD ball -6 dB widths; SWEPT 1.5-2.5)
# effective image background (UATD ball peak SBR vs range, bin medians at 2.8-6.7 m, fresh-water absorption):
# floor energy = ESL + floor_rel_db (a constant-level, noise-like floor: SBR falls 40 log r + 2 alpha r) plus
# self-clutter sl_db re the target's own echo (sidelobe / dynamic-range cap: SBR flat at 3-5 m).
FLOOR_REL_720, SL_DB_720 = -76.0, -30.5      # f < 1000 kHz (720 kHz fit)
FLOOR_REL_1200, SL_DB_1200 = -77.0, -35.0    # f >= 1000 kHz (1200 kHz fit)
FLOOR_SPAN_DB = 100.0        # floor_w < 1 lowers both terms by (1 - floor_w) x 100 dB; floor_w = 0 removes them
FLOOR_W_DEFAULT = 1.0        # 1 = UATD floor (default, conservative), 0 = thermal noise + reverberation only
CLUTTER_TS_MEAN, CLUTTER_TS_SD = -20.0, 5.0   # discrete seabed clutter TS distribution (SWEPT)

# ---- target strengths (dB re 1 m^2) ----------------------------------------------------------------------------
TS_DIVER_OPEN_CIRCUIT = -14.0   # Hollett, Kessel & Pinto 2006 (NURC-PR-2006-002) 100 kHz: exhaled bubbles ~ -14 dB
TS_DIVER_BODY = -22.5           # same: diver without bubbles -20 to -25 dB (rebreather-like)
BLUEROV2_BOX = (0.457, 0.338, 0.254)   # m, BlueROV2 frame (bluerobotics.com)


def ts_sphere(a):
    """Rigid/air-filled sphere radius a >> wavelength (geometric): TS = 10 log10(a^2 / 4)."""
    return 10.0 * jnp.log10(jnp.asarray(a) ** 2 / 4.0)


def ts_cylinder_broadside(a, L, f_hz, c=C_SOUND):
    """Finite cylinder radius a, length L at broadside, ka >> 1: TS = 10 log10(a L^2 / (2 lambda)) (Urick 1983)."""
    lam = c / f_hz
    return 10.0 * jnp.log10(jnp.asarray(a) * jnp.asarray(L) ** 2 / (2.0 * lam))


def ts_convex_average(surface_area):
    """Orientation-averaged geometric backscatter of a convex body = sphere of equal surface area
    (van de Hulst 1957 / Cauchy): sigma_bs = S / (16 pi)."""
    return 10.0 * jnp.log10(jnp.asarray(surface_area) / (16.0 * math.pi))


_bx = BLUEROV2_BOX
TS_ROV_BLUEROV2 = float(10.0 * math.log10(2 * (_bx[0] * _bx[1] + _bx[0] * _bx[2] + _bx[1] * _bx[2]) / (16 * math.pi)))
TS_MARKER_BUOY = float(10.0 * math.log10(0.2 ** 2 / 4.0))   # 0.4 m diameter air-filled float (geometric sphere)


# ---- absorption: Francois & Garrison 1982 (JASA 72:1879, 1886) --------------------------------------------------
def alpha_fg(f_khz, T=REF_T, S=REF_S, D=REF_D, pH=REF_PH):
    """Seawater absorption (dB/m), Francois & Garrison 1982 Part II, f in kHz, T degC, S ppt, D m.
    Same equations as NPL's reference implementation (resource.npl.co.uk/acoustics/techguides/seaabsorption)."""
    f = jnp.asarray(f_khz, jnp.float32)
    T = jnp.asarray(T, jnp.float32)
    S = jnp.asarray(S, jnp.float32)
    D = jnp.asarray(D, jnp.float32)
    th = 273.0 + T
    c = 1412.0 + 3.21 * T + 1.19 * S + 0.0167 * D
    A1 = 8.86 / c * 10.0 ** (0.78 * pH - 5.0)
    f1 = 2.8 * jnp.sqrt(S / 35.0) * 10.0 ** (4.0 - 1245.0 / th)
    A2 = 21.44 * S / c * (1.0 + 0.025 * T)
    P2 = 1.0 - 1.37e-4 * D + 6.2e-9 * D * D
    f2 = 8.17 * 10.0 ** (8.0 - 1990.0 / th) / (1.0 + 0.0018 * (S - 35.0))
    A3 = jnp.where(T <= 20.0, 4.937e-4 - 2.59e-5 * T + 9.11e-7 * T ** 2 - 1.50e-8 * T ** 3,
                   3.964e-4 - 1.146e-5 * T + 1.45e-7 * T ** 2 - 6.5e-10 * T ** 3)
    P3 = 1.0 - 3.83e-5 * D + 4.9e-10 * D * D
    f2_ = f * f
    a = A1 * f1 * f2_ / (f1 * f1 + f2_) + A2 * P2 * f2 * f2_ / (f2 * f2 + f2_) + A3 * P3 * f2_
    return a * 1e-3


def transmission_loss(r, alpha_db_m):
    """One-way TL = 20 log10 r + alpha r (spherical spreading + absorption), dB."""
    r = jnp.maximum(jnp.asarray(r, jnp.float32), 1.0)
    return 20.0 * jnp.log10(r) + alpha_db_m * r


def wind_from_sea_state(ss):
    hs = jnp.interp(jnp.clip(ss, 0.0, 9.0), jnp.arange(10.0), jnp.asarray(SS_HS, jnp.float32))
    return jnp.sqrt(hs * G / PM_COEF)


def noise_spectral_density(f_khz, sea_state=0.0):
    """Ambient noise spectral density (dB re 1 uPa^2/Hz): Mellen thermal + Coates/Wenz wind term."""
    f = jnp.asarray(f_khz, jnp.float32)
    w = wind_from_sea_state(jnp.asarray(sea_state, jnp.float32))
    nth = -15.0 + 20.0 * jnp.log10(f)
    nw = 50.0 + 7.5 * jnp.sqrt(w) + 20.0 * jnp.log10(f) - 40.0 * jnp.log10(f + 0.4)
    return 10.0 * jnp.log10(10.0 ** (nth / 10.0) + 10.0 ** (nw / 10.0))


def directivity_index(theta_h, theta_v):
    return 10.0 * jnp.log10(4.0 * math.pi / (theta_h * theta_v))


def rayleigh_snr_for(p_d, p_fa):
    """Linear SNR giving p_d at p_fa for a Rayleigh target in Rayleigh background."""
    return math.log(p_fa) / math.log(p_d) - 1.0


# ---- spec ------------------------------------------------------------------------------------------------------
class SonarSpec(NamedTuple):
    f_khz: Array        # centre frequency
    hbw: Array          # receive beam horizontal width (one-way -3 dB, rad) = angular resolution
    vbw: Array          # vertical beam width (rad)
    hfov: Array         # horizontal field of view (rad); 2 pi for a mechanical scanner
    r_min: Array
    r_max: Array        # range setting (m)
    dr: Array           # physical range resolution (m)
    esl_db: Array       # source energy level SL + 10 log10(tau)
    frame_hz: Array     # imaging update rate (max)
    scan_kind: Array    # 0 imaging/beam, 1 mechanical scanning head
    scan_t1: Array      # s per 360 deg at 1 m range setting (scanning)
    scan_t50: Array     # s per 360 deg at 50 m
    p_fa: Array         # detector per-cell false-alarm probability (SWEPT)
    k_shape: Array      # K shape nu of the background texture; <= 0 Rayleigh
    power: Array        # W
    disc_q: Array       # per-cell P(discrete clutter return > DISC_X_REF_DB over the background mean); 0 = none
    disc_db_dec: Array  # discrete-clutter tail slope: dB of threshold per decade of P_fa
    xr_spread: Array    # echo cross-range width / spec beamwidth (sigma_xr and discrete cluster size)
    floor_rel_db: Array  # effective image background floor, energy dB re the spec's ESL
    sl_db: Array        # self-clutter (sidelobe / dynamic-range) background, dB re the target's own echo
    floor_w: Array      # 1 UATD floor ... 0 thermal noise + reverberation only (both terms -(1-w) 100 dB)


def _f(x):
    return jnp.asarray(x, jnp.float32)


def derive_esl(f_khz, hbw, vbw, r_max, ts_ref, T=REF_T, S=REF_S, D=REF_D, pH=REF_PH, sea_state=REF_SEA_STATE,
               p_fa=P_FA_REF, p_d=P_D_REF):
    """ESL (dB) such that a TS = ts_ref target at r_max gives P_d = p_d at p_fa (noise-limited)."""
    dt = 10.0 * math.log10(rayleigh_snr_for(p_d, p_fa))
    a = float(alpha_fg(f_khz, T, S, D, pH))
    tl = 20.0 * math.log10(r_max) + a * r_max
    nsd = float(noise_spectral_density(f_khz, sea_state))
    di = 10.0 * math.log10(4.0 * math.pi / (hbw * vbw))
    return dt + 2.0 * tl - ts_ref + nsd - di


def _ts_ref_from_gemini():
    esl = GEMINI_SL + 10.0 * math.log10(GEMINI_TAU)
    dt = 10.0 * math.log10(rayleigh_snr_for(P_D_REF, P_FA_REF))
    a = float(alpha_fg(720.0))
    tl = 20.0 * math.log10(120.0) + a * 120.0
    nsd = float(noise_spectral_density(720.0, REF_SEA_STATE))
    di = 10.0 * math.log10(4.0 * math.pi / (1.0 * D2R * 20.0 * D2R))
    return dt + 2.0 * tl + nsd - di - esl


TS_REF = _ts_ref_from_gemini()       # ~ -1.5 dB: the target a datasheet "max range" is taken to mean


def _spec(f_khz, hbw_deg, vbw_deg, hfov_deg, r_min, r_max, dr, esl, frame_hz, power, scan_kind=0, t1=0.0, t50=0.0,
          p_fa=1e-6, k_shape=K_SHAPE_DEFAULT, disc_scale=1.0, xr_spread=XR_SPREAD_DEFAULT, floor_w=FLOOR_W_DEFAULT):
    """disc_scale multiplies the band's UATD discrete-clutter level (SWEPT 0.3-3; 0 removes it)."""
    q, sl = (DISC_Q_1200, DISC_DB_DEC_1200) if f_khz >= 1000.0 else (DISC_Q_720, DISC_DB_DEC_720)
    fl, sc = (FLOOR_REL_1200, SL_DB_1200) if f_khz >= 1000.0 else (FLOOR_REL_720, SL_DB_720)
    return SonarSpec(_f(f_khz), _f(hbw_deg * D2R), _f(vbw_deg * D2R), _f(hfov_deg * D2R), _f(r_min), _f(r_max),
                     _f(dr), _f(esl), _f(frame_hz), _f(scan_kind), _f(t1), _f(t50), _f(p_fa), _f(k_shape), _f(power),
                     _f(q * disc_scale), _f(sl), _f(xr_spread), _f(fl), _f(sc), _f(floor_w))


# Blueprint Oculus M750d datasheet (Oculus M-Series, assets.ctfassets.net/.../Oculus_M-Series_Datasheet_EN.pdf):
# 750 kHz / 1.2 MHz, 120 / 40 m, 0.1 m min, range resolution 4 / 2.5 mm, 40 Hz max, 130x20 / 70x12 deg, angular
# resolution 1 / 0.6 deg, 10-35 W (20 W used). SL unpublished -> derive_esl at the datasheet max range.
def oculus_m750d(mode: str = "lf", range_m: float | None = None, p_fa: float = 1e-6, k_shape: float = K_SHAPE_DEFAULT,
                 disc_scale: float = 1.0, xr_spread: float = XR_SPREAD_DEFAULT,
                 floor_w: float = FLOOR_W_DEFAULT):
    if mode == "lf":
        f, hb, vb, fov, rmax, dr = 750.0, 1.0, 20.0, 130.0, 120.0, 0.004
    else:
        f, hb, vb, fov, rmax, dr = 1200.0, 0.6, 12.0, 70.0, 40.0, 0.0025
    esl = derive_esl(f, hb * D2R, vb * D2R, rmax, TS_REF)
    return _spec(f, hb, vb, fov, 0.1, rmax if range_m is None else min(range_m, rmax), dr, esl, 40.0, 20.0,
                 p_fa=p_fa, k_shape=k_shape, disc_scale=disc_scale, xr_spread=xr_spread, floor_w=floor_w)


# Tritech Gemini 720is (datasheet 0703-SOM-00006 / hardware manual 0703-SOM-00002): 720 kHz, 120 deg x 20 deg,
# 1.0 deg acoustic angular resolution, 8 mm range resolution (older; 4 mm newer), 0.2-120 m, 30 Hz, 16-27 W.
def gemini_720is(range_m: float | None = None, p_fa: float = 1e-6, k_shape: float = K_SHAPE_DEFAULT,
                 disc_scale: float = 1.0, xr_spread: float = XR_SPREAD_DEFAULT,
                 floor_w: float = FLOOR_W_DEFAULT):
    esl = GEMINI_SL + 10.0 * math.log10(GEMINI_TAU)
    return _spec(720.0, 1.0, 20.0, 120.0, 0.2, 120.0 if range_m is None else min(range_m, 120.0), 0.008, esl, 30.0,
                 21.5, p_fa=p_fa, k_shape=k_shape, disc_scale=disc_scale, xr_spread=xr_spread, floor_w=floor_w)


# Blue Robotics Ping360 (bluerobotics.com store page, Technical Details): 750 kHz, 2 x 25 deg beam, 0.75-50 m, range
# resolution 0.08 % of range, 0.9 deg mechanical step, 360 deg in 3.42 s at 1 m / 33 s at 50 m (Ethernet), 5 W max.
# Transmit duration per Blue Robotics ping-viewer (src/sensor/ping360.cpp): tau_us = 8000 R / c, >= 2.5 sample
# periods (1200 samples), clamped to [5, 500] us. SL unpublished: derived at the 50 m setting (lower bound).
PING360_SAMPLES = 1200


def ping360_tau(range_m):
    tau_us = 8000.0 * range_m / C_SOUND
    sp_us = 2.0 * range_m / (PING360_SAMPLES * C_SOUND) * 1e6
    return min(max(tau_us, 2.5 * sp_us, 5.0), 500.0) * 1e-6


PING360_SL = derive_esl(750.0, 2.0 * D2R, 25.0 * D2R, 50.0, TS_REF) - 10.0 * math.log10(ping360_tau(50.0))


def ping360(range_m: float = 50.0, p_fa: float = 1e-6, k_shape: float = K_SHAPE_DEFAULT, disc_scale: float = 1.0,
            xr_spread: float = XR_SPREAD_DEFAULT, floor_w: float = FLOOR_W_DEFAULT):
    range_m = min(max(range_m, 1.0), 50.0)
    tau = ping360_tau(range_m)
    dr = max(0.0008 * range_m, 0.5 * C_SOUND * tau)
    return _spec(750.0, 2.0, 25.0, 360.0, 0.75, range_m, dr, PING360_SL + 10.0 * math.log10(tau), 0.0, 5.0,
                 scan_kind=1, t1=3.42, t50=33.0, p_fa=p_fa, k_shape=k_shape, disc_scale=disc_scale,
                 xr_spread=xr_spread, floor_w=floor_w)


# Cerulean Omniscan 450 FS (bluerobotics.com / ceruleansonar.com): 450 kHz, 0.8 deg (2-way -3 dB) x 50 deg beam,
# 120 m, range resolution up to 1/1200 of range setting, 20 Hz to 30 m (10 Hz @ 50 m, 5 Hz @ 140 m), 10 W pinging.
# One-way horizontal width = 0.8 sqrt(2) = 1.13 deg (Gaussian beam); the 50 deg is taken as one-way (ASSUMED).
def omniscan_450fs(range_m: float = 120.0, p_fa: float = 1e-6, k_shape: float = K_SHAPE_DEFAULT,
                   disc_scale: float = 1.0, xr_spread: float = XR_SPREAD_DEFAULT,
                   floor_w: float = FLOOR_W_DEFAULT):
    hb = 0.8 * math.sqrt(2.0)
    esl = derive_esl(450.0, hb * D2R, 50.0 * D2R, 120.0, TS_REF)
    range_m = min(range_m, 120.0)
    hz = float(np.interp(range_m, [30.0, 50.0, 140.0], [20.0, 10.0, 5.0]))
    return _spec(450.0, hb, 50.0, hb, 0.3, range_m, range_m / 1200.0, esl, hz, 10.0, p_fa=p_fa, k_shape=k_shape,
                 disc_scale=disc_scale, xr_spread=xr_spread, floor_w=floor_w)


OCULUS_LF = oculus_m750d("lf")
OCULUS_HF = oculus_m750d("hf")
GEMINI = gemini_720is()
PING360 = ping360(50.0)
OMNISCAN_FS = omniscan_450fs()
DATASHEET_MAX_RANGE = {"oculus_lf": 120.0, "oculus_hf": 40.0, "gemini": 120.0, "ping360": 50.0, "omniscan_fs": 120.0}


# ---- API helpers -----------------------------------------------------------------------------------------------
def fov(spec: SonarSpec):
    return 0.5 * spec.hfov, 0.5 * spec.vbw, spec.r_min, spec.r_max


def revisit_s(spec: SonarSpec, range_setting=None):
    """Time between looks at the same bearing: scanning head -> datasheet 360 deg period, linear in the range setting
    between the 1 m and 50 m points; imaging -> max(1 / frame rate, two-way travel time)."""
    rs = spec.r_max if range_setting is None else jnp.asarray(range_setting, jnp.float32)
    scan = spec.scan_t1 + (spec.scan_t50 - spec.scan_t1) * (rs - 1.0) / 49.0
    img = jnp.maximum(1.0 / jnp.maximum(spec.frame_hz, 1e-3), 2.0 * rs / C_SOUND)
    return jnp.where(spec.scan_kind > 0.5, scan * spec.hfov / (2.0 * math.pi), img)


def power_w(spec: SonarSpec):
    return spec.power


def default_ctx(sea_state=0.0):
    z = jnp.zeros(())
    return ClutterCtx(sea_state=jnp.asarray(sea_state, jnp.float32), rain_mm_h=z, bottom_depth=jnp.asarray(jnp.inf),
                      bottom_sb_db=jnp.asarray(MACKENZIE_MU, jnp.float32), clutter_density=z)


# ---- detection -------------------------------------------------------------------------------------------------
def _p_d_rayleigh(snr, p_fa):
    return jnp.exp(jnp.log(p_fa) / (1.0 + snr))


def _gamma_nodes(nu):
    """Log-spaced quadrature nodes g and weights for the texture g ~ Gamma(nu, 1/nu) (mean 1)."""
    nu = jnp.maximum(jnp.asarray(nu, jnp.float32), 0.05)
    lg = jnp.linspace(math.log(1e-5), math.log(60.0), N_GAMMA)
    g = jnp.exp(lg)
    lw = nu * jnp.log(nu) + nu * lg - nu * g - jax.scipy.special.gammaln(nu)   # pdf(g) * g (d log g)
    w = jnp.exp(lw - jnp.max(lw))
    return g, w / jnp.sum(w)


def _p_body(x, nu):
    """P(I > x B) of the background body: K (nu > 0) or Rayleigh (nu <= 0)."""
    g, w = _gamma_nodes(nu)
    return jnp.where(nu > 0.0, jnp.sum(w * jnp.exp(-x / g)), jnp.exp(-x))


def _p_disc(x, disc_q, disc_db_dec):
    """Per-cell probability that a discrete-clutter return exceeds x B (power-law tail, capped at 1)."""
    lx = 10.0 * jnp.log10(jnp.maximum(x, 1e-12))
    return jnp.minimum(disc_q * 10.0 ** (-(lx - DISC_X_REF_DB) / jnp.maximum(disc_db_dec, 0.1)), 1.0)


def threshold_x(p_fa, nu, disc_q=0.0, disc_db_dec=DISC_DB_DEC_720):
    """Normalised CFAR threshold x_T = T / B with P_body(x_T) + P_disc(x_T) = p_fa (40-step bisection in log x)."""
    lpf = jnp.log(jnp.asarray(p_fa, jnp.float32))

    def body(_, b):
        lo, hi = b
        mid = 0.5 * (lo + hi)
        x = jnp.exp(mid)
        big = jnp.log(_p_body(x, nu) + _p_disc(x, disc_q, disc_db_dec) + 1e-30) > lpf
        return jnp.where(big, mid, lo), jnp.where(big, hi, mid)

    lo, hi = jax.lax.fori_loop(0, 40, body, (jnp.asarray(-7.0), jnp.asarray(16.0)))
    return jnp.exp(0.5 * (lo + hi))


def _p_d_x(snr, x_t, nu):
    """P_d of a Rayleigh target (mean SNR re background mean) on the textured background at normalised threshold."""
    g, w = _gamma_nodes(nu)
    pk = jnp.sum(w * jnp.exp(-x_t / (g + snr)))
    return jnp.where(nu > 0.0, pk, jnp.exp(-x_t / (1.0 + snr)))


def _p_d_k(e_s, n, e_r, p_fa, nu, disc_q=0.0, disc_db_dec=DISC_DB_DEC_720):
    """Rayleigh target (mean energy e_s) on a K-distributed background of mean n + e_r, shape nu (texture on the
    whole background, as measured on UATD), threshold from P_fa including the optional discrete-clutter tail."""
    x_t = threshold_x(p_fa, nu, disc_q, disc_db_dec)
    return _p_d_x(e_s / (n + e_r), x_t, nu)


def spec_threshold(spec):
    return threshold_x(spec.p_fa, spec.k_shape, spec.disc_q, spec.disc_db_dec)


def _levels(spec, r, ts, alpha, ctx, el_lo_world):
    """(E_s, N, E_r) linear (re 1 uPa^2 s) at slant range r for a target of strength ts."""
    tl = transmission_loss(r, alpha)
    nsd = noise_spectral_density(spec.f_khz, ctx.sea_state)
    n = 10.0 ** ((nsd - directivity_index(spec.hbw, spec.vbw)) / 10.0)
    base = spec.esl_db - 2.0 * tl
    e_s = 10.0 ** ((base + ts) / 10.0)
    depth = jnp.maximum(ctx.bottom_depth, 1e-3)
    r_b = jnp.where(el_lo_world < 0.0, depth / jnp.maximum(jnp.sin(-el_lo_world), 1e-6), jnp.inf)
    sin_g = jnp.clip(depth / jnp.maximum(r, 1e-3), 0.0, 1.0)
    cos_g = jnp.sqrt(jnp.maximum(1.0 - sin_g ** 2, 1e-4))
    sb = ctx.bottom_sb_db + 10.0 * jnp.log10(jnp.maximum(sin_g ** 2, 1e-12))
    area = spec.dr * r * spec.hbw / cos_g
    on = (r >= r_b) & jnp.isfinite(ctx.bottom_depth)
    e_r = jnp.where(on, 10.0 ** ((base + sb + 10.0 * jnp.log10(area)) / 10.0), 0.0)
    return e_s, n, e_r


def floor_energy(spec, e_s):
    """Extra background (re 1 uPa^2 s) from the effective image floor and self-clutter at weight floor_w."""
    shift = (1.0 - jnp.clip(spec.floor_w, 0.0, 1.0)) * FLOOR_SPAN_DB
    on = (spec.floor_w > 0.0).astype(jnp.float32)
    fl = 10.0 ** ((spec.esl_db + spec.floor_rel_db - shift) / 10.0)
    return on * (fl + 10.0 ** ((spec.sl_db - shift) / 10.0) * e_s)


def _p_d(spec, e_s, n, e_r, x_t=None):
    snr = e_s / (n + e_r + floor_energy(spec, e_s))
    x_t = spec_threshold(spec) if x_t is None else x_t
    return _p_d_x(snr, x_t, spec.k_shape), snr


def _beam_lower_edge(spec, R, az):
    u = jnp.array([jnp.cos(az), jnp.sin(az), 0.0])
    w = R @ u
    return jnp.arcsin(jnp.clip(w[2], -1.0, 1.0)) - 0.5 * spec.vbw


def capability(spec: SonarSpec, pose: SensorPose, lights: Lights, light_vis, tgt_pos, tgt: TargetPhys,
               medium: Medium, ctx: ClutterCtx | None = None) -> Capability:
    ctx = default_ctx() if ctx is None else ctx
    p_ac = jnp.array([tgt_pos[0], tgt_pos[1], jnp.minimum(tgt_pos[2], 0.0)])
    d = pose.R.T @ (p_ac - pose.pos)
    r = jnp.maximum(jnp.linalg.norm(d), 1e-3)
    az = jnp.arctan2(d[1], d[0])
    el = jnp.arctan2(d[2], jnp.hypot(d[0], d[1]))
    in_fov = ((jnp.abs(az) <= 0.5 * spec.hfov) & (jnp.abs(el) <= 0.5 * spec.vbw) & (r >= spec.r_min)
              & (r <= spec.r_max) & (pose.pos[2] <= 0.0)).astype(jnp.float32) * medium.is_water
    e_s, n, e_r = _levels(spec, r, tgt.ts_db, medium.alpha_ac, ctx, _beam_lower_edge(spec, pose.R, az))
    p, snr = _p_d(spec, e_s, n, e_r)
    s12 = 1.0 / math.sqrt(12.0)
    return Capability(p_det=p * in_fov, p_attr=jnp.zeros(N_ATTR), sigma_r=spec.dr * s12 + 0.0 * r,
                      sigma_xr=spec.xr_spread * r * spec.hbw * s12, sigma_z=r * spec.vbw * s12, in_fov=in_fov, snr=snr,
                      n_px=jnp.maximum(tgt.width / (r * spec.hbw), 1.0))


def clutter_density(spec: SonarSpec, pose: SensorPose, medium: Medium, ctx: ClutterCtx, r):
    """False-alarm clusters per m^2 per look at ranges r [NR] along the boresight. Background: per-cell exceedances
    at the CFAR threshold over the resolution cell area (dr x r theta_h); speckle (K body) exceedances count one
    cluster per cell, discrete-clutter exceedances one per xr_spread cells (their echo width). Plus explicit
    target-like seabed objects (ctx.clutter_density per m^2) detected through the same sonar equation with
    TS ~ N(CLUTTER_TS_MEAN, CLUTTER_TS_SD) (Gauss-Hermite)."""
    r = jnp.maximum(jnp.asarray(r, jnp.float32), 1e-2)
    win = ((r >= spec.r_min) & (r <= spec.r_max)).astype(jnp.float32) * medium.is_water
    x_t = spec_threshold(spec)
    per_cell = _p_body(x_t, spec.k_shape) + _p_disc(x_t, spec.disc_q, spec.disc_db_dec) / jnp.maximum(spec.xr_spread,
                                                                                                        1.0)
    cell = per_cell / (spec.dr * r * spec.hbw)
    x, wgh = np.polynomial.hermite_e.hermegauss(9)
    wgh = jnp.asarray(wgh / wgh.sum(), jnp.float32)
    ts = CLUTTER_TS_MEAN + CLUTTER_TS_SD * jnp.asarray(x, jnp.float32)
    el_lo = _beam_lower_edge(spec, pose.R, 0.0)

    def pd_at(ri):
        def one(t):
            e_s, n, e_r = _levels(spec, ri, t, medium.alpha_ac, ctx, el_lo)
            return _p_d(spec, e_s, n, e_r, x_t)[0]
        depth = ctx.bottom_depth
        r_b = jnp.where(el_lo < 0.0, depth / jnp.maximum(jnp.sin(-el_lo), 1e-6), jnp.inf)
        return jnp.sum(wgh * jax.vmap(one)(ts)) * (ri >= r_b)

    disc = ctx.clutter_density * jax.vmap(pd_at)(r)
    return (cell + disc) * win


def max_map_range(spec: SonarSpec, pose: SensorPose, medium: Medium, surface: SurfacePhys):
    """Range at which a wall of backscatter strength ts_db_m2 (normal incidence, beam footprint r^2 theta_h theta_v)
    is detected with P_d = 0.5 (noise-limited, the spec's detector), capped at the range setting; 0 out of water.
    The UATD image floor (floor_w) is NOT applied here: it is calibrated on point-target contrast only, and with this
    whole-beam wall model it would hide a -30 dB wall at every range, whereas UATD frames show the seabed at 5-25 m
    range settings. Extended-surface visibility under the floor is unchecked (model gap)."""
    ctx = default_ctx()
    x_t = spec_threshold(spec)

    def pd(r):
        ts = surface.ts_db_m2 + 10.0 * jnp.log10(r * r * spec.hbw * spec.vbw)
        e_s, n, _ = _levels(spec, r, ts, medium.alpha_ac, ctx, jnp.asarray(1.0))
        return _p_d_x(e_s / n, x_t, spec.k_shape)       # no image floor: see docstring

    lo0, hi0 = jnp.maximum(spec.r_min, 0.1), spec.r_max

    def body(_, b):
        lo, hi = b
        mid = jnp.sqrt(lo * hi)
        good = pd(mid) >= 0.5
        return jnp.where(good, mid, lo), jnp.where(good, hi, mid)

    lo, _ = jax.lax.fori_loop(0, 40, body, (lo0, hi0))
    out = jnp.where(pd(hi0) >= 0.5, hi0, jnp.where(pd(lo0) >= 0.5, lo, 0.0))
    return out * medium.is_water
