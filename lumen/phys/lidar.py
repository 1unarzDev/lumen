"""Lidar capability model (SYSTEM.md D1, D4 "Lidar"; REALITY.md §1 "ASV specifics").

One sensor x one target per call, pure jax.numpy, vmapped by callers. Units SI, angles rad, world ENU (z up, water
surface z = 0). Sensor frame: x boresight, y left, z up; a spinning lidar spins about its sensor z axis, so platform
roll/pitch and mount tilt enter through SensorPose.R.

Target convention (matches lumen/sense/measure.py `target_point`): `tgt_pos` is the centre of the target's vertical
extent; the target is an upright cylinder of diameter `tgt.width` spanning z in [z_c - h/2, z_c + h/2]. Only the part
above the water (z >= 0) is visible to an in-air lidar.

Physics (ported from the numba oracle lumen/photometry/lidar.py, kernel_version "v2"; the oracle's full overlap
O(r) = 1 is replaced by a biaxial overlap O(r) = min(1, r / r_full_ovl)^2, default 10 m, see `_spec`):
  * target return  S = rho cos(theta) / (pi r^2) exp(-2 a r) O(r) f_fill          (relative units, E_p eta A_r = 1)
  * co-gated medium M_co(r) = beta_pi int_{max(r - c tau/2, 0.05)}^{r} exp(-2 a r') O(r') / r'^2 dr'
  * a = eta_ext c_nir: effective fog/haze extinction (two-way c -> eta c; backscatter beta_pi unchanged). eta_ext
    nominal 1.0, SWEPT 0.75-1.0. W7's fitted 0.75 was the visibility-definition factor 3.0 / 3.912: once the chamber
    MOR visibility is converted to lumen's Koschmieder convention (medium.vis_koschmieder_from_mor) the same CEREMA
    data (Jokela 2019 VLP-16 plates, Bijelic 2018 Fig 7) want eta 0.9-1.0 (CHECK_lidar_fog_stf.md §6).
    The low-level functions (ln_margin, r50, ...) take the effective a; capability / point_clutter / max_map_range
    apply eta_ext to Medium.c_nir (eff_ext).
  * r_full_ovl 10 m: fitted to where the CEREMA HDL64-S3D fog returns sit vs visibility and how often a shot returns
    fog (PAB chamber, CHECK_lidar_fog_stf.md §1: halo r50 / r90 error 0.31 / 0.68 m at 10 m vs 0.77 / 2.57 m at 3 m;
    field STF scans show no halo at labelled light / dense fog, where 3 m predicts 10^3-10^4 points per scan).
  * fog survival s(c_nir) = exp(-(c_nir / FOG_SURV_C0)^FOG_SURV_N): a range-independent per-point loss of target
    returns in fog, EMPIRICAL (fitted to the PAB chamber survival, flat over 6-28 m; CHECK_lidar_fog_stf.md §2).
    Candidate mechanisms (a fog echo pre-empting the target under single-return selection, per-laser auto power /
    gain, a wetted window) cannot be told apart; the chamber's 1 - s tracks the medium-return probability of the
    model within 0.15, the field shows the loss without a visible halo. Applied as a thinning of target (and sea
    surface) points; it does not change the margin, so max_map_range / r50 are unaffected.
  * silhouette fill f_sil per target shape (SILHOUETTE_FILL): fraction of the bounding cylinder's shots that return
    (gaps, glass, grazing panels). Thinning like s. 0.35 for people (STF pedestrians vs a solid cylinder), 1 for the
    compact rigid floats / boards of lumen's catalog (SeePerSea buoys, LIBRE boards matched without it).
  * distinct-return margin m = min(ln S/N_th, ln S/M_co); Strongest mode also needs S + M_co >= M_pk (the medium
    waveform's near-range peak, when it exceeds N_th and lies beyond the blanking range: a peak inside the blanking
    window is never reported, so it cannot win the shot); returns closer than the blanking range are dropped.
  * N_th from the datasheet range: P_point(R_cal, rho_cal, extended, clear air) = p_cal.
  * per-point return probability P = Phi(m / sigma_ln): log-normal fluctuation of the return around the threshold.
    sigma_ln = 0.30 from Ouster OS1 rev6 (10 % target: 45 m @ >90 %, 55 m @ >50 %; 80 %: 100 m / 120 m).
Ring geometry (the reason this module exists): each ring k is a cone at elevation eps_k in the sensor frame; at the
target azimuth its world direction w_k gives the height z_k at which it crosses the target's front face. The ring's
vertical footprint [z_k -+ d_v/2] overlapping the target's visible extent gives a vertical fill v_k in [0, 1]; a small
target at range falls between rings (v_k = 0 for all k). Azimuth samples across the target = angular width / az step.
Point count over one frame (= one look) ~ Poisson-binomial over rings, approximated by the binomial with the same
mean and variance (exact when all hit rings have equal P); azimuth-phase mixture over floor/ceil sample counts.
Non-repetitive scanners (Livox) use a Poisson point count with the datasheet point rate spread over the FOV.
p_det = P(points >= k_min), k_min = the clustering detector's minimum cluster size (Autoware default 10; SWEPT).

Clutter (false clusters per m^2 per look) from spurious points: fog/haze/rain volume backscatter (same gate physics;
one medium-only return per sky shot, at the maximum of the noisy waveform, see point_clutter), sea-surface returns
(Cox-Munk quasi-specular facets + Monahan whitecaps with Lambertian foam), boat-generated hull wash (speed-dependent
foam coverage near the hull, ClutterCtx.speed_mps; Pohang Canal side lidars), sea spray (SWEPT), and the sensor's
intrinsic false-point rate (Ouster/Livox datasheets). Clusters are the connected components of the spurious points
under 2-D Euclidean linking at the cluster tolerance (Autoware euclidean_cluster, use_height false), counted when they
hold >= k_min points: for a locally Poisson point density lam the number of finite clusters per pi tol^2 is a function
of the mean neighbour count x = lam pi tol^2 alone (PERC_LOG10_G, Monte Carlo); above the 2-D continuum percolation
threshold x_c = 4.51 the points fuse into ONE giant cluster (the dense fog halo is one blob around the sensor, as in
the CEREMA chamber scans, CHECK_lidar_fog_stf.md §10), not ~1 / (pi tol^2) clusters per m^2. Optional water-plane
height filter (z_filt > 0): points within
+-z_filt of the water plane are discarded before clustering, as field point-cloud stacks do; it removes sea and wash
returns except on wave crests higher than z_filt, and also the bottom z_filt of every floating target.
Snow is not modelled (no lumen world has snow): STF heavy snow adds +2.7 (VLP-32C) / +4.0 (HDL64) clusters per scan
at k >= 3 in 3-6 m over clear air, +0.8 / +1.3 at k >= 10 (CHECK_lidar_fog_stf.md §4); add a term before snow worlds.
Every constant is listed in .tmp/W3_sources.md (proposed docs/SOURCES.md rows).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import betainc, gammainc, ndtr, ndtri

from ..core.types import N_ATTR, Capability, ClutterCtx, Lights, Medium, SensorPose, SurfacePhys, TargetPhys

Array = jnp.ndarray

NR_MAX = 128                 # ring slots (padded); covers OS1-128
C_LIGHT = 2.998e8
R_NEAR_CLIP = 0.05           # oracle lower clip of backscatter integrals (photometry/lidar.py R_NEAR_CLIP)
N_SIMPSON = 33               # Simpson nodes for the gate integral (odd)
N_PEAK = 96                  # log grid for the medium-waveform peak
N_GRID_R50 = 256             # r50 grid scan (oracle: 400) before bisection
N_FOG_CELL = 32              # gate-length range cells for the medium-only return (covers r_blank + 32 c tau / 2)
G = 9.81

# ---- sea surface at 905 nm ----------------------------------------------------------------------------------
N_WATER_NIR = 1.328                                          # Hale & Querry 1973 at 0.9 um (oracle WATER_M_0900)
RHO_FRESNEL = ((N_WATER_NIR - 1.0) / (N_WATER_NIR + 1.0)) ** 2   # 0.0199 normal-incidence Fresnel reflectance
COX_MUNK_S2 = (0.003, 5.12e-3)                               # Cox & Munk 1954 JOSA 44:838 clean surface s^2 = a + b U
MONAHAN = (2.95e-6, 3.52)                                    # whitecaps W = a U^b (Monahan & O'Muircheartaigh 1980)
RHO_FOAM_NIR = 0.13                                          # foam effective reflectance at NIR (SWEPT 0.05-0.3)
# Douglas sea state (WMO code 3700) -> mid significant wave height (m)
SS_HS = np.array([0.0, 0.05, 0.3, 0.875, 1.875, 3.25, 5.0, 7.5, 11.5, 14.0])
PM_COEF = 0.21                                               # Pierson-Moskowitz 1964: H_s = 0.21 U^2 / g
# ---- rain volume backscatter ----------------------------------------------------------------------------------
# STRUCTURALLY UNVALIDATED (CHECK_lidar_fog_stf.md §3): CEREMA sprinkler rain (15 / 55 mm/h, PAB) gives 0.34-0.47
# returns per shot at 5-8 m and loses 67-79 % of scene points; this volume term (fog gate physics) gives 0.24-0.73
# at 2.7 m with a 3 m overlap and ~0 with the 10 m overlap, and no target loss (fog_survival takes the medium's
# extinction only, not rain). STF field rain (rate unknown): <= +0.6 clusters per scan, target loss 0-28 %. Kept.
RAIN_ALPHA = (3.65e-4, 0.63)       # alpha_rain = a R^b (1/m): Marshall-Palmer 1948 DSD, geometric optics Q_ext = 2
RAIN_LIDAR_RATIO = 20.0            # sr, extinction/backscatter of water drops (SWEPT 10-40)
# ---- range-independent fog survival of target points (EMPIRICAL; CHECK_lidar_fog_stf.md §2, §10)
# s = exp(-(c_nir / C0)^N), least squares on the PAB chamber scene-point survival vs clear (HDL64-S3D, 4 scenes,
# day + night, V_MOR 20-100 m in 5 m steps, c_nir = 1.024 x 3.0 / V_MOR): rms 0.013, max |err| 0.027. In lumen's
# Koschmieder visibility (fog kind): s = exp(-(56.3 m / V_K)^1.70): 0.05 / 0.22 / 0.69 / 0.89 at V_K 30 / 44 / 100 /
# 200 m. Fitted on fog only; applied to any aerosol through its 905 nm extinction (ASSUMED). SWEPT: C0 x [0.7, 1.4].
FOG_SURV_C0 = 0.0712               # 1/m
FOG_SURV_N = 1.70
# ---- silhouette fill per target shape (fraction of the bounding cylinder's shots that return), catalog order
# (lumen/world/catalog.py SHAPES): ball, tall_marker, can, person, debris, panel, vehicle. People: STF unoccluded
# pedestrians in clear air vs a solid cylinder of their box width/height (CHECK_lidar_fog_stf.md §5): VLP-32C 0.40 /
# 0.28 at 10-20 / 20-30 m, HDL64-S3D 0.21 -> 0.35 nominal, SWEPT [0.2, 1]. An ASV "person" is head + shoulders above
# the water (catalog 0.45 x 0.30 m), not measured; the pedestrian value is used (same mechanisms: non-rectangular
# silhouette, hair / clothing dropouts). Compact rigid floats, markers and boards: 1 (SeePerSea 0.2-0.4 m buoys match
# the solid model to ~20 m, LIBRE A0 boards within 25 %, CHECK_lidar_maritime.md §1, §3). Debris and the small
# swimming vehicle: 1, unmeasured (SWEPT [0.35, 1]). STF cars (0.31 HDL64, 0.83 VLP-32C) have no catalog shape.
SILHOUETTE_FILL = (1.0, 1.0, 1.0, 0.35, 1.0, 1.0, 1.0)
# ---- false-cluster formation: 2-D continuum percolation of the spurious points ---------------------------------
# log10 g_k(x): finite connected components (largest component excluded) with >= k points per pi tol^2, for a 2-D
# Poisson process of mean neighbour count x = lam pi tol^2, linked at distance tol. Monte Carlo, periodic 400 tol box,
# 8 seeds per x (lumen/checks/lidar_fog_stf.py stage `perc` regenerates it). Entries with < 30 counted clusters are
# extrapolated: below in x with the exact low-density slope g_k ~ x^k, above x_c log-linearly in x (floor 1e-12).
# Critical point x_c = 4 eta_c = 4.512 (disc filling fraction eta_c = 1.12809, Mertens & Moore 2012 PRE 86:061109).
X_PERC = 4.512
PERC_K = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0)
PERC_LOG10_X0, PERC_LOG10_X1, PERC_NX = math.log10(0.03), math.log10(16.0), 30
PERC_LOG10_G = np.array([
    (-1.527, -3.390, -5.233, -6.956, -8.744, -10.529, -14.212, -18.072, -27.630, -37.345, -57.214, -97.640),
    (-1.445, -3.205, -4.951, -6.580, -8.273, -9.965, -13.460, -17.131, -26.219, -35.464, -54.393, -92.938),
    (-1.341, -2.986, -4.669, -6.204, -7.803, -9.401, -12.708, -16.191, -24.809, -33.584, -51.572, -88.237),
    (-1.255, -2.863, -4.387, -5.828, -7.333, -8.837, -11.956, -15.251, -23.398, -31.703, -48.751, -83.535),
    (-1.163, -2.640, -4.105, -5.452, -6.863, -8.272, -11.203, -14.310, -21.988, -29.822, -45.930, -78.833),
    (-1.074, -2.451, -3.729, -5.076, -6.393, -7.708, -10.451, -13.370, -20.577, -27.942, -43.109, -74.132),
    (-0.981, -2.251, -3.423, -4.700, -5.923, -7.144, -9.699, -12.430, -19.167, -26.061, -40.288, -69.430),
    (-0.895, -2.085, -3.161, -4.323, -5.452, -6.580, -8.947, -11.489, -17.756, -24.180, -37.467, -64.728),
    (-0.807, -1.904, -2.944, -3.947, -4.982, -6.016, -8.194, -10.549, -16.346, -22.300, -34.646, -60.026),
    (-0.722, -1.720, -2.671, -3.542, -4.512, -5.451, -7.442, -9.609, -14.935, -20.419, -31.825, -55.325),
    (-0.640, -1.555, -2.382, -3.172, -4.042, -4.887, -6.690, -8.668, -13.525, -18.538, -29.004, -50.623),
    (-0.559, -1.389, -2.152, -2.863, -3.553, -4.323, -5.937, -7.728, -12.114, -16.658, -26.183, -45.921),
    (-0.484, -1.230, -1.896, -2.516, -3.163, -3.759, -5.185, -6.788, -10.704, -14.777, -23.362, -41.220),
    (-0.414, -1.079, -1.668, -2.226, -2.747, -3.296, -4.433, -5.847, -9.293, -12.896, -20.541, -36.518),
    (-0.347, -0.936, -1.447, -1.926, -2.368, -2.804, -3.681, -4.907, -7.883, -11.016, -17.720, -31.816),
    (-0.288, -0.800, -1.240, -1.642, -2.017, -2.393, -3.124, -3.967, -6.472, -9.135, -14.899, -27.114),
    (-0.238, -0.680, -1.050, -1.384, -1.701, -2.003, -2.559, -3.117, -5.062, -7.254, -12.078, -22.413),
    (-0.203, -0.577, -0.880, -1.152, -1.406, -1.650, -2.105, -2.523, -3.651, -5.373, -9.256, -17.711),
    (-0.183, -0.497, -0.744, -0.963, -1.156, -1.341, -1.692, -2.008, -2.750, -3.493, -6.435, -13.009),
    (-0.187, -0.447, -0.645, -0.814, -0.965, -1.101, -1.350, -1.582, -2.116, -2.586, -3.614, -8.307),
    (-0.224, -0.440, -0.597, -0.726, -0.838, -0.938, -1.116, -1.275, -1.624, -1.928, -2.503, -3.606),
    (-0.314, -0.497, -0.621, -0.721, -0.804, -0.877, -1.001, -1.110, -1.330, -1.512, -1.826, -2.364),
    (-0.490, -0.660, -0.771, -0.853, -0.919, -0.975, -1.067, -1.142, -1.286, -1.396, -1.571, -1.813),
    (-0.824, -1.025, -1.156, -1.253, -1.332, -1.396, -1.499, -1.583, -1.733, -1.840, -1.994, -2.178),
    (-1.295, -1.575, -1.767, -1.915, -2.041, -2.150, -2.333, -2.485, -2.753, -2.977, -3.320, -3.811),
    (-1.846, -2.215, -2.478, -2.688, -2.867, -3.050, -3.313, -3.565, -3.967, -4.388, -4.967, -5.839),
    (-2.525, -3.004, -3.336, -3.589, -3.862, -4.042, -4.531, -4.905, -5.473, -6.140, -7.012, -8.357),
    (-3.360, -4.092, -4.401, -4.708, -5.098, -5.273, -6.043, -6.570, -7.344, -8.316, -9.551, -11.484),
    (-4.396, -5.442, -5.723, -6.097, -6.633, -6.802, -7.921, -8.637, -9.667, -11.018, -12.000, -12.000),
    (-5.684, -7.120, -7.365, -7.822, -8.538, -8.701, -10.253, -11.203, -12.000, -12.000, -12.000, -12.000),
], dtype=np.float32)
N_GIANT_GRID = 96                  # log range grid on which clutter_density locates the supercritical (giant) area
# ---- sea spray (no published point rate found: SWEPT) ----------------------------------------------------------
SPRAY_PTS_M2_PER_SS = 0.05         # spurious points per m^2 per look per sea-state step above SPRAY_SS0 (SWEPT 0-0.5)
SPRAY_SS0 = 3.0
SPRAY_R_M = 10.0                   # spray confined near the hull (SWEPT 5-20 m)
# ---- hull wash (boat-generated foam beside / behind a moving hull) ---------------------------------------------
# Pohang Canal pohang00 port/starboard OS1-32 (7.9 m boat, ~10 kn, W7 [M]): 0.02-0.085 of beams reaching the water
# return a point within 2-14 m of the sensor, all within +-0.35 m of the water plane; the bow sector (front lidar,
# undisturbed water) shows only natural-sea levels. Modelled as wash-foam coverage W_wash = wash_p0 (v / WASH_V0)^wash_k
# (LidarSpec fields, SWEPT) seen through the same foam return physics as whitecaps.
WASH_V0 = 5.144                    # m/s (10 kn), speed of the Pohang measurement
WASH_R = (2.0, 14.0)               # m, horizontal range window of wash returns (Pohang d50 4.8-6.8 m, d90 11-12 m)
WASH_AZ_FRAC = 0.5                 # fraction of azimuths over wash (sides + stern, not the bow); ASSUMED, SWEPT 0.25-1


class LidarSpec(NamedTuple):
    ring_elev: Array      # [NR_MAX] ring elevations in the sensor frame (rad), padded
    ring_mask: Array      # [NR_MAX] 1 for real rings
    az_step: Array        # azimuth sample spacing (rad) at the configured spin rate / column count
    frame_hz: Array       # frames (looks) per second
    scan_kind: Array      # 0 spinning rings, 1 non-repetitive (Poisson point density over the FOV)
    pts_per_frame: Array  # points per frame (non-repetitive model; rings: n_rings * 2 pi / az_step)
    fov_lo: Array         # vertical FOV lower edge (rad, sensor frame)
    fov_hi: Array         # vertical FOV upper edge
    div_h: Array          # full beam divergence, horizontal / scan direction (rad)
    div_v: Array          # full beam divergence, vertical (rad)
    d0_h: Array           # beam width at the exit (m), d(r) = d0 + div * r
    d0_v: Array
    pulse_ns: Array       # pulse length -> gate c tau / 2
    r_blank: Array        # minimum reported range (m)
    r_max: Array          # maximum reported range (m)
    range_cal: Array      # datasheet range ...
    rho_cal: Array        # ... at this Lambertian reflectivity ...
    p_cal: Array          # ... at this per-point detection probability
    sigma_ln: Array       # log-normal spread of the return around threshold
    return_mode: Array    # 0 strongest, 1 last
    range_acc: Array      # systematic range error (m, 1 sigma)
    range_prec: Array     # random per-point range error (m, 1 sigma)
    ang_sigma: Array      # random per-point angular error (rad, 1 sigma)
    k_min: Array          # min points per cluster (detector parameter)
    clus_tol: Array       # cluster tolerance (m) for false-cluster formation
    fp_rate: Array        # intrinsic false points per emitted shot
    power: Array          # electrical power (W)
    r_full_ovl: Array     # biaxial overlap O(r) = min(1, r/r_full)^2 (0 = full overlap, the oracle default); 10 m,
                          #   SWEPT {3, 8, 10, 12}
    eta_ext: Array        # effective fog/haze extinction factor (two-way c -> eta c); 1.0, SWEPT [0.75, 1.0]
    z_filt: Array         # water-plane height filter half-width (m); 0 = off (field stacks: 0.35)
    wash_p0: Array        # hull-wash foam coverage at WASH_V0 (per beam reaching water in WASH_R; SWEPT 0.02-0.085)
    wash_k: Array         # speed exponent of the wash coverage (SWEPT 1-2)


def _spec(rings, az_step, frame_hz, div_h, div_v, d0_h, d0_v, range_cal, rho_cal, p_cal, range_acc, range_prec,
          ang_sigma, power, r_blank, r_max, fp_rate, scan_kind=0, pts_per_frame=None, fov=None, pulse_ns=6.0,
          sigma_ln=0.30, return_mode=0, k_min=10, clus_tol=0.7, r_full_ovl=10.0, eta_ext=1.0, z_filt=0.0,
          wash_p0=0.05, wash_k=1.5):
    rings = np.asarray(rings, np.float64)
    pad = np.zeros(NR_MAX)
    pad[: rings.size] = rings
    mask = np.zeros(NR_MAX)
    mask[: rings.size] = 1.0
    if pts_per_frame is None:
        pts_per_frame = rings.size * 2.0 * math.pi / az_step
    lo, hi = (rings.min(), rings.max()) if fov is None else fov
    f = lambda x: jnp.asarray(x, jnp.float32)
    return LidarSpec(f(pad), f(mask), f(az_step), f(frame_hz), f(scan_kind), f(pts_per_frame), f(lo), f(hi),
                     f(div_h), f(div_v), f(d0_h), f(d0_v), f(pulse_ns), f(r_blank), f(r_max), f(range_cal),
                     f(rho_cal), f(p_cal), f(sigma_ln), f(return_mode), f(range_acc), f(range_prec), f(ang_sigma),
                     f(k_min), f(clus_tol), f(fp_rate), f(power), f(r_full_ovl), f(eta_ext), f(z_filt), f(wash_p0),
                     f(wash_k))


D2R = math.pi / 180.0
# Velodyne VLP-16, manual 63-9243 Rev F: Table 9-1 p. 58 (laser ID order), Table 8-1 p. 55 (0.2 deg at 600 RPM),
# Table F-1/F-2 p. 131-132 (3.0 x 1.5 mrad, 15.4 x 11.0 mm at 1 m), p. 24 (~8 W). Datasheet 63-9229: up to 100 m,
# +-3 cm typical, 903 nm. 100 m reflectivity unstated: rho_cal SWEPT {0.1, 0.8} (nominal 0.8), p_cal 0.5 (oracle).
# Return mode: the factory default is Strongest (manual Table 10-1); the builders default to Last (dual-return mode
# reports the last return too); Strongest is a sweep axis (see CHECK_lidar_maritime.md and .tmp/W9_sources.md for its
# fog behaviour). Defaults shared by all builders (W7/W9 + STF real-data checks): r_full_ovl 10 m (SWEPT {3, 8, 10,
# 12}; fitted on the CEREMA HDL64-S3D fog halo, VLP-class overlap unmeasured; real clear-air frames have no near haze
# points: Pohang ~89 %, SeePerSea 97.5 % of shots return nothing), eta_ext 1.0 with chamber visibilities converted
# from MOR (SWEPT 0.75-1.0), z_filt off. k_min 3 on the ASV lidars (SeePerSea: 0.2-0.4 m buoys give >= 10 points
# only within 6-11 m, >= 3 points to 25-28 m; SWEPT {1, 3, 10, 30}, 10 = Autoware default as a sensitivity).
VLP16_ELEV_DEG = (-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15)


def vlp16(rpm: float = 600.0, rho_cal: float = 0.8, k_min: float = 3, return_mode: int = 1, **kw) -> LidarSpec:
    az = 360.0 * (rpm / 60.0) * 55.296e-6 * D2R            # 55.296 us firing cycle (manual §8.3.1)
    div_h, div_v = 3.0e-3, 1.5e-3
    return _spec(np.sort(np.array(VLP16_ELEV_DEG, float)) * D2R, az, rpm / 60.0, div_h, div_v,
                 15.4e-3 - div_h, 11.0e-3 - div_v, 100.0, rho_cal, 0.5, 0.03, 0.03, 0.0, 8.0, 1.0, 131.0, 1e-4,
                 k_min=k_min, return_mode=return_mode, **kw)


# Ouster OS1 rev7, datasheet FW 3.1 (data.ouster.io/downloads/datasheets/datasheet-rev7-v3p1-os1.pdf): vertical FOV
# 42.4 deg (+21.2 to -21.2), uniform beam spacing assumed (actual per-unit beam_altitude_angles come from the sensor's
# intrinsics), 512/1024/2048 columns at 10/20 Hz, 90 m @ >90 % on 10 % Lambertian (1024 @ 10 Hz, 100 klx), 865 nm,
# 9.5 mm exit beam, 0.18 deg FWHM divergence, accuracy +-2.5 cm, precision 0.5-3 cm, false positive rate 1/10,000,
# min range 0.5 m default, 14-20 W (16 W nominal).
def os1(channels: int = 64, columns: int = 1024, hz: float = 10.0, k_min: float = 3, return_mode: int = 1,
        **kw) -> LidarSpec:
    rings = np.linspace(-21.2, 21.2, channels) * D2R
    div = 0.18 * D2R
    return _spec(rings, 2 * math.pi / columns, hz, div, div, 9.5e-3, 9.5e-3, 90.0, 0.10, 0.90, 0.025, 0.03, 0.0,
                 16.0, 0.5, 200.0, 1e-4, k_min=k_min, return_mode=return_mode, **kw)


# Livox Mid-360, user manual v1.2 (2024-01) p. 20: 40 m @ 10 % (100 klx), 70 m @ 80 %, FOV 360 x (-7..52) deg,
# 200,000 pts/s, 10 Hz, distance random error <= 2 cm @ 10 m, angular random error <= 0.15 deg, false alarm ratio
# < 0.01 %, blind zone 0.1 m, 6.5 W. Non-repetitive scan; at 0.1 s its FOV coverage ~ a 32-line spinning lidar (p. 7),
# used for the ray-caster's equivalent rings. Output beam divergence and detection probability of the range spec are
# not published: div 0.03 x 0.28 deg (Livox Avia/Mid-70 datasheets, ASSUMED same optics), p_cal 0.5 ASSUMED.
def mid360(k_min: float = 10, **kw) -> LidarSpec:
    rings = np.linspace(-7.0, 52.0, 32) * D2R
    ppf = 200000.0 / 10.0
    az_eq = 2 * math.pi * 32 / ppf
    return _spec(rings, az_eq, 10.0, 0.03 * D2R, 0.28 * D2R, 0.01, 0.01, 40.0, 0.10, 0.5, 0.02, 0.02, 0.15 * D2R,
                 6.5, 0.1, 100.0, 1e-4, scan_kind=1, pts_per_frame=ppf, fov=(-7.0 * D2R, 52.0 * D2R), k_min=k_min,
                 return_mode=1, **kw)


VLP16 = vlp16()
OS1_64 = os1(64)
OS1_32 = os1(32)
MID360 = mid360()


# ------------------------------------------------------------------------------------------------ helpers (API)
def ring_elevations(spec: LidarSpec):
    """(elevations [NR_MAX] rad in the sensor frame, mask [NR_MAX]); for non-repetitive scanners an equivalent ring
    set with the same points per frame (for the simulator's ray caster)."""
    return spec.ring_elev, spec.ring_mask


def azimuth_step(spec: LidarSpec):
    return spec.az_step


def fov(spec: LidarSpec):
    """(half_h, half_v, r_min, r_max). Vertical FOV may be asymmetric: see fov_v_bounds."""
    return (jnp.asarray(math.pi, jnp.float32), 0.5 * (spec.fov_hi - spec.fov_lo), spec.r_blank, spec.r_max)


def fov_v_bounds(spec: LidarSpec):
    return spec.fov_lo, spec.fov_hi


def revisit_s(spec: LidarSpec, range_setting=None):
    return 1.0 / spec.frame_hz


def power_w(spec: LidarSpec):
    return spec.power


# ------------------------------------------------------------------------------------------------ lidar equation
def _gate(spec):
    return 0.5 * C_LIGHT * spec.pulse_ns * 1e-9


def eff_ext(spec, c_nir):
    """Effective two-way extinction a = eta_ext c_nir used by the lidar equation (forward multiple scattering)."""
    return spec.eta_ext * c_nir


def ln_overlap(spec, r):
    """ln O(r): 2 ln min(1, r / r_full); 0 when r_full_ovl = 0 (oracle: full overlap from the 0.05 m clip)."""
    rf = jnp.maximum(spec.r_full_ovl, 1e-6)
    return jnp.where(spec.r_full_ovl > 0.0, 2.0 * jnp.log(jnp.clip(r / rf, 1e-12, 1.0)), 0.0)


def ln_medium_wave(spec, r, alpha, beta):
    """ln M(r) = ln beta int_{max(r - c tau/2, clip)}^{r} exp(-2 alpha r') O(r') / r'^2 dr'. Below r_full_ovl
    O(r') / r'^2 = 1 / r_full^2, so that part is integrated in closed form; the rest (O = 1) by Simpson in ln r."""
    r = jnp.asarray(r, jnp.float32)
    hi = jnp.maximum(r, R_NEAR_CLIP * 1.0001)
    lo = jnp.maximum(hi - _gate(spec), R_NEAR_CLIP)
    rf = jnp.maximum(spec.r_full_ovl, 0.0)
    mid = jnp.clip(rf, lo, hi)                                    # = lo when r_full_ovl = 0 (full overlap)
    seg = mid - lo
    x = jnp.maximum(2.0 * alpha * seg, 1e-6)
    part_a = jnp.exp(2.0 * alpha * (hi - lo)) * seg * (-jnp.expm1(-x) / x) / jnp.maximum(rf, 1e-6) ** 2
    t = jnp.linspace(0.0, 1.0, N_SIMPSON)
    ul, uh = jnp.log(mid), jnp.log(hi)
    u = ul[..., None] + (uh - ul)[..., None] * t
    f = jnp.exp(-2.0 * alpha * (jnp.exp(u) - hi[..., None]) - u)
    w = np.ones(N_SIMPSON)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    integ = (uh - ul) / (3.0 * (N_SIMPSON - 1)) * jnp.sum(f * jnp.asarray(w, jnp.float32), axis=-1) + part_a
    return jnp.log(jnp.maximum(beta, 1e-30)) - 2.0 * alpha * hi + jnp.log(jnp.maximum(integ, 1e-30))


def ln_threshold(spec):
    """ln N_th: P_point = p_cal for an extended rho_cal target at range_cal in clear air."""
    ln_s = jnp.log(spec.rho_cal / math.pi) - 2.0 * jnp.log(spec.range_cal)
    return ln_s - spec.sigma_ln * ndtri(spec.p_cal)


def _ln_medium_peak(spec, alpha, beta):
    """(ln M_pk, r_pk): the medium-only waveform's single near-range maximum (homogeneous medium)."""
    rg = jnp.exp(jnp.linspace(math.log(R_NEAR_CLIP * 1.001), 0.0, N_PEAK)) * jnp.maximum(3.0 * _gate(spec), 1.0)
    lm = ln_medium_wave(spec, rg, alpha, beta)
    i = jnp.argmax(lm)
    return lm[i], rg[i]


def medium_ctx(spec, alpha, beta):
    """Per-call constants of the margin: (ln N_th, ln M_pk, r_pk)."""
    ln_pk, r_pk = _ln_medium_peak(spec, alpha, beta)
    return ln_threshold(spec), ln_pk, r_pk


def ln_margin(spec, r, ln_rho_cos, alpha, beta, fill, mctx=None):
    """Log detection margin of one shot on a target at range r (>= 0: P_point >= 0.5). Oracle v2 rule."""
    ln_nth, ln_pk, r_pk = medium_ctx(spec, alpha, beta) if mctx is None else mctx
    ln_s = (ln_rho_cos - math.log(math.pi) - 2.0 * jnp.log(r) - 2.0 * alpha * r + jnp.log(jnp.maximum(fill, 1e-30))
            + ln_overlap(spec, r))
    m = ln_s - ln_nth
    ln_co = ln_medium_wave(spec, r, alpha, beta)
    m = jnp.minimum(m, ln_s - ln_co)
    pk_on = (r_pk < r) & (r_pk >= spec.r_blank) & (ln_pk >= ln_nth) & (spec.return_mode < 0.5)
    m = jnp.where(pk_on, jnp.minimum(m, jnp.logaddexp(ln_s, ln_co) - ln_pk), m)
    m = jnp.where(r < spec.r_blank, jnp.minimum(m, jnp.log(jnp.maximum(r, 1e-6) / spec.r_blank)), m)
    return jnp.where(fill > 0.0, m, -1e4)


def p_point(spec, r, ln_rho_cos, alpha, beta, fill, mctx=None):
    return ndtr(ln_margin(spec, r, ln_rho_cos, alpha, beta, fill, mctx) / spec.sigma_ln)


def fill_square(spec, r, a):
    """Oracle fill of a square a x a target: min(1, a/d_h) min(1, a/d_v)."""
    return jnp.minimum(1.0, a / (spec.d0_h + spec.div_h * r)) * jnp.minimum(1.0, a / (spec.d0_v + spec.div_v * r))


def r50(spec, rho, alpha, beta, a=None, r_lo=None, r_hi=None, n_iter: int = 40):
    """Largest range with margin >= 0 (P_point = 0.5) for a square target of side a (None = extended); 0 if none."""
    r_lo = jnp.asarray(spec.r_blank * 1.0001 if r_lo is None else r_lo, jnp.float32)
    r_hi = jnp.asarray(spec.r_max if r_hi is None else r_hi, jnp.float32)
    ln_rc = jnp.log(rho)
    mc = medium_ctx(spec, alpha, beta)

    def m(r):
        f = 1.0 if a is None else fill_square(spec, r, a)
        return ln_margin(spec, r, ln_rc, alpha, beta, f, mc)

    grid = jnp.exp(jnp.linspace(jnp.log(r_lo), jnp.log(r_hi), N_GRID_R50))
    okg = jax.vmap(m)(grid) >= 0.0
    idx = jnp.arange(N_GRID_R50)
    last = jnp.max(jnp.where(okg, idx, -1))
    lo0 = grid[jnp.clip(last, 0, N_GRID_R50 - 1)]
    hi0 = grid[jnp.clip(last + 1, 0, N_GRID_R50 - 1)]

    def body(_, b):
        lo, hi = b
        mid = jnp.sqrt(lo * hi)
        good = m(mid) >= 0.0
        return jnp.where(good, mid, lo), jnp.where(good, hi, mid)

    lo, _ = jax.lax.fori_loop(0, n_iter, body, (lo0, hi0))
    return jnp.where(last < 0, 0.0, jnp.where(last == N_GRID_R50 - 1, r_hi, lo))


def fog_survival(c_nir):
    """Range-independent per-point survival of target returns in an aerosol of 905 nm extinction c_nir (1/m):
    exp(-(c_nir / FOG_SURV_C0)^FOG_SURV_N). EMPIRICAL (PAB chamber fit, see the constants)."""
    x = jnp.maximum(jnp.asarray(c_nir, jnp.float32), 0.0) / FOG_SURV_C0
    return jnp.exp(-(x ** FOG_SURV_N))


def silhouette_fill(shape):
    """Fraction of the bounding cylinder's shots that return, by catalog shape id (SILHOUETTE_FILL)."""
    tab = jnp.asarray(SILHOUETTE_FILL, jnp.float32)
    return tab[jnp.clip(jnp.asarray(shape, jnp.int32), 0, len(SILHOUETTE_FILL) - 1)]


# ------------------------------------------------------------------------------------------------ counting
def _p_at_least(k, n, sp, sp2):
    """P(N >= k), N = sum over rings of Binomial(n, p_k), via the binomial with equal mean and variance:
    n* = n (sum p)^2 / sum p^2, p* = sum p^2 / sum p."""
    ok = (sp > 1e-12) & (n > 0)
    sp_ = jnp.where(ok, sp, 1.0)
    ns = n * sp_ * sp_ / jnp.maximum(sp2, 1e-30)
    ps = jnp.clip(sp2 / sp_, 0.0, 1.0)
    b = ns - k + 1.0
    val = betainc(k, jnp.maximum(b, 1e-6), ps)
    return jnp.where(ok & (b > 0.0), val, 0.0)


# ------------------------------------------------------------------------------------------------ capability
def capability(spec: LidarSpec, pose: SensorPose, lights: Lights, light_vis, tgt_pos, tgt: TargetPhys,
               medium: Medium, f_sil=None) -> Capability:
    """f_sil: silhouette fill override (None = SILHOUETTE_FILL by tgt.shape; real-data checks pass a measured value)."""
    pos, R = pose.pos, pose.R
    air = 1.0 - medium.is_water
    alpha, beta = eff_ext(spec, medium.c_nir), medium.beta_pi_nir
    half_h = 0.5 * tgt.height
    # in-air lidar sees only the part above the water, and above the water-plane height filter when it is on
    z_lo = jnp.maximum(tgt_pos[2] - half_h, jnp.maximum(spec.z_filt, 0.0))
    z_hi = tgt_pos[2] + half_h
    h_vis = jnp.maximum(z_hi - z_lo, 0.0)
    dxy = tgt_pos[:2] - pos[:2]
    rho_h = jnp.maximum(jnp.linalg.norm(dxy), 1e-3)
    rho_f = jnp.maximum(rho_h - 0.5 * tgt.width, 0.05)    # front face
    d_s = R.T @ (tgt_pos - pos)
    az_t = jnp.arctan2(d_s[1], d_s[0])
    # sensor-frame elevations of the visible extent (front face)
    def elev_s(z):
        p = jnp.array([pos[0] + dxy[0] * rho_f / rho_h, pos[1] + dxy[1] * rho_f / rho_h, z])
        q = R.T @ (p - pos)
        return jnp.arctan2(q[2], jnp.hypot(q[0], q[1]))
    e_lo, e_hi = elev_s(z_lo), elev_s(z_hi)
    r_c = jnp.sqrt(rho_f ** 2 + (0.5 * (z_lo + z_hi) - pos[2]) ** 2)
    in_fov = ((e_hi >= spec.fov_lo - spec.div_v) & (e_lo <= spec.fov_hi + spec.div_v) & (h_vis > 0.0)
              & (r_c >= spec.r_blank) & (r_c <= spec.r_max)).astype(jnp.float32) * air
    ln_rc = jnp.log(jnp.maximum(tgt.rho_nir, 1e-6))
    width_ang = 2.0 * jnp.arctan(0.5 * tgt.width / rho_h)
    k = jnp.maximum(spec.k_min, 1.0)
    mc = medium_ctx(spec, alpha, beta)
    # per-point thinning (does not change the margin): range-independent fog survival x silhouette fill
    thin = fog_survival(medium.c_nir) * (silhouette_fill(tgt.shape) if f_sil is None else f_sil)

    # ---- spinning rings
    ce, se = jnp.cos(spec.ring_elev), jnp.sin(spec.ring_elev)
    u = jnp.stack([ce * jnp.cos(az_t), ce * jnp.sin(az_t), se], axis=-1)        # [NR, 3] sensor frame
    w = u @ R.T                                                                  # world
    wh = jnp.maximum(jnp.hypot(w[:, 0], w[:, 1]), 1e-6)
    toward = (w[:, 0] * dxy[0] + w[:, 1] * dxy[1]) > 0.0
    z_k = pos[2] + rho_f * w[:, 2] / wh
    sl_k = rho_f / wh
    dv = spec.d0_v + spec.div_v * sl_k
    v_k = jnp.clip(jnp.minimum(z_k + 0.5 * dv, z_hi) - jnp.maximum(z_k - 0.5 * dv, z_lo), 0.0, None) / dv
    v_k = v_k * spec.ring_mask * toward
    f_h = jnp.minimum(1.0, tgt.width / (spec.d0_h + spec.div_h * sl_k))
    p_k = p_point(spec, sl_k, ln_rc, alpha, beta, f_h * v_k, mc) * (v_k > 0) * thin
    sp, sp2 = jnp.sum(p_k), jnp.sum(p_k * p_k)
    n_az = width_ang / spec.az_step
    n_lo = jnp.floor(n_az)
    fr = n_az - n_lo
    pd_ring = (1.0 - fr) * _p_at_least(k, n_lo, sp, sp2) + fr * _p_at_least(k, n_lo + 1.0, sp, sp2)
    n_ring = n_az * sp
    n_rings_hit = jnp.sum(v_k > 0)

    # ---- non-repetitive (Poisson over the FOV)
    omega_fov = 2.0 * math.pi * (jnp.sin(spec.fov_hi) - jnp.sin(spec.fov_lo))
    dens = spec.pts_per_frame / omega_fov
    ev = jnp.maximum(jnp.minimum(e_hi, spec.fov_hi) - jnp.maximum(e_lo, spec.fov_lo), 0.0)
    f_v1 = jnp.minimum(1.0, h_vis / (spec.d0_v + spec.div_v * r_c))
    f_h1 = jnp.minimum(1.0, tgt.width / (spec.d0_h + spec.div_h * r_c))
    p1 = p_point(spec, r_c, ln_rc, alpha, beta, f_h1 * f_v1, mc) * thin
    mu = dens * width_ang * ev * jnp.cos(0.5 * (e_lo + e_hi)) * p1
    pd_nr = gammainc(k, jnp.maximum(mu, 1e-30))

    nonrep = spec.scan_kind > 0.5
    p_det = jnp.where(nonrep, pd_nr, pd_ring) * in_fov
    n_pts = jnp.where(nonrep, mu, n_ring) * in_fov
    n_eff = jnp.maximum(n_pts, 1.0)
    dz_ang = (spec.fov_hi - spec.fov_lo) / jnp.maximum(jnp.sum(spec.ring_mask) - 1.0, 1.0)
    az_q = jnp.where(nonrep, 0.0, spec.az_step)
    sigma_r = jnp.sqrt(spec.range_acc ** 2 + spec.range_prec ** 2 / n_eff)
    sigma_xr = jnp.sqrt((r_c * az_q) ** 2 / 12.0 + (r_c * spec.ang_sigma) ** 2 / n_eff
                        + tgt.width ** 2 / (12.0 * n_eff))
    nz = jnp.where(nonrep, n_eff, jnp.maximum(n_rings_hit, 1.0))
    sigma_z = jnp.sqrt((r_c * jnp.where(nonrep, 0.0, dz_ang)) ** 2 / 12.0 + (r_c * spec.ang_sigma) ** 2 / n_eff
                       + h_vis ** 2 / (12.0 * nz))
    snr = jnp.exp(jnp.minimum(ln_margin(spec, r_c, ln_rc, alpha, beta, f_h1 * jnp.where(nonrep, f_v1, 1.0), mc),
                              30.0))
    return Capability(p_det=p_det, p_attr=jnp.zeros(N_ATTR), sigma_r=sigma_r, sigma_xr=sigma_xr, sigma_z=sigma_z,
                      in_fov=in_fov, snr=snr, n_px=n_pts)


# ------------------------------------------------------------------------------------------------ clutter
def wind_from_sea_state(ss):
    """Douglas sea state -> wind speed (m/s) via WMO 3700 mid H_s and Pierson-Moskowitz H_s = 0.21 U^2 / g."""
    hs = jnp.interp(jnp.clip(ss, 0.0, 9.0), jnp.arange(10.0), jnp.asarray(SS_HS, jnp.float32))
    return jnp.sqrt(hs * G / PM_COEF)


def sea_surface_backscatter(theta, U):
    """(gamma_spec, W): quasi-specular backscatter (1/sr) of the clean sea surface at incidence theta from nadir,
    Menzies et al. 1998 / Josset et al. 2010 with Cox-Munk slopes, and the whitecap fraction W."""
    s2 = COX_MUNK_S2[0] + COX_MUNK_S2[1] * U
    t2 = jnp.tan(theta) ** 2
    g = RHO_FRESNEL / (4.0 * math.pi * s2 * jnp.cos(theta) ** 4) * jnp.exp(-jnp.minimum(t2 / s2, 80.0))
    W = jnp.clip(MONAHAN[0] * U ** MONAHAN[1], 0.0, 1.0)
    return g, W


def _shots_per_frame(spec):
    n = jnp.sum(spec.ring_mask) * 2.0 * math.pi / spec.az_step
    return jnp.where(spec.scan_kind > 0.5, spec.pts_per_frame, n)


def point_clutter(spec: LidarSpec, pose: SensorPose, medium: Medium, ctx: ClutterCtx, r):
    """Spurious points per m^2 (horizontal) per look at horizontal ranges r [NR], by source:
    (volume: fog/haze/rain, sea surface + hull wash, spray, intrinsic)."""
    r = jnp.maximum(jnp.asarray(r, jnp.float32), 0.05)
    air = 1.0 - medium.is_water
    nsh = _shots_per_frame(spec)
    ln_nth = ln_threshold(spec)
    a_fog = eff_ext(spec, medium.c_nir)
    mc = medium_ctx(spec, a_fog, medium.beta_pi_nir)
    # volume backscatter (fog/haze from the medium + rain from ctx) on shots with no later surface return (sky, water
    # at grazing): the medium alone forms ONE return pulse (a single run above N_th), reported in either mode at the
    # maximum of the noisy waveform over the unblanked window. Noise is independent per range cell of one gate length
    # (log-normal sigma_ln, the target's spread); argmax over cells = softmax of ln M / tau, tau = sigma_ln sqrt(6)/pi
    # (Gumbel with the same variance). P_any = Phi((ln M_max - ln N_th) / sigma_ln). With the biaxial overlap the
    # waveform is a plateau out to ~r_full_ovl and falls as r^-2 beyond, so the halo sits at r_blank..~r_full_ovl.
    # The slowly decaying tail does not trigger a separate (later) return: Bijelic 2018 Fig 8 (HDL-64 last echo) shows
    # the V ~ 15 m halo at 1.5-3 m and no fog excess at 3-6 m (a last-threshold-crossing law puts it at 6.7-9 m).
    a_rain = RAIN_ALPHA[0] * jnp.maximum(ctx.rain_mm_h, 0.0) ** RAIN_ALPHA[1]
    beta = medium.beta_pi_nir + a_rain / RAIN_LIDAR_RATIO
    alpha = a_fog + a_rain
    gate = _gate(spec)
    r_cell = spec.r_blank + gate * (jnp.arange(N_FOG_CELL, dtype=jnp.float32) + 0.5)
    lm_cell = ln_medium_wave(spec, r_cell, alpha, beta)
    ln_mx = jnp.maximum(jnp.max(lm_cell), ln_medium_wave(spec, spec.r_blank * 1.0001, alpha, beta))
    p_any = ndtr((ln_mx - ln_nth) / spec.sigma_ln)
    w_cell = jax.nn.softmax(lm_cell / (spec.sigma_ln * math.sqrt(6.0) / math.pi))
    u = (r - spec.r_blank) / gate
    inside = (u >= 0.0) & (u < N_FOG_CELL)
    pdf = p_any * w_cell[jnp.clip(jnp.floor(u), 0, N_FOG_CELL - 1).astype(jnp.int32)] * inside / gate
    lam_vol = nsh * pdf / (2.0 * math.pi * r)
    # sea surface: shots per m^2 of water = (shots per sr) * h / (r^2 + h^2)^1.5 inside the downward FOV
    h = jnp.maximum(pose.pos[2], 0.05)
    tilt = jnp.arcsin(jnp.clip(jnp.hypot(pose.R[2, 0], pose.R[2, 1]), 0.0, 1.0))   # sensor z-axis tilt
    dep = jnp.arctan2(h, r)                                                       # depression to the water at r
    covered = (-dep >= spec.fov_lo - tilt - spec.div_v) & (-dep <= spec.fov_hi + tilt)
    omega_fov = 2.0 * math.pi * (jnp.sin(spec.fov_hi) - jnp.sin(spec.fov_lo))
    slant = jnp.sqrt(r * r + h * h)
    dens = nsh / omega_fov * h / slant ** 3
    theta = jnp.arctan2(r, h)
    U = wind_from_sea_state(ctx.sea_state)
    g_spec, W = sea_surface_backscatter(theta, U)
    ln_g = jnp.log(jnp.maximum(math.pi * g_spec, 1e-30))
    p_spec = p_point(spec, slant, ln_g, a_fog, medium.beta_pi_nir, 1.0, mc)
    p_foam = p_point(spec, slant, jnp.log(RHO_FOAM_NIR * jnp.cos(theta)), a_fog, medium.beta_pi_nir, 1.0, mc)
    # hull wash: boat-generated foam coverage beside/behind the hull, scaling with own speed
    v = jnp.maximum(jnp.asarray(ctx.speed_mps, jnp.float32), 0.0)
    w_wash = jnp.clip(spec.wash_p0 * (v / WASH_V0) ** spec.wash_k, 0.0, 1.0)
    w_wash = w_wash * WASH_AZ_FRAC * ((r >= WASH_R[0]) & (r <= WASH_R[1]))
    # water-plane height filter: surface returns survive only on crests above z_filt (elevation ~ N(0, (H_s/4)^2))
    sig_eta = 0.25 * jnp.interp(jnp.clip(ctx.sea_state, 0.0, 9.0), jnp.arange(10.0), jnp.asarray(SS_HS, jnp.float32))
    keep = jnp.where(spec.z_filt > 0.0, 2.0 * ndtr(-spec.z_filt / jnp.maximum(sig_eta, 1e-3)), 1.0)
    lam_sea = dens * covered * ((1.0 - W) * p_spec + (W + w_wash) * p_foam) * keep * fog_survival(medium.c_nir)
    lam_spray = SPRAY_PTS_M2_PER_SS * jnp.maximum(ctx.sea_state - SPRAY_SS0, 0.0) * (r <= SPRAY_R_M)
    lam_int = spec.fp_rate * nsh / (2.0 * math.pi * r * spec.r_max) * (r <= spec.r_max)
    return lam_vol * air, lam_sea * air, lam_spray * air, lam_int * air


def log10_finite_clusters(x, k):
    """log10 g_k(x): finite clusters with >= k points per pi tol^2 at mean neighbour count x = lam pi tol^2
    (PERC_LOG10_G; linear in log10 x and in k; below the grid g_k ~ x^k, above it the last slope, floor 1e-12)."""
    kk = jnp.clip(jnp.asarray(k, jnp.float32), PERC_K[0], PERC_K[-1])
    kt = jnp.asarray(PERC_K, jnp.float32)
    j = jnp.clip(jnp.searchsorted(kt, kk) - 1, 0, len(PERC_K) - 2)
    wk = (kk - kt[j]) / (kt[j + 1] - kt[j])
    tab = jnp.asarray(PERC_LOG10_G)
    lx = jnp.log10(jnp.maximum(x, 1e-30))
    u = (lx - PERC_LOG10_X0) / (PERC_LOG10_X1 - PERC_LOG10_X0) * (PERC_NX - 1)
    i = jnp.clip(jnp.floor(u), 0, PERC_NX - 2).astype(jnp.int32)
    wi = jnp.clip(u - i, 0.0, 1.0)
    col = lambda jj: (1.0 - wi) * tab[i, jj] + wi * tab[i + 1, jj]
    lg = (1.0 - wk) * col(j) + wk * col(j + 1)
    dlx = (PERC_LOG10_X1 - PERC_LOG10_X0) / (PERC_NX - 1)
    row = lambda ii: (1.0 - wk) * tab[ii, j] + wk * tab[ii, j + 1]
    hi = jnp.maximum(row(-1) + (row(-1) - row(-2)) / dlx * (lx - PERC_LOG10_X1), -12.0)
    lo = row(0) + kk * (lx - PERC_LOG10_X0)
    return jnp.where(lx < PERC_LOG10_X0, lo, jnp.where(lx > PERC_LOG10_X1, hi, lg))


def _p_giant(x):
    """Smooth indicator of the supercritical (giant-cluster) regime, x > X_PERC (width ~5 % in x)."""
    return jax.nn.sigmoid((jnp.log(jnp.maximum(x, 1e-30)) - math.log(X_PERC)) / 0.05)


def clutter_density(spec: LidarSpec, pose: SensorPose, medium: Medium, ctx: ClutterCtx, r):
    """False clusters per m^2 per look at horizontal ranges r [NR]. Spurious points (point_clutter, density lam) are
    clustered by 2-D Euclidean linking at clus_tol; a cluster counts when it holds >= k_min points.
      * finite clusters: g_k(x) / (pi tol^2), x = lam pi tol^2 (PERC_LOG10_G, local Poisson approximation);
      * where x > X_PERC the points percolate into one giant cluster: ONE per look, spread uniformly over the
        supercritical area A_sc (located on an internal log grid r_blank..r_max), weighted by min(1, A_sc / pi tol^2)
        and by P(>= k_min points). A crop that removes part of A_sc keeps the matching fraction (the real ring stays
        one cluster while any of it survives: <= 1 cluster per look of error).
    The former rule (P(>= k_min Poisson points in one disc) / pi tol^2) counted every disc of a continuous fog halo
    as a separate cluster (65-96 per look on the ASV VLP-16 at V_K 30-44 m; CEREMA chamber scans: one blob)."""
    a_c = math.pi * spec.clus_tol ** 2
    k = jnp.maximum(spec.k_min, 1.0)
    lam = sum(point_clutter(spec, pose, medium, ctx, r))
    x = lam * a_c
    finite = jnp.power(10.0, log10_finite_clusters(x, k)) / a_c
    rg = jnp.exp(jnp.linspace(jnp.log(jnp.maximum(spec.r_blank, 0.05)), jnp.log(spec.r_max), N_GIANT_GRID + 1))
    rgc, drg = jnp.sqrt(rg[1:] * rg[:-1]), rg[1:] - rg[:-1]
    lam_g = sum(point_clutter(spec, pose, medium, ctx, rgc))
    wg = _p_giant(lam_g * a_c) * 2.0 * math.pi * rgc * drg
    a_sc = jnp.sum(wg)
    n_giant = jnp.minimum(1.0, a_sc / a_c) * gammainc(k, jnp.maximum(jnp.sum(lam_g * wg), 1e-30))
    giant = n_giant * _p_giant(x) / jnp.maximum(a_sc, 1e-6)
    return jnp.where(lam > 0.0, finite + giant, 0.0)


def max_map_range(spec: LidarSpec, pose: SensorPose, medium: Medium, surface: SurfacePhys):
    """Range at which an extended surface (wall, shore) of reflectance rho_nir at normal incidence still returns
    points with P = 0.5 (fog gate physics included). 0 if not even at the blanking range; underwater 0."""
    rr = r50(spec, jnp.maximum(surface.rho_nir, 1e-6), eff_ext(spec, medium.c_nir), medium.beta_pi_nir)
    return rr * (1.0 - medium.is_water)
