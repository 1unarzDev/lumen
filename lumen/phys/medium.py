"""Medium constructors returning `lumen.core.types.Medium` (SYSTEM.md D4). Sources: docs/SOURCES.md rows proposed in
.tmp/W2_sources.md; every table below carries its citation inline.

Water: per camera band (R, G, B) beam attenuation c = a + b and albedo omega = b / c from the Jerlov-type IOPs of
Solonenko & Mobley 2015 (Appl. Opt. 54:5392, Tables 4-7: a and b at 25 nm steps, 425-700 nm). A camera band is the
camera channel response x lamp spectrum: a Gaussian channel (sigma 25 nm, ~59 nm FWHM) centred R 630 / G 530 /
B 460 nm, times a 6000 K blackbody, in photon units (W8; R centre = the IMX265 EMVA 1288 red test wavelength, which
also matches the Sirius red/green colour slope; SWEPT 600-650 via red_nm). The tables are linearly interpolated in
wavelength, so the band value is an exact weighted sum over the 25 nm table points (`band_weights`).

Single-scattering albedo at fixed c (W8): `water_from_c530(..., omega_g=...)` sets the green-band albedo
independently of c530. Default 'petzold' = regression on the 8 measured Petzold 1972 stations (omega(530) =
0.736 + 0.208 ln c530; 0.55 at c 0.4, 0.69 at 0.8, 0.90 at 2.2). 'jerlov' = the Solonenko & Mobley value (0.79-0.86
in coastal water: too little absorption for the Sirius seabed fall-off, CHECK_optics_rovframe). A float sets it
(SWEPT 0.45-0.85). c(lambda) keeps the Jerlov spectral shape; the albedo change converts particle scattering into
absorption with the particle-scattering spectrum (spectrally flat particle albedo), which keeps K_B/K_G inside the
Sirius measurement (scaling non-water absorption, the old water_petzold, gave K_B/K_G 2.0-2.2 vs 1.06-1.27).

Phase function (W8): two-term HG (1 - beta) HG(g) + beta HG(-g2) with g 0.94, beta 0.0043, g2 0.55, fitted to the
Petzold 1972 VSFs of the five coastal + harbour stations at 60-180 deg (rms log error 0.04; b_b/b 0.0168 vs 0.0168
measured). HG(0.92) underestimated p(170-180 deg) 2x there. The forward peak (< 10 deg) is NOT fitted: lumen's
forward model (beam spread, glow) uses only g, and the Sirius contrast loss is scale-free from 4 to 64 mm.
Red does attenuate faster than green in oceanic and clear-coastal water (I-III, 1C); in turbid coastal water (3C and
beyond) particle scattering (b ~ 1/lambda) dominates and the order flips: blue dies first and red ~ green (Jerlov's
coastal types transmit best near 550-600 nm). This is what the published IOPs say; it is not narrowed here.

Air: Koschmieder c(550) = 3.912 / V (2 % contrast threshold; fog-chamber papers quote MOR, c = 3.0 / V: convert with
`vis_koschmieder_from_mor`); per-band Angstrom scaling; 905 nm and LWIR from the Mie-derived ratios of
lumen/domains/drone.yaml and lumen/photometry/lidar.py; fog back lobe (two-term HG) from drone.yaml (AIRCAL-F0).
"""
from __future__ import annotations

import math
import warnings

import jax.numpy as jnp
import numpy as np

from lumen.core.types import Medium

# ------------------------------------------------------------------------------------------------ band model
TABLE_WL = np.array([425, 450, 475, 500, 525, 550, 575, 600, 625, 650, 675, 700], dtype=float)
RED_NM = 630.0      # R channel centre: IMX265 EMVA 1288 red wavelength (FLIR BFS-PGE-31S4C report); SWEPT 600-650
CHANNEL_NM = np.array([RED_NM, 530.0, 460.0])     # R, G, B Gaussian channel centres (G/B: Sony colour CFA peaks)
CHANNEL_SIGMA_NM = 25.0                            # Gaussian channel width (~59 nm FWHM; ASSUMED)
BAND_CCT_K = 6000.0                                # lamp spectrum for the band weights (camera.LAMP_CCT_K)


def _planck_rel(lam_nm, T):
    lam = lam_nm * 1e-9
    return 1.0 / (lam ** 5 * (np.exp(6.62607015e-34 * 2.99792458e8 / (lam * 1.380649e-23 * T)) - 1.0))


def band_weights(red_nm: float = RED_NM, centres=None) -> np.ndarray:
    """[3, len(TABLE_WL)] weights: band value = W @ table row, for tables linearly interpolated between TABLE_WL.
    Response = Gaussian channel x blackbody(BAND_CCT_K) x lambda (photon counting); each weight is the response
    integrated against the interpolation hat function of that table point (exact for piecewise-linear tables).
    The response beyond the table ends is folded onto the end points."""
    cen = np.array([red_nm, CHANNEL_NM[1], CHANNEL_NM[2]] if centres is None else centres, float)
    lam = np.linspace(380.0, 760.0, 3041)
    out = np.zeros((3, TABLE_WL.size))
    lc = np.clip(lam, TABLE_WL[0], TABLE_WL[-1])
    for b in range(3):
        resp = np.exp(-0.5 * ((lam - cen[b]) / CHANNEL_SIGMA_NM) ** 2) * _planck_rel(lam, BAND_CCT_K) * lam
        for k in range(TABLE_WL.size):
            hat = np.interp(lc, TABLE_WL, np.eye(TABLE_WL.size)[k])
            out[b, k] = np.trapezoid(resp * hat, lam)
        out[b] /= out[b].sum()
    return out


BAND_KERNEL = band_weights()          # default band weights (name kept for callers)
BAND_CENTRE_NM = CHANNEL_NM.copy()

# Solonenko & Mobley 2015, Appl. Opt. 54:5392, Tables 4-7 (a, b in 1/m at TABLE_WL), transcribed via the
# `jerlov` package (Zenodo 10.5281/zenodo.24834869, solonenko2015_iop.csv, published_value column) and spot-checked
# against the paper's structure. 5C a at 600/625 nm is absent from the source (flagged); filled with the geometric
# mean of 3C and 7C (DERIVED). I/IA b are flagged inconsistent with the paper's own Table 3 but are tiny (clear water).
JERLOV_A = {
    "I":   [0.017, 0.018, 0.019, 0.026, 0.046, 0.062, 0.082, 0.228, 0.295, 0.334, 0.434, 0.582],
    "IA":  [0.0225, 0.0221, 0.0216, 0.0282, 0.0468, 0.0622, 0.0821, 0.228, 0.295, 0.334, 0.435, 0.582],
    "IB":  [0.0246, 0.0235, 0.0225, 0.0287, 0.0469, 0.0623, 0.0822, 0.2278, 0.296, 0.334, 0.435, 0.582],
    "II":  [0.0257, 0.0241, 0.0228, 0.0288, 0.0469, 0.0622, 0.0821, 0.228, 0.296, 0.334, 0.436, 0.582],
    "III": [0.0449, 0.0388, 0.0335, 0.0358, 0.0507, 0.0646, 0.0838, 0.229, 0.297, 0.336, 0.439, 0.583],
    "1C":  [0.147, 0.105, 0.077, 0.064, 0.068, 0.076, 0.092, 0.236, 0.304, 0.344, 0.455, 0.586],
    "3C":  [0.236, 0.154, 0.105, 0.081, 0.078, 0.082, 0.095, 0.239, 0.307, 0.346, 0.477, 0.592],
    "5C":  [0.437, 0.297, 0.204, 0.151, 0.127, 0.117, 0.119, 0.259, 0.327, 0.367, 0.499, 0.598],
    "7C":  [0.753, 0.542, 0.388, 0.29, 0.233, 0.195, 0.175, 0.301, 0.367, 0.403, 0.559, 0.621],
    "9C":  [1.242, 0.943, 0.709, 0.543, 0.43, 0.348, 0.291, 0.39, 0.436, 0.456, 0.604, 0.651],
}
JERLOV_B = {
    "I":   [0.00482, 0.00381, 0.00306, 0.00249, 0.00205, 0.0017, 0.00143, 0.00122, 0.00104, 0.000899, 0.000782, 0.000685],
    "IA":  [0.00755, 0.00631, 0.00536, 0.00461, 0.00402, 0.00354, 0.00315, 0.00283, 0.00256, 0.00234, 0.00214, 0.00198],
    "IB":  [0.0732, 0.068, 0.0635, 0.0597, 0.0565, 0.0536, 0.0511, 0.0488, 0.0468, 0.045, 0.0434, 0.042],
    "II":  [0.555, 0.504, 0.459, 0.421, 0.387, 0.358, 0.332, 0.309, 0.288, 0.27, 0.253, 0.238],
    "III": [1.52, 1.38, 1.26, 1.152, 1.06, 0.98, 0.908, 0.845, 0.788, 0.737, 0.692, 0.65],
    "1C":  [0.567, 0.514, 0.469, 0.429, 0.395, 0.365, 0.338, 0.314, 0.293, 0.274, 0.257, 0.242],
    "3C":  [1.65, 1.5, 1.36, 1.25, 1.15, 1.06, 0.985, 0.916, 0.855, 0.8, 0.7542, 0.709],
    "5C":  [2.06, 1.87, 1.71, 1.56, 1.44, 1.33, 1.23, 1.1468, 1.0702, 1.0014, 0.9395, 0.8834],
    "7C":  [3.63, 3.3, 3.01, 2.76, 2.54, 2.35, 2.18, 2.03, 1.89, 1.77, 1.66, 1.56],
    "9C":  [4.84, 4.39, 4.01, 3.67, 3.38, 3.12, 2.89, 2.69, 2.51, 2.35, 2.2, 2.07],
}
# Modelled Kd (1/m) from the same tables (diffuse attenuation of downwelling irradiance; ambient decay with depth).
# 5C at 600/625 absent in the source: geometric mean of 3C and 7C (DERIVED). W8, 650-700: 3C 675/700 = Williamson
# a + (Kd - a) of 3C at 650 (DERIVED); 5C 650-700 = geometric mean of 3C and 7C (DERIVED). Ambient light only.
JERLOV_KD = {
    "I":   [0.022, 0.022, 0.021, 0.029, 0.049, 0.065, 0.085, 0.233, 0.302, 0.341, 0.444, 0.595],
    "IA":  [0.0274, 0.0264, 0.0253, 0.0316, 0.0503, 0.0658, 0.0858, 0.234, 0.303, 0.342, 0.445, 0.595],
    "IB":  [0.036, 0.0342, 0.0325, 0.0386, 0.0572, 0.0726, 0.0926, 0.241, 0.31, 0.349, 0.452, 0.602],
    "II":  [0.0671, 0.062, 0.0579, 0.0641, 0.0845, 0.0999, 0.12, 0.27, 0.337, 0.375, 0.476, 0.624],
    "III": [0.14, 0.124, 0.11, 0.109, 0.129, 0.144, 0.164, 0.324, 0.39, 0.426, 0.528, 0.672],
    "1C":  [0.236, 0.179, 0.139, 0.12, 0.121, 0.129, 0.146, 0.317, 0.395, 0.439, 0.568, 0.721],
    "3C":  [0.439, 0.319, 0.24, 0.197, 0.187, 0.187, 0.201, 0.38, 0.456, 0.498, 0.629, 0.744],
    "5C":  [0.729, 0.535, 0.401, 0.319, 0.277, 0.255, 0.252, 0.4475, 0.5231, 0.5623, 0.716, 0.806],
    "7C":  [1.21, 0.924, 0.71, 0.56, 0.47, 0.409, 0.371, 0.527, 0.6, 0.635, 0.815, 0.874],
    "9C":  [1.97, 1.56, 1.24, 1.0, 0.826, 0.696, 0.603, 0.72, 0.763, 0.775, 0.945, 0.99],
}
JERLOV_TYPES = tuple(JERLOV_A)
COASTAL_SEQUENCE = ("I", "IA", "IB", "1C", "3C", "5C", "7C", "9C")   # c(G) increases monotonically along this
OCEANIC_SEQUENCE = ("I", "IA", "IB", "II", "III")

# Petzold 1972 (SIO Ref. 72-78) stations at 530 nm (c, a, b in 1/m), as tabulated by Mobley, Light and Water
# (1994) Table 3.10: clear ocean AUTEC 8, coastal ocean HAOCE 11, turbid harbour NUC 2040.
PETZOLD = {"clear_ocean": (0.151, 0.114, 0.037), "coastal": (0.398, 0.179, 0.219), "harbour": (2.190, 0.366, 1.824)}
# All 8 Petzold 1972 stations at 530 nm (c, b) (jerlov pkg petzold1972_stations.csv, from the report): AUTEC 7/8/9,
# HAOCE 5/11, NUC 2200/2040/2240. omega = 0.59 0.25 0.26 | 0.59 0.55 | 0.82 0.83 0.91.
PETZOLD_ALL = {"AUTEC 7": (0.199, 0.117), "AUTEC 8": (0.151, 0.037), "AUTEC 9": (0.165, 0.043),
               "HAOCE 5": (0.470, 0.275), "HAOCE 11": (0.398, 0.219), "NUC 2200": (1.920, 1.583),
               "NUC 2040": (2.190, 1.824), "NUC 2240": (1.330, 1.205)}
# Default green albedo vs c530: least squares omega = A + B ln c over the 8 stations (residual sd 0.10, worst AUTEC 7
# +0.19). Capped at 0.92 (above the largest measured 0.91; extrapolation beyond c 2.2). SWEPT [0.45, 0.85].
OMEGA_PETZOLD_A, OMEGA_PETZOLD_B, OMEGA_MAX = 0.7359, 0.2081, 0.92

# Water phase function: two-term HG fitted to the Petzold VSFs (W8, .tmp/w8/fit_tthg.py): geometric mean of the five
# coastal + harbour stations (HAOCE 5/11, NUC 2200/2040/2240) normalised by b, 60-180 deg, plus b_b/b. Result
# g 0.940, beta 0.0043, g2 0.547: p(90/120/150/170/180) = 0.0037/0.0023/0.0026/0.0036/0.0039 /sr vs Petzold
# 0.0035/0.0024/0.0025/0.0037/0.0039 (HG 0.92: 0.0049/0.0027/0.0019/0.0018/0.0017); b_b/b 0.0168 (Petzold 0.013-0.020).
# Mean cosine 0.934 (Petzold coastal 0.94, harbour 0.92). Fits by group: coastal only g .958/beta .005/g2 .60;
# harbour only .927/.0032/.53; all 8 incl. clear ocean .932/.0107/.44 (b_b/b 0.024).
G_WATER = 0.94            # forward lobe (also sets the forward-spread variance phi2 = 2 (1 - g))
BACK_BETA_WATER = 0.0043  # back-lobe weight
BACK_G2_WATER = 0.55      # back-lobe asymmetry
N_WATER = 1.333           # refractive index of water (flat-port refraction)
A_W_905 = 6.79            # pure-water absorption at 905 nm (1/m) = 4 pi k / lambda, k = 4.86e-7 (Hale & Querry 1973)
A_W_LWIR = 6.4e4          # pure-water absorption at 10 um (1/m), k = 0.0508 (Hale & Querry 1973)


_W_CACHE = {}


def _weights(red_nm=RED_NM):
    k = float(red_nm)
    if k not in _W_CACHE:
        _W_CACHE[k] = band_weights(k)
    return _W_CACHE[k]


def _band(table_row, red_nm=RED_NM) -> np.ndarray:
    return _weights(red_nm) @ np.asarray(table_row, float)


def jerlov_band_iops(name: str, red_nm: float = RED_NM):
    """(a[3], b[3], kd[3]) per camera band R, G, B for a Jerlov type."""
    return _band(JERLOV_A[name], red_nm), _band(JERLOV_B[name], red_nm), _band(JERLOV_KD[name], red_nm)


def _hg(cosg, g):
    return (1.0 - g * g) / (4.0 * math.pi * (1.0 + g * g - 2.0 * g * cosg) ** 1.5)


def water_phase_pi():
    """Water phase function at 180 deg (1/sr): two-term HG above."""
    return (1.0 - BACK_BETA_WATER) * _hg(-1.0, G_WATER) + BACK_BETA_WATER * _hg(-1.0, -BACK_G2_WATER)


def _water_medium(a, b, ambient_lux=0.0, alpha_ac=0.0) -> Medium:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    c = a + b
    om = np.where(c > 0, b / np.maximum(c, 1e-12), 0.0)
    b_nir = b[1] * (530.0 / 905.0)                # particle scattering ~ 1/lambda (Solonenko & Mobley b model)
    c_nir = A_W_905 + b_nir
    f = jnp.float32
    return Medium(c=jnp.asarray(c, f), omega=jnp.asarray(om, f), g=f(G_WATER), back_beta=f(BACK_BETA_WATER),
                  back_g2=f(BACK_G2_WATER), c_nir=f(c_nir), beta_pi_nir=f(b_nir * water_phase_pi()),
                  c_lwir=f(A_W_LWIR), alpha_ac=f(alpha_ac), ambient_lux=f(ambient_lux), is_water=f(1.0))


def water_jerlov(name: str, ambient_lux: float = 0.0, alpha_ac: float = 0.0, red_nm: float = RED_NM) -> Medium:
    """Published Solonenko & Mobley IOPs of one Jerlov type (albedo as published, i.e. the 'jerlov' omega)."""
    if name in ("II", "III"):
        warnings.warn(f"Jerlov oceanic {name}: Solonenko & Mobley b gives c_G {'0.43' if name == 'II' else '1.11'} /m "
                      "(as turbid as coastal 1C/3C in the green); see the FLAG note in medium.py", stacklevel=2)
    a, b, _ = jerlov_band_iops(name, red_nm)
    return _water_medium(a, b, ambient_lux, alpha_ac)


def omega_petzold(c530: float) -> float:
    """Default green-band single-scattering albedo at c530 (regression on Petzold's 8 stations), uncapped below."""
    return min(OMEGA_PETZOLD_A + OMEGA_PETZOLD_B * math.log(max(c530, 1e-6)), OMEGA_MAX)


def _interp_sequence(c530: float, seq, red_nm=RED_NM):
    """Per-band (a, b, kd) interpolated along a Jerlov sequence at fixed green-band c (linear in log c); above the
    last type the last type's spectral shape is scaled; below the first type the first is used."""
    cg = np.array([sum(jerlov_band_iops(t, red_nm)[i][1] for i in (0, 1)) for t in seq])
    lc = math.log(max(c530, 1e-6))
    lcg = np.log(cg)
    rows = [jerlov_band_iops(t, red_nm) for t in seq]
    if lc <= lcg[0]:
        return rows[0]
    if lc >= lcg[-1]:
        s = c530 / cg[-1]
        return tuple(x * s for x in rows[-1])
    k = int(np.searchsorted(lcg, lc)) - 1
    w = (lc - lcg[k]) / (lcg[k + 1] - lcg[k])
    return tuple(np.exp((1 - w) * np.log(rows[k][i]) + w * np.log(rows[k + 1][i])) for i in range(3))


def _split(a, b, red_nm=RED_NM):
    """(a_w, a_nw >= 0, b) per band: pure-water absorption (Pope & Fry 1997) and the non-water remainder."""
    aw = _band(A_PURE, red_nm)
    return aw, np.maximum(np.asarray(a) - aw, 0.0), np.asarray(b)


def _set_albedo(a, b, omega_g, red_nm=RED_NM):
    """Per-band (a, b) with the same c per band and green albedo omega_g (clipped to a >= a_w, b >= b_w).
    Lower albedo: particle scattering b_p = b - b_w is scaled by s and the removed part becomes absorption (spectrally
    flat particle albedo). Higher albedo: non-water absorption is scaled by t and the removed part becomes scattering."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = a + b
    aw = _band(A_PURE, red_nm)
    bw = np.minimum(_band(B_PURE, red_nm), b)
    om_j = b[1] / c[1]
    om = float(np.clip(omega_g, bw[1] / c[1], 1.0 - aw[1] / c[1]))
    if om <= om_j:
        bp = b - bw
        s = (om * c[1] - bw[1]) / max(bp[1], 1e-12)
        b2 = bw + s * bp
        return c - b2, b2
    anw = np.maximum(a - aw, 0.0)
    t = ((1.0 - om) * c[1] - aw[1]) / max(anw[1], 1e-12)
    a2 = aw + t * anw
    return a2, c - a2


def water_from_c530(c530: float, family: str = "coastal", ambient_lux: float = 0.0, alpha_ac: float = 0.0,
                    omega_g="petzold", red_nm: float = RED_NM) -> Medium:
    """Water with green-band beam attenuation c530 (1/m); band spectral shape of c interpolated between the Jerlov
    types of `family` ('coastal': I-IA-IB-1C...9C, 'oceanic': I...III) that bracket c530 (only the non-water part is
    rescaled to hit c530; pure-water absorption stays fixed). omega_g: green-band single-scattering albedo at that c:
    'petzold' (default, `omega_petzold`), 'jerlov' (the interpolated Solonenko & Mobley albedo) or a number (SWEPT
    0.45-0.85); clipped to a >= a_w and b >= b_w. red_nm: R channel centre (SWEPT 600-650)."""
    seq = COASTAL_SEQUENCE if family == "coastal" else OCEANIC_SEQUENCE
    a, b, _ = _interp_sequence(c530, seq, red_nm)
    aw, anw, b = _split(a, b, red_nm)
    s = max(c530 - aw[1], 0.0) / max(anw[1] + b[1], 1e-9)
    a, b = aw + s * anw, s * b
    if not (isinstance(omega_g, str) and omega_g == "jerlov"):
        om = omega_petzold(c530) if isinstance(omega_g, str) and omega_g == "petzold" else float(omega_g)
        a, b = _set_albedo(a, b, om, red_nm)
    return _water_medium(a, b, ambient_lux, alpha_ac)


def water_kd_from_c530(c530: float, family: str = "coastal", red_nm: float = RED_NM) -> np.ndarray:
    seq = COASTAL_SEQUENCE if family == "coastal" else OCEANIC_SEQUENCE
    return _interp_sequence(c530, seq, red_nm)[2]


def water_petzold(name: str, ambient_lux: float = 0.0, alpha_ac: float = 0.0, red_nm: float = RED_NM) -> Medium:
    """Petzold station: measured c and omega = b / c at 530 nm in the G band; R and B from the coastal Jerlov
    spectral shape of c at the same c530, albedo set as in `water_from_c530(..., omega_g=b/c)`. (W8: the old
    construction scaled the Jerlov non-water absorption spectrum to Petzold's a and over-absorbed blue.)"""
    c, a530, b530 = PETZOLD[name]
    return water_from_c530(c, "coastal", ambient_lux, alpha_ac, omega_g=b530 / c, red_nm=red_nm)


# ------------------------------------------------------------------------- turbidity units and lab scatterers
KAOLIN_C660_PER_NTU = 0.63   # De Robertis et al. 2003, Can. J. Fish. Aquat. Sci. 60:1517, kaolin c(660) = 0.63 NTU
BENTONITE_C660_PER_NTU = 1.44  # same source, bentonite
KAOLIN_OMEGA = 0.95          # SWEPT [0.85, 0.99]: kaolinite is weakly absorbing; no measured omega at this size
PARTICLE_GAMMA = 0.5         # SWEPT [0, 1]: c_p ~ lambda^-gamma (Boss et al. 2001 JGR 106:14129, coastal 0-1)
# tap water background: Pope & Fry 1997 pure-water absorption at band kernel wavelengths (1/m)
# (10 nm table, linear interpolation to the 25 nm grid)
A_PURE = np.array([0.00475, 0.00922, 0.01165, 0.0204, 0.04215, 0.0565, 0.07955, 0.2224, 0.28355,
                   0.340, 0.448, 0.624])     # 650-700: Pope & Fry 1997 table values (jerlov pkg pope1997_aw.csv)
B_PURE = 0.00288 * (TABLE_WL / 500.0) ** -4.32   # pure seawater scattering (Morel 1974 via Mobley 1994)


def ntu_to_c660(ntu, particle: str = "kaolin"):
    """Beam attenuation of the particles at 660 nm (1/m) from formazin-calibrated turbidity (NTU ~ FTU)."""
    k = KAOLIN_C660_PER_NTU if particle == "kaolin" else BENTONITE_C660_PER_NTU
    return k * np.asarray(ntu, float)


def water_from_turbidity(ntu: float, particle: str = "kaolin", omega_p: float = KAOLIN_OMEGA,
                         gamma: float = PARTICLE_GAMMA, ambient_lux: float = 0.0) -> Medium:
    """Tap water + clay suspension (lab tank, e.g. Sorensen et al. 2023 used kaolin and an FTU nephelometer)."""
    cp = float(ntu_to_c660(ntu, particle)) * (TABLE_WL / 660.0) ** (-gamma)
    a = _band(A_PURE + (1.0 - omega_p) * cp)
    b = _band(B_PURE + omega_p * cp)
    return _water_medium(a, b, ambient_lux)


# Narasimhan et al. 2006 (ACM TOG 25(3):1003, Table 1): regular (whole) milk, 15 ml in 23 L: sigma_t R,G,B =
# (1.1874, 1.3296, 1.4602) x 1e-2 /mm, scattering (1.1873, 1.3293, 1.4589) x 1e-2 /mm, g = (0.750, 0.714, 0.681).
MILK_CONC_REF_ML_PER_L = 15.0 / (23.0 - 0.015)
MILK_SIGMA_T = np.array([11.874, 13.296, 14.602]) / MILK_CONC_REF_ML_PER_L     # 1/m per (ml/L)
MILK_SIGMA_S = np.array([11.873, 13.293, 14.589]) / MILK_CONC_REF_ML_PER_L
MILK_G = 0.714


def water_with_milk(ml_per_l: float, ambient_lux: float = 0.0) -> Medium:
    """Fresh water + whole milk (TURBID: 1000 L tank, Codevilla et al. 2015 BMVC Table 1)."""
    bw = _band(B_PURE)
    aw = _band(A_PURE)
    c = MILK_SIGMA_T * ml_per_l + aw + bw
    b = MILK_SIGMA_S * ml_per_l + bw
    m = _water_medium(c - b, b, ambient_lux)
    return m._replace(g=jnp.float32(MILK_G), back_beta=jnp.float32(0.0), back_g2=jnp.float32(0.0))


# ---------------------------------------------------------------------------------------------------- air
# Visibility convention. lumen's visibility V (air(), world MediumField.vis_m, medium_jax.air) is KOSCHMIEDER's
# meteorological range: contrast threshold 2 %, c550 = -ln(0.02) / V = 3.912 / V. Fog-chamber papers (CEREMA: Gruber
# et al. 3DV 2019 §4 "V = -ln(0.05)/beta", Bijelic et al. IV 2018, Jokela et al. 2019) and the WMO quote the
# meteorological optical range MOR: threshold 5 %, c = 3.0 / V_MOR. The same fog therefore has
# V_K = MOR_TO_KOSCHMIEDER x V_MOR = 1.306 V_MOR. Convert every MOR visibility with `vis_koschmieder_from_mor` before
# passing it to lumen (docs/knowledge/CHECK_lidar_fog_stf.md §0, §6).
KOSCHMIEDER = 3.912                              # -ln(0.02)
MOR_COEF = -math.log(0.05)                       # 2.996
MOR_TO_KOSCHMIEDER = KOSCHMIEDER / MOR_COEF      # 1.306


def vis_koschmieder_from_mor(v_mor):
    """Koschmieder visibility (lumen's convention) of a fog quoted as MOR visibility (same extinction)."""
    return v_mor * MOR_TO_KOSCHMIEDER


# kind -> (angstrom, omega, g, back_beta, back_g2, c905/c550, beta_pi/c at 905 nm (1/sr), c_lwir/c550)
AIR_KINDS = {
    # radiation fog r_eff 6 um: Mie (lumen.photometry.mie / lidar.fog_optics_905): kappa 1.024, beta/sigma 0.0495;
    # omega/g drone.yaml; back lobe AIRCAL-F0; LWIR/vis 0.5 (Arnulf 1957, Nebuloni 2005; SWEPT [0.3, 1.0])
    "fog": (0.0, 0.999, 0.85, 0.014, 0.68, 1.024, 0.0495, 0.5),
    # continental haze: Angstrom 1.3 (Angstrom 1929 typical; ASSUMED), omega/g drone.yaml (ASSUMED), lidar ratio
    # S ~ 50 sr (Mueller et al. 2007) -> beta/sigma 0.02; LWIR/vis 0.05 (drone.yaml ir_to_vis_ratio.haze)
    "haze": (1.3, 0.95, 0.70, 0.010, 0.68, (0.905 / 0.55) ** -1.3, 0.02, 0.05),
    # wildfire smoke: Angstrom 1.65 (mid of Reid et al. 2005 bracket 1.0-2.3; SWEPT), omega/g Reid 2005 review,
    # soot Mie beta/sigma 0.0142 (lidar.smoke_backscatter_ratio_905, CC1990 index), LWIR/vis 0.02 (SWEPT .01-.096)
    "smoke": (1.65, 0.90, 0.60, 0.0, 0.0, (0.905 / 0.55) ** -1.65, 0.0142, 0.02),
}
LWIR_CLEAR_FLOOR = 5e-4   # clear-air LWIR water-vapour continuum (drone.yaml sigma_ir.dark; ASSUMED)


def air(visibility_m: float, kind: str = "haze", ambient_lux: float = 0.0) -> Medium:
    """Air from meteorological visibility V (Koschmieder, 2 % contrast threshold) and aerosol kind."""
    ang, om, g, bb, bg2, k905, bpi, klw = AIR_KINDS[kind]
    c550 = KOSCHMIEDER / float(visibility_m)
    c = c550 * (CHANNEL_NM / 550.0) ** (-ang)
    f = jnp.float32
    return Medium(c=jnp.asarray(c, f), omega=jnp.full(3, om, f), g=f(g), back_beta=f(bb), back_g2=f(bg2),
                  c_nir=f(c550 * k905), beta_pi_nir=f(bpi * c550 * k905),
                  c_lwir=f(LWIR_CLEAR_FLOOR + klw * c550), alpha_ac=f(0.0), ambient_lux=f(ambient_lux),
                  is_water=f(0.0))


def clear_air(ambient_lux: float = 0.0) -> Medium:
    return air(20000.0, "haze", ambient_lux)


# ---------------------------------------------------------------------------------------------- ambient light
# Schlyter, "Radiometry and photometry in astronomy", sect. 10 (stjarnhimlen.se/comp/radfaq.html); quarter moon =
# 0.1 x full (sect. 6.3, half-moon ~1/10 of full because of the opposition surge).
AMBIENT_LUX = {
    "overcast_moonless": 1e-4,
    "moonless_clear": 2e-3,      # total starlight + airglow
    "quarter_moon": 0.027,
    "full_moon": 0.267,          # full moon overhead
    "civil_twilight_end": 3.41,  # sun at -6 deg
    "sunset": 759.0,             # sun at 0 deg
    "overcast_day": 1000.0,
}
WATER_SURFACE_T = 0.95   # downwelling transmission through a flat surface for diffuse sky light (Mobley 1994 ~0.93-0.97; ASSUMED)


def photopic_weights() -> np.ndarray:
    """Relative luminous weight of the R, G, B band kernels for a flat (equal-energy) spectrum, with the Gaussian fit
    to CIE V(lambda): V = 1.019 exp(-285.4 (lambda_um - 0.559)^2) (Agrawal et al. 1996 fit)."""
    v = 1.019 * np.exp(-285.4 * (TABLE_WL / 1000.0 - 0.559) ** 2)
    w = BAND_KERNEL @ v
    return w / w.sum()


def ambient_underwater_lux(surface_lux: float, depth_m: float, kd_band) -> float:
    """Ambient illuminance at depth: surface light x surface transmission x exp(-Kd z), luminous-weighted per band.
    The spectral shift to blue-green is lost when collapsed to one lux number (types.Medium.ambient_lux is scalar)."""
    w = photopic_weights()
    return float(surface_lux * WATER_SURFACE_T * np.sum(w * np.exp(-np.asarray(kd_band) * abs(depth_m))))


def with_ambient(m: Medium, lux: float) -> Medium:
    return m._replace(ambient_lux=jnp.float32(lux))
