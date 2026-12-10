"""Graded identity-evidence observation model (S-VOI, OP-76 / D0141).

A look at a contact (target or decoy) returns a graded score s ~ N(+d'/2, 1) for a target and N(-d'/2, 1) for a
decoy. The log-likelihood ratio is llr = d' * s. d' depends on modality, range, contrast and dwell, as follows.

* Camera / thermal (human-observer cycle criteria, chance-corrected):
    N = a * f_px / (2 r)                      cycles across the critical dimension a (pixels / 2)
    V = 2.7 * N * sqrt(C / C_ref)             TTP cycles; 2.7 = Hixson V50 ~ 2.7 N50 (SAND2015-6368 p.26);
                                              sqrt(C/CTF) form of the TTP integrand (same, p.25 eq.11);
                                              C_ref is UNSOURCED (default 1)
    P_inf = (V/V50)^b / (1 + (V/V50)^b), b = 1.51 + 0.24 V/V50          (same, p.25 eq.13)
    P(t) = P_inf * (1 - exp(-t / tau))                                    (same, p.11 eq.1); tau UNSOURCED
    P_meas = P_c + (1 - P_c) P, P_c = 1/2 (target vs decoy);  d' = 2 Phi^-1(P_meas)  (unbiased yes/no)
  V50 defaults (NV-IPM): detection 2.0, recognition 7.5, identification 13.0 (SPIE 'Performance prediction from EO
  system measurements', p.9 Fig. 9). Johnson N50 and TTPF are kept for reference (SAND2015-6368 p.9 Table 1,
  p.11 eqs. 2-3).
* Thermal contrast: C = min(1, SNR / snr_full), SNR = dT * exp(-sigma_lwir * r) / NETD; snr_full UNSOURCED.
* Sonar (survey ATR on pre-screened alarms, i.e. targets vs mine-like clutter):
    d' = sqrt(2) Phi^-1(AUC), equal-variance binormal; AUC 0.984 (all trials), 0.946-0.995 per trial
    (Gerg & Williams 2018, Proc. IOA 40(2), p.6 Table 3, MUSCLE SAS, magnitude CNN). Outside the 40-140 m
    imaging band, d' = 0 (Williams ICRA 2010 Fig. 2, P_d = 0 there). Range dependence inside the band is
    UNSOURCED for classification; the optional 'pd_ratio' scale uses the Fig. 2 detection curve as a proxy.
* Multiple views: equicorrelated scores with correlation rho. Combined LLR = d' sum(s) / (1 + (n-1) rho).
  rho = 1 reproduces the 'max of any single view' convention (Williams ICRA 2010 Sec. II-D); rho = 0 is
  independent views. Real rho is UNSOURCED.

Pure functions only; no global state. Randomness comes in via a numpy Generator or explicit uniforms/normals.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

_ND = NormalDist()

# NV-IPM default V50 (TTP cycles) and Johnson N50 (cycles)
V50 = {"detect": 2.0, "recognize": 7.5, "identify": 13.0}
N50_JOHNSON = {"detect": 1.0, "orient": 1.4, "recognize": 4.0, "identify": 6.4}
HIXSON_V_PER_N = 2.7

# Williams ICRA 2010 Fig. 2: P_d per 20 m bin from 40 to 140 m (read off the figure)
SAS_PD_BINS_M = (40.0, 60.0, 80.0, 100.0, 120.0, 140.0)
SAS_PD = {
    "flat_sand": (0.81, 0.98, 0.88, 0.87, 0.78),
    "flat_mud": (0.77, 0.91, 0.80, 0.90, 0.64),
    "sand_ripples": (0.69, 0.55, 0.65, 0.39, 0.21),
}
SAS_AUC = {"all": 0.984, "min_trial": 0.946, "max_trial": 0.995}

P_CLIP = 1e-6


def phi_inv(p: float) -> float:
    return _ND.inv_cdf(min(max(p, P_CLIP), 1.0 - P_CLIP))


def johnson_cycles(a_m: float, r_m: float, f_px: float) -> float:
    """Resolvable cycles across critical dimension a at range r for a sampled imager with focal length f_px."""
    if r_m <= 0:
        raise ValueError("range must be positive")
    return a_m * f_px / (2.0 * r_m)


def ttpf_johnson(n: float, n50: float) -> float:
    """Johnson-criteria TTPF (SAND2015-6368 p.11 eqs. 2-3)."""
    if n <= 0:
        return 0.0
    x = n / n50
    e = 2.7 + 0.7 * x
    return x ** e / (1.0 + x ** e)


def ttp_cycles(n: float, contrast: float, c_ref: float = 1.0) -> float:
    """TTP V from Johnson cycles N and apparent contrast (flat-CTF reduction of the TTP integral)."""
    if n <= 0 or contrast <= 0:
        return 0.0
    return HIXSON_V_PER_N * n * math.sqrt(contrast / c_ref)


def ttp_prob(v: float, v50: float) -> float:
    """TTP target transfer probability function (SAND2015-6368 p.25 eq.13); chance-corrected P_inf."""
    if v <= 0:
        return 0.0
    x = v / v50
    b = 1.51 + 0.24 * x
    return x ** b / (1.0 + x ** b)


def time_limited(p_inf: float, t_dwell: float, tau: float) -> float:
    """P(t) = P_inf (1 - exp(-t/tau)) (SAND2015-6368 p.11 eq.1)."""
    if t_dwell <= 0:
        return 0.0
    return p_inf * (1.0 - math.exp(-t_dwell / tau))


def dprime_from_pid(p_corr: float, n_alt: int = 2) -> float:
    """d' of an unbiased yes/no observer whose chance-corrected success probability is p_corr."""
    pc = 1.0 / n_alt
    p_meas = pc + (1.0 - pc) * min(max(p_corr, 0.0), 1.0)
    return max(0.0, 2.0 * phi_inv(p_meas))


def dprime_from_auc(auc: float) -> float:
    """Equal-variance binormal d' from ROC AUC."""
    return max(0.0, math.sqrt(2.0) * phi_inv(auc))


def camera_dprime(r_m: float, contrast: float, t_dwell: float, *, a_m: float = 0.75, f_px: float = 1116.0,
                  v50: float = V50["identify"], tau: float = 1.0, c_ref: float = 1.0) -> float:
    n = johnson_cycles(a_m, r_m, f_px)
    p = time_limited(ttp_prob(ttp_cycles(n, contrast, c_ref), v50), t_dwell, tau)
    return dprime_from_pid(p)


def thermal_contrast(r_m: float, *, dT_K: float = 8.0, netd_K: float = 0.050, sigma_lwir_per_m: float = 0.0,
                     snr_full: float = 10.0) -> float:
    snr = dT_K * math.exp(-sigma_lwir_per_m * r_m) / netd_K
    return min(1.0, snr / snr_full)


def thermal_dprime(r_m: float, t_dwell: float, *, a_m: float = 0.75, f_px: float = 1116.0,
                   v50: float = V50["identify"], tau: float = 1.0, dT_K: float = 8.0, netd_K: float = 0.050,
                   sigma_lwir_per_m: float = 0.0, snr_full: float = 10.0) -> float:
    """Boson 640 32 deg defaults: f_px = 320 / tan(16 deg) = 1116 (THERMAL_SOURCES.md); NETD 50 mK (pro grade)."""
    c = thermal_contrast(r_m, dT_K=dT_K, netd_K=netd_K, sigma_lwir_per_m=sigma_lwir_per_m, snr_full=snr_full)
    return camera_dprime(r_m, c, t_dwell, a_m=a_m, f_px=f_px, v50=v50, tau=tau)


def sas_pd(r_m: float, seabed: str = "flat_sand") -> float:
    if r_m < SAS_PD_BINS_M[0] or r_m >= SAS_PD_BINS_M[-1]:
        return 0.0
    i = int((r_m - SAS_PD_BINS_M[0]) // 20.0)
    return SAS_PD[seabed][i]


def sonar_dprime(r_m: float, *, auc: float = SAS_AUC["all"], seabed: str = "flat_sand",
                 range_scale: str = "flat", sas_band: bool = True) -> float:
    """Survey-ATR d' for a pre-screened alarm (target vs mine-like clutter) at slant/ground range r.
    sas_band=False drops the MUSCLE 40-140 m imaging band (for sensors whose own P_d(r) already gates cues)."""
    pd = sas_pd(r_m, seabed) if sas_band else max(SAS_PD[seabed])
    if pd == 0.0:
        return 0.0
    d = dprime_from_auc(auc)
    if range_scale == "pd_ratio":
        d *= pd / max(SAS_PD[seabed])
    elif range_scale != "flat":
        raise ValueError("range_scale must be 'flat' or 'pd_ratio'")
    return d


def score_from_normal(dprime: float, is_target, z):
    """Graded score from a standard-normal draw z (vectorised)."""
    sign = np.where(np.asarray(is_target, bool), 0.5, -0.5)
    return sign * dprime + np.asarray(z, float)


def sample_score(dprime: float, is_target, rng: np.random.Generator, size=None):
    return score_from_normal(dprime, is_target, rng.standard_normal(size))


def llr(score, dprime: float):
    return dprime * np.asarray(score, float)


def combine_views_llr(scores, dprime: float, rho: float = 0.0) -> float:
    """LLR of n equicorrelated equal-d' views (rho in [0, 1])."""
    s = np.asarray(scores, float)
    n = s.shape[-1]
    return dprime * s.sum(-1) / (1.0 + (n - 1) * rho)


def correlated_view(z_prev, rho: float, e):
    """Next view's noise given the first view's noise z_prev and a fresh normal e (equicorrelation rho)."""
    return rho * np.asarray(z_prev, float) + math.sqrt(max(0.0, 1.0 - rho * rho)) * np.asarray(e, float)


def posterior(prior: float, total_llr):
    lo = math.log(prior / (1.0 - prior)) + np.asarray(total_llr, float)
    return 1.0 / (1.0 + np.exp(-lo))


def look(modality: str, is_target: bool, r_m: float, rng: np.random.Generator, *, contrast: float = 1.0,
         t_dwell: float = 1.0, params: dict | None = None):
    """One graded look. Returns (score, llr, dprime)."""
    p = dict(params or {})
    if modality == "camera":
        d = camera_dprime(r_m, contrast, t_dwell, **p)
    elif modality == "thermal":
        d = thermal_dprime(r_m, t_dwell, **p)
    elif modality == "sonar":
        d = sonar_dprime(r_m, **p)
    else:
        raise ValueError(f"unknown modality {modality!r}")
    s = float(sample_score(d, is_target, rng))
    return s, d * s, d


def env_identity_rng(seed: int, tstep: int, robot: int, key: int) -> np.random.Generator:
    """Dedicated stream for the env hook, so turning the hook on never shifts any other draw."""
    return np.random.default_rng([0x1D_E4_7, int(seed) & 0xFFFFFFFF, int(tstep), int(robot), int(key) & 0xFFFFFFFF])
