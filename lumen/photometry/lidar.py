"""Pulsed time-of-flight lidar kernel (H-S1 air; PLAN_HETERO.md §1 "Lidar"; amendment A-S0-1).

Received photons from a Lambertian target at range R (PLAN_HETERO §1):

    N(R) = E_p * eta * rho * A_r * cos(theta) / (pi R^2) * exp(-2 alpha R) * f_fill(R)  +  N_bs(R)  +  N_bg

* Two-way Beer-Lambert with alpha = beam extinction c (narrow receiver FOV; conservative, multiple-scatter gain ignored).
* N_bs: single-scatter backscatter of the medium, beta(pi) integrated along the beam inside the range gate
  [R - c tau_p / 2, R + c tau_p / 2] (n = 1 in air). Only the gate counts (range gating, Jaffe 1990/2001).
* N_bg: ambient background. The kernel has NO ambient-light input: detection compares the background-subtracted target
  return with the threshold, so the result is independent of darkness (PLAN_HETERO: "Lidar does not depend on ambient light").
* Footprint d(R) = d0 + theta_div * R per axis; f_fill = min(1, a/d_h) * min(1, a/d_v)  (= min(1, a^2/d^2) for a round beam).
* Detection (last-return mode, as the Bijelic 2018 fog anchor): the target return must reach the threshold N_th AND exceed
  the medium backscatter in its own gate. With any symmetric noise, P_d = 0.5 where the mean return equals N_th, so the
  largest range satisfying both is r50.
* Confirmation: point density N_pts(R) = (a / (R dtheta_h)) * (a / (R dtheta_v)) * frames; lidar confirms only if
  N_pts >= N_conf = 50 (ASSUMPTION, sensitivity 20/100). Pre-registered primary: the camera does all confirming.

kernel_version="v2" (docs/next/LIDAR_KERNEL_V2.md = the gate's model specification, LIDAR_GATE_V2.md §3.0; v1 stays the
default because other code pins it):
* Gate [R - c tau/2, R], length c tau/2 (lidar-equation effective pulse length); nothing behind an opaque target.
* Near-range overlap O(r) of a parallel-axis biaxial transmitter/receiver (overlap(); O = 1 when no baseline is set).
  It multiplies the target return, every medium integrand and the threshold calibration point.
* Detection: the target is a DISTINCT return iff S >= N_th and S >= M_co (step/contrast criterion, c = 1). Last and Dual:
  reported iff distinct. Strongest: also A_T = S + M_co >= M_pk, the largest above-threshold local maximum of the
  medium-only waveform before the target (ties go to the later return). Blanking r_blank = 1.0 m (manual Rev B p. 10),
  applied AFTER return selection by default (spec.blanking = "post"): a strongest medium return closer than 1 m still
  wins the shot and is then discarded.

Absolute scale (E_p, eta, A_r) cancels once N_th is calibrated (A-S0-1: N_th set so the clear-air r50 = 100 m at a stated
reflectivity), so everything below is in relative units with E_p * eta * A_r = 1.

Medium optics at 905 nm (helpers below, Lorenz-Mie via lumen.photometry.mie, which this module imports and does not change):
* fog: sigma_905 = kappa * 3.912 / V with kappa = Mie sigma(0.905)/sigma(0.55) for the repo's radiation fog (modified gamma,
  alpha 6, r_mode 4 um = r_eff 6 um, as in AIRCAL-F0 / drone.yaml back_lobe.fog); water index at 0.9 um Hale & Querry 1973
  (FOG_LIDAR_SOURCES.md row 1). beta(pi) from the same Mie calculation.
* smoke: sigma_905 = 3.912 / V * (0.905 / 0.55) ** (-angstrom) (Reid 2005 exponent; A-S0-1 bracket 1.0 / 2.3). The soot index
  (A-S0-1 bracket: 1.799-0.570i, 1.799-0.572i, Dalzell 1.57-0.49i) sets beta(pi)/sigma via Mie for a lognormal size
  distribution; no size is chosen: the LARGEST beta(pi)/sigma over a size sweep is used (worst case for the gate test).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KOSCHMIEDER = 3.912
C_LIGHT = 2.998e8

# Water at 0.900 um (Hale & Querry 1973 Table I via refractiveindex.info; FOG_LIDAR_SOURCES.md row 1).
WATER_M_0900 = complex(1.328, 4.86e-7)
# Soot at 0.55 um from the Chang & Charalampopoulos fit (AIR_LIDAR_SOURCES_V2.md row 1a, reference value).
SOOT_M_0550 = complex(1.736, 0.594)
# A-S0-1 soot bracket ends at 905 nm (AIR_LIDAR_SOURCES_V2.md rows 1a/1b). Dalzell is measured at 0.8065 um.
SOOT_ENDS = {"CC1990_k0.570": complex(1.799, 0.570), "CC1990_k0.572": complex(1.799, 0.572),
             "Dalzell_0.8065um": complex(1.57, 0.49)}
ANGSTROM_ENDS = (1.0, 2.3)               # A-S0-1 smoke spectral exponent bracket (Reid 2005 Table 3)
RHO_CAL_ENDS = (0.10, 0.80)              # A-S0-1 threshold reflectivity bracket


@dataclass(frozen=True)
class LidarSpec:
    name: str
    wavelength_um: float
    div_h_rad: float                     # full output divergence, horizontal
    div_v_rad: float
    spot_h_1m_m: float                   # spot size at 1 m (sets d0 = spot(1 m) - div * 1 m)
    spot_v_1m_m: float
    clear_range_m: float                 # range the threshold is calibrated to in clear air
    pulse_ns: float                      # sets the gate width c tau_p
    dtheta_h_rad: float                  # angular sampling for point density
    dtheta_v_rad: float
    n_channels: int
    frame_hz: float
    n_conf: int = 50
    # kernel_version="v2" only (docs/next/LIDAR_KERNEL_V2.md). Default return mode = Rev E Table 10-1 "Default: Strongest";
    # the gate brackets the mode {strongest, last} and passes it explicitly (return_mode=...).
    return_mode: str = "strongest"
    # Minimum range: manual 63-9243 Rev B p. 10 "Points with distances less than one meter should be ignored". The user is
    # told to filter output points, so blanking acts AFTER return selection ("post"); "pre" (receiver arms at r_blank) is
    # kept only as an option for sensitivity rows.
    r_blank_m: float = 1.0
    blanking: str = "post"
    # Biaxial overlap (parallel axes, side-by-side apertures). None = O(r) = 1 everywhere (v1-inherited, UNSOURCED).
    overlap_b_m: float | None = None          # transmit/receive axis separation
    overlap_fov_h_rad: float | None = None    # receiver full field of view (horizontal, the baseline direction)
    overlap_aperture_m: float | None = None   # receiver aperture width; None = transmit exit width d0_h

    @property
    def d0_h(self) -> float:
        return self.spot_h_1m_m - self.div_h_rad * 1.0

    @property
    def d0_v(self) -> float:
        return self.spot_v_1m_m - self.div_v_rad * 1.0

    @property
    def gate_m(self) -> float:
        """v1 gate length c tau (kept for pinned v1 behaviour; v2 uses gate_length(spec, "v2") = c tau / 2)."""
        return C_LIGHT * self.pulse_ns * 1e-9


# Velodyne VLP-16. Divergence and spot: manual 63-9243 Rev E, App. F Tables F-1/F-2 (AIR_LIDAR_SOURCES_V2.md row 3a).
# 903 nm and 100 m: A-S0-1 / datasheet 63-9229 (row 7). Angular sampling (2.0 deg vertical over 16 channels, 0.2 deg azimuth
# at 10 Hz) and the 6 ns pulse are ASSUMPTIONS here (datasheet-typical, not re-viewed on this pass); the pulse enters only
# the gated-backscatter test, the sampling only point density (not the A-S0-1 validation).
VLP16 = LidarSpec(name="Velodyne VLP-16", wavelength_um=0.903, div_h_rad=3.0e-3, div_v_rad=1.5e-3,
                  spot_h_1m_m=15.4e-3, spot_v_1m_m=11.0e-3, clear_range_m=100.0, pulse_ns=6.0,
                  dtheta_h_rad=math.radians(0.2), dtheta_v_rad=math.radians(2.0), n_channels=16, frame_hz=10.0)


# ---------------------------------------------------------------- geometry
def footprint(R, spec: LidarSpec = VLP16):
    """Beam footprint (d_h, d_v) in m at range R: d(R) = d0 + theta_div * R."""
    R = np.asarray(R, float)
    return spec.d0_h + spec.div_h_rad * R, spec.d0_v + spec.div_v_rad * R


def fill_fraction(R, a_m, spec: LidarSpec = VLP16):
    """Fraction of the beam on a target of size a: min(1, a/d_h) * min(1, a/d_v). a_m=None means an extended target (1)."""
    if a_m is None:
        return np.ones_like(np.asarray(R, float))
    dh, dv = footprint(R, spec)
    return np.minimum(1.0, a_m / dh) * np.minimum(1.0, a_m / dv)


# ---------------------------------------------------------------- photon budget (relative units, E_p eta A_r = 1)
def target_return(R, rho, alpha, a_m=None, cos_theta=1.0, spec: LidarSpec = VLP16):
    """Mean target photons rho cos(theta) / (pi R^2) exp(-2 alpha R) f_fill(R)."""
    R = np.asarray(R, float)
    return rho * cos_theta / (math.pi * R * R) * np.exp(-2.0 * alpha * R) * fill_fraction(R, a_m, spec)


# ---------------------------------------------------------------- range gate
R_NEAR_CLIP = 0.05      # v1 lower clip of every backscatter integral (full overlap assumed); kept in v2, UNSOURCED (lever 3)
KERNEL_VERSIONS = ("v1", "v2")
RETURN_MODES = ("strongest", "last", "dual")
DUAL_MIN_SEPARATION_M = 1.0   # manual 63-9243 Rev E §6.2.3 p. 33: both returns recorded only if separation >= 1 m
BLANKING_MODES = ("post", "pre")


def overlap(r, spec: LidarSpec = VLP16):
    """Geometric overlap O(r) in [0, 1] of a parallel-axis biaxial lidar (kernel v2 only). Transmit beam width
    w_t = d0_h + div_h r centred at 0; receiver field width w_r = d_r + fov r centred at the baseline b; O is the fraction
    of w_t inside the receiver field (horizontal, the baseline direction; the vertical field is taken to contain the
    beam). No baseline set -> O = 1."""
    r = np.asarray(r, float)
    if spec.overlap_b_m is None:
        return np.ones_like(r)
    d_r = spec.d0_h if spec.overlap_aperture_m is None else spec.overlap_aperture_m
    wt = spec.d0_h + spec.div_h_rad * r
    wr = d_r + spec.overlap_fov_h_rad * r
    lo = np.maximum(-0.5 * wt, spec.overlap_b_m - 0.5 * wr)
    hi = np.minimum(0.5 * wt, spec.overlap_b_m + 0.5 * wr)
    return np.clip(hi - lo, 0.0, None) / wt


def _check_version(kernel_version):
    if kernel_version not in KERNEL_VERSIONS:
        raise ValueError(f"kernel_version must be one of {KERNEL_VERSIONS}, got {kernel_version!r}")


def gate_length(spec: LidarSpec = VLP16, kernel_version: str = "v1") -> float:
    """Length of the volume whose backscatter arrives together with the target leading edge.
    v1: c tau (legacy).  v2: c tau / 2, the effective pulse length of the lidar equation (Wandinger 2005, Eqs. 1.1-1.2,
    K = P0 (c tau / 2) A eta)."""
    _check_version(kernel_version)
    full = C_LIGHT * spec.pulse_ns * 1e-9
    return full if kernel_version == "v1" else 0.5 * full


def gate_bounds(R, spec: LidarSpec = VLP16, kernel_version: str = "v1"):
    """(lo, hi) of the backscatter gate for a target at range R (lo clipped at R_NEAR_CLIP).
    v1: [R - c tau/2, R + c tau/2] (centred).  v2: [R - c tau/2, R] (pulse-overlap volume in front of the target leading
    edge; a rectangular pulse sent over [0, tau] is received at t = 2R/c from scatterers with 2r/c <= t <= 2r/c + tau,
    i.e. r in [R - c tau/2, R]; nothing behind an opaque beam-filling target contributes)."""
    _check_version(kernel_version)
    R = np.atleast_1d(np.asarray(R, float))
    if kernel_version == "v1":
        half = 0.5 * spec.gate_m
        return np.maximum(R - half, R_NEAR_CLIP), R + half
    return np.maximum(R - gate_length(spec, "v2"), R_NEAR_CLIP), R


def _ln_window_integral(lo, hi, alpha, n: int = 257, ov=None):
    """ln int_lo^hi O(r) exp(-2 alpha (r - hi)) / r^2 dr (relative to the upper end, so no underflow); Simpson in u = ln r.
    ov: overlap callable (None = 1). lo >= hi, or zero overlap over the window, gives -inf."""
    lo = np.atleast_1d(np.asarray(lo, float))
    hi = np.atleast_1d(np.asarray(hi, float))
    lo, hi = np.broadcast_arrays(lo, hi)
    out = np.full(lo.shape, -np.inf)
    ok = hi > lo
    if ok.any():
        n = n if n % 2 else n + 1
        t = np.linspace(0.0, 1.0, n)
        ul, uh = np.log(lo[ok]), np.log(hi[ok])
        u = ul[:, None] + (uh - ul)[:, None] * t[None, :]
        r = np.exp(u)
        f = np.exp(-2.0 * alpha * (r - hi[ok][:, None]) - u)       # (1/r^2) dr = e^{-u} du
        if ov is not None:
            f = f * ov(r)
        w = np.ones(n); w[1:-1:2] = 4.0; w[2:-1:2] = 2.0
        with np.errstate(divide="ignore"):
            out[ok] = np.log((uh - ul) / (3.0 * (n - 1)) * (f * w).sum(axis=1))
    return out


def _ov(spec: LidarSpec):
    return None if spec.overlap_b_m is None else (lambda r: overlap(r, spec))


def ln_medium_wave_v2(r, alpha, beta_pi, spec: LidarSpec = VLP16):
    """ln M(r), M(r) = beta int_{max(r - c tau/2, clip)}^{r} O(r') exp(-2 alpha r') / r'^2 dr': the medium-only waveform
    at range-time r (homogeneous medium from the sensor). M(R) is also the co-gated medium at a target at R."""
    lo, hi = gate_bounds(r, spec, "v2")
    return math.log(beta_pi) - 2.0 * alpha * hi + _ln_window_integral(lo, hi, alpha, ov=_ov(spec))


def ln_gated_backscatter_v2(R, alpha, beta_pi, spec: LidarSpec = VLP16):
    """ln of the v2 co-gate medium return M(R) = beta int_{R - c tau/2}^{R} O(r) exp(-2 alpha r)/r^2 dr (log domain)."""
    return ln_medium_wave_v2(R, alpha, beta_pi, spec)


PEAK_GRID_N = 600


def ln_medium_peak_v2(R, alpha, beta_pi, spec: LidarSpec = VLP16, n_th=None):
    """ln M_pk(R): the largest local maximum of the medium-only waveform M(r) at r < R (a separate medium return that
    competes with the target under Strongest); only maxima with M >= n_th count when n_th is given. -inf if none.
    A monotonically rising M up to R is the target's own rising flank, not a separate return.
    Searched range: blanking "post" (spec default) -> every r in (clip, R), since selection happens before the 1 m
    filter; "pre" -> r in [r_blank, R) and the first armed sample is a return if M falls after it.
    Numeric: log grid of PEAK_GRID_N points from the clip to max(R)."""
    if spec.blanking not in BLANKING_MODES:
        raise ValueError(f"blanking must be one of {BLANKING_MODES}")
    R = np.atleast_1d(np.asarray(R, float))
    start = R_NEAR_CLIP * 1.0001 if spec.blanking == "post" else max(spec.r_blank_m, R_NEAR_CLIP * 1.0001)
    out = np.full(R.shape, -np.inf)
    if R.max() <= start:
        return out
    r = np.geomspace(start, R.max(), PEAK_GRID_N)
    lm = ln_medium_wave_v2(r, alpha, beta_pi, spec)
    loc = np.zeros(r.size, bool)
    loc[1:-1] = (lm[1:-1] >= lm[:-2]) & (lm[1:-1] > lm[2:])
    loc[0] = lm[0] > lm[1]
    if n_th is not None:
        loc &= lm >= math.log(n_th)
    idx = np.nonzero(loc)[0]
    rp, lp = r[idx].copy(), lm[idx].copy()
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    f = lambda x: float(ln_medium_wave_v2(x, alpha, beta_pi, spec)[0])
    for k, i in enumerate(idx):                     # refine each interior grid maximum (golden section, 40 steps)
        if i == 0:
            continue
        lo, hi = r[i - 1], r[min(i + 1, r.size - 1)]
        x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
        f1, f2 = f(x1), f(x2)
        for _ in range(40):
            if f1 >= f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - gr * (hi - lo); f1 = f(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + gr * (hi - lo); f2 = f(x2)
        xm = 0.5 * (lo + hi)
        fm = f(xm)
        if fm > lp[k]:
            rp[k], lp[k] = xm, fm
    for i, Ri in enumerate(R):
        sel = rp < Ri
        if sel.any():
            out[i] = lp[sel].max()
    return out


# ---------------------------------------------------------------- return-mode logic (VLP-16 manual 63-9243 Rev E §6.2)
def returns_from_waveform(r, p, n_th, r_blank=0.0):
    """Returns (range, peak) in a sampled waveform p(r): each local maximum with p >= n_th is one return; its range is the
    start of its rising flank (or the first unblanked sample). Samples with r < r_blank are not seen (blanking).
    UNSOURCED: the VLP-16 manual does not document its pulse detector; peak-per-return is this kernel's assumption."""
    r = np.asarray(r, float); p = np.asarray(p, float)
    keep = r >= r_blank
    r, p = r[keep], p[keep]
    out = []
    for i in range(r.size):
        rising = i == 0 or p[i] > p[i - 1]
        peak = i == r.size - 1 or p[i] >= p[i + 1]
        if p[i] >= n_th and rising and peak:
            j = i
            while j > 0 and p[j - 1] >= n_th and (j - 1 == 0 or p[j - 1] > p[j - 2]):
                j -= 1                                       # back to the first rising, above-threshold sample
            out.append((float(r[j]), float(p[i])))
    return out


def select_returns(returns, mode: str = "strongest"):
    """Reported ranges for one laser shot, manual 63-9243 Rev E §6.2.1-6.2.3 (pp. 32-33), §9.3 p. 57, Table 10-1 p. 70.
    strongest: [range of the largest peak]; last: [farthest return]; dual: [last, strongest] or, if the strongest is
    also the last, [last, second strongest]; one return -> both identical; returns closer than 1 m are not both recorded
    (§6.2.3; which one is kept is UNSOURCED: the last is kept). No return -> [] (the sensor reports distance 0)."""
    if mode not in RETURN_MODES:
        raise ValueError(f"mode must be one of {RETURN_MODES}")
    if not returns:
        return []
    by_range = sorted(returns, key=lambda x: x[0])
    last = by_range[-1]
    strongest = max(returns, key=lambda x: (x[1], x[0]))   # ties: the later return (one rule with the v2 margin), UNSOURCED
    if mode == "strongest":
        return [strongest[0]]
    if mode == "last":
        return [last[0]]
    if strongest is last or strongest == last:
        rest = [x for x in returns if x is not last]
        if not rest:
            return [last[0], last[0]]
        other = max(rest, key=lambda x: x[1])
    else:
        other = strongest
    if abs(other[0] - last[0]) < DUAL_MIN_SEPARATION_M:
        return [last[0], last[0]]
    return [last[0], other[0]]


def _gate_grid(R, spec: LidarSpec, n: int):
    R = np.atleast_1d(np.asarray(R, float))
    half = 0.5 * spec.gate_m
    t = np.linspace(0.0, 1.0, n)
    lo = np.maximum(R - half, 0.05)
    return R, lo[:, None] + (R + half - lo)[:, None] * t[None, :]


def gated_backscatter(R, alpha, beta_pi, spec: LidarSpec = VLP16, n: int = 65, kernel_version: str = "v1"):
    """Single-scatter medium return inside the gate: int beta(pi) exp(-2 alpha r) / r^2 dr.
    v1 gate [R - c tau/2, R + c tau/2]; v2 gate [R - c tau/2, R] (see gate_bounds).
    The beam is assumed inside the receiver FOV (full overlap): conservative (more backscatter)."""
    _check_version(kernel_version)
    if kernel_version == "v2":
        if beta_pi <= 0.0:
            return np.zeros_like(np.atleast_1d(np.asarray(R, float)))
        return np.exp(ln_gated_backscatter_v2(R, alpha, beta_pi, spec))
    R, r = _gate_grid(R, spec, n)
    return beta_pi * np.trapezoid(np.exp(-2.0 * alpha * r) / (r * r), r, axis=1)


def _gate_log_corr(R, alpha, spec: LidarSpec = VLP16, n: int = 65):
    """ln[ int exp(-2 alpha (r - R)) / r^2 dr / int 1 / r^2 dr ] over the gate: the attenuation inside the gate relative
    to the gate centre, so the log of the gated backscatter is computed without underflow."""
    R, r = _gate_grid(R, spec, n)
    num = np.trapezoid(np.exp(-2.0 * alpha * (r - R[:, None])) / (r * r), r, axis=1)
    return np.log(num / np.trapezoid(1.0 / (r * r), r, axis=1))


def received_photons(R, rho, alpha, beta_pi=0.0, a_m=None, n_bg=0.0, spec: LidarSpec = VLP16, kernel_version: str = "v1"):
    """Total N(R) of PLAN_HETERO §1: target + gated backscatter + background (v2: target times O(R))."""
    s = target_return(R, rho, alpha, a_m, spec=spec)
    if kernel_version == "v2":
        s = s * overlap(R, spec)
    return s + gated_backscatter(R, alpha, beta_pi, spec, kernel_version=kernel_version) + n_bg


def calibrate_threshold(rho_cal, alpha_clear=0.0, spec: LidarSpec = VLP16, kernel_version: str = "v1"):
    """N_th such that an extended target of reflectivity rho_cal is at r50 = spec.clear_range_m in clear air.
    Set ONCE per bracket end and then frozen (A-S0-1). v2 includes the overlap at the calibration range."""
    _check_version(kernel_version)
    n = float(target_return(spec.clear_range_m, rho_cal, alpha_clear, None, spec=spec))
    if kernel_version == "v2":
        n *= float(overlap(spec.clear_range_m, spec))
    return n


def _detection_margin_v2(R, ln_s, alpha, n_th, beta_pi, spec: LidarSpec, return_mode):
    """v2 rule = the gate's model specification (docs/next/LIDAR_KERNEL_V2.md, LIDAR_GATE_V2.md §3.0).
    S = target return (with O(R)); M_co = M(R) co-gated medium; A_T = S + M_co; M_pk = ln_medium_peak_v2(..., n_th).
    distinct target return: S >= N_th and S >= M_co  ->  m_d = min(ln S/N_th, ln S/M_co)   (step/contrast criterion)
    last / dual: reported iff distinct (an opaque target is the last return; dual reports the last) -> margin m_d.
    strongest:   also A_T >= M_pk (ties to the later return, i.e. the target)  ->  min(m_d, ln A_T/M_pk).
                 With blanking "post" M_pk includes medium returns closer than r_blank: they win the shot and are then
                 discarded, so the target is lost either way.
    Blanking: R < r_blank -> not reported (margin min(m, ln(R/r_blank)) < 0)."""
    mode = return_mode or spec.return_mode
    if mode not in RETURN_MODES:
        raise ValueError(f"return_mode must be one of {RETURN_MODES}")
    m = ln_s - math.log(n_th)
    if beta_pi > 0.0:
        with np.errstate(invalid="ignore"):          # -inf - -inf (zero overlap on target and gate) -> handled below
            ln_co = ln_gated_backscatter_v2(R, alpha, beta_pi, spec)
            m = np.minimum(m, ln_s - ln_co)
            if mode == "strongest":
                ln_a = np.logaddexp(ln_s, ln_co)
                m = np.minimum(m, ln_a - ln_medium_peak_v2(R, alpha, beta_pi, spec, n_th=n_th))
    m = np.where(np.isneginf(ln_s), -np.inf, m)       # no target light (O(R) = 0): never reported
    blank = R < spec.r_blank_m
    return np.where(blank, np.minimum(m, np.log(R / spec.r_blank_m)), m)


def detection_margin(R, rho, alpha, n_th, beta_pi=0.0, a_m=None, spec: LidarSpec = VLP16, kernel_version: str = "v1",
                     return_mode=None):
    """log-margin of detection; >= 0 means detected at P_d >= 0.5.
    v1 (default, pinned): last-return rule min(ln S/N_th, ln S/N_bs_gate) with the centred c tau gate.
    v2: model specification of LIDAR_GATE_V2 §3.0 (_detection_margin_v2); return_mode None = spec.return_mode."""
    _check_version(kernel_version)
    R = np.atleast_1d(np.asarray(R, float))
    ln_s = (math.log(rho) - math.log(math.pi) - 2.0 * np.log(R) - 2.0 * alpha * R
            + np.log(fill_fraction(R, a_m, spec)))      # log domain: no underflow at long range / dense media
    if kernel_version == "v2":
        with np.errstate(divide="ignore"):
            ln_s = ln_s + np.log(overlap(R, spec))
        return _detection_margin_v2(R, ln_s, alpha, n_th, beta_pi, spec, return_mode)
    m = ln_s - math.log(n_th)
    if beta_pi > 0.0:
        ln_b = np.log(gated_backscatter(R, 0.0, beta_pi, spec)) - 2.0 * alpha * R   # + _gate_log_corr = ln N_bs_gate
        m = np.minimum(m, ln_s - ln_b - _gate_log_corr(R, alpha, spec))
    return m


def r50(rho, alpha, n_th, beta_pi=0.0, a_m=None, spec: LidarSpec = VLP16, r_min=0.5, r_max=400.0,
        kernel_version: str = "v1", return_mode=None):
    """Largest range with detection margin >= 0 (0.0 if none in [r_min, r_max]). Grid scan then bisection."""
    kw = dict(kernel_version=kernel_version, return_mode=return_mode)
    grid = np.geomspace(r_min, r_max, 400)
    m = detection_margin(grid, rho, alpha, n_th, beta_pi, a_m, spec, **kw)
    ok = np.nonzero(m >= 0.0)[0]
    if ok.size == 0:
        return 0.0
    i = ok[-1]
    if i == grid.size - 1:
        return float(r_max)
    lo, hi = grid[i], grid[i + 1]
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if detection_margin(mid, rho, alpha, n_th, beta_pi, a_m, spec, **kw)[0] >= 0.0:
            lo = mid
        else:
            hi = mid
    return float(lo)


# ---------------------------------------------------------------- confirmation
def point_density(R, a_m, frames=None, spec: LidarSpec = VLP16):
    """N_pts(R) = (a / (R dtheta_h)) (a / (R dtheta_v)) * frames; rows capped at the channel count. frames defaults to
    one second of frames."""
    R = np.asarray(R, float)
    frames = spec.frame_hz if frames is None else frames
    cols = a_m / (R * spec.dtheta_h_rad)
    rows = np.minimum(a_m / (R * spec.dtheta_v_rad), spec.n_channels)
    return cols * rows * frames


def confirms(R, a_m, frames=None, n_conf=None, spec: LidarSpec = VLP16):
    """Lidar confirms only if N_pts >= N_conf (default spec.n_conf = 50)."""
    n_conf = spec.n_conf if n_conf is None else n_conf
    return point_density(R, a_m, frames, spec) >= n_conf


# ---------------------------------------------------------------- medium optics at 905 nm
def sigma_from_visibility(V_m):
    return KOSCHMIEDER / float(V_m)


def fog_optics_905(r_mode_um=4.0, gamma_alpha=6.0, lam_um=0.905):
    """(kappa = sigma_ext(905)/sigma_ext(550), beta(pi)/sigma_ext at 905 nm [1/sr]) for the repo's radiation fog."""
    from lumen.photometry import mie
    r, w = mie.gamma_radii(r_mode_um, gamma_alpha)
    c9, om9, _, _, p9 = mie.poly_optics(r, w, lam_um, WATER_M_0900, theta_deg=[180.0])
    c5, _, _, _, _ = mie.poly_optics(r, w, 0.55, mie.WATER_M[0.55], theta_deg=[180.0])
    return float(c9 / c5), float(om9 * p9[0])


def lognormal_radii(r_g_um, sigma_g, n=48):
    """Number-weighted lognormal grid (median radius r_g, geometric std sigma_g), +-3 ln(sigma_g)."""
    s = math.log(sigma_g)
    lr = np.linspace(math.log(r_g_um) - 3 * s, math.log(r_g_um) + 3 * s, n)
    w = np.exp(-0.5 * ((lr - math.log(r_g_um)) / s) ** 2)
    return np.exp(lr), w / w.sum()


SOOT_SIZE_SWEEP = {"r_g_um": (0.02, 0.05, 0.1, 0.2, 0.4), "sigma_g": (1.4, 1.8, 2.2)}


def smoke_backscatter_ratio_905(m_soot: complex, lam_um=0.905, sweep=None):
    """Worst case (largest) beta(pi)/sigma_ext [1/sr] at 905 nm over the soot size sweep, and the per-size table."""
    from lumen.photometry import mie
    sweep = SOOT_SIZE_SWEEP if sweep is None else sweep
    rows = []
    for rg in sweep["r_g_um"]:
        for sg in sweep["sigma_g"]:
            r, w = lognormal_radii(rg, sg)
            _, om, _, _, p = mie.poly_optics(r, w, lam_um, m_soot, theta_deg=[180.0])
            rows.append({"r_g_um": rg, "sigma_g": sg, "omega": float(om), "beta_over_sigma": float(om * p[0])})
    return max(x["beta_over_sigma"] for x in rows), rows


def smoke_sigma_905(V_m, angstrom, lam_um=0.905):
    return sigma_from_visibility(V_m) * (lam_um / 0.55) ** (-angstrom)
