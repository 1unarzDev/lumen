r"""T12 -- detect -> confirm two-stage team search (closed-form predictors for H12 / H6).

STATUS SUMMARY
--------------
* known   : single-searcher detect/investigate with Poisson false targets (Stone & Stanshine, SIAM J. Appl.
            Math. 20:241, 1971; Stone, Stanshine & Persinger, SIAM J. Appl. Math. 23:6, 1972; Dobbie, Oper.
            Res. 21(4):907, 1973): optimal plans split effort between broad search and contact investigation
            and investigate contacts immediately. Koopman sweep width / random-search law (Koopman 1946;
            Washburn, *Search and Detection*). MCM detect-classify-identify with separate survey and RI
            vehicles (doctrine; Sariel et al. IEEE RAM 2008). TSP length through N uniform points
            L ~ beta sqrt(N A), beta ~ 0.7124 (Beardwood-Halton-Hammersley 1959); dynamic travelling repairman
            (Bertsimas & van Ryzin, Oper. Res. 39:601, 1991; 41:60, 1993) for confirmers serving cues that
            arrive over time.
* derived : (D1) the equal-$ fluid optimum for a TWO-TYPE TEAM (detector type S, confirmer type C, combo SC),
            with the closed-form optimal confirmer:detector ratio Lambda, the route-selection inequality
            (kappa + Lambda < omega), the two-phase (MCM) vs pipelined bound (<= 2x), the Rayleigh local
            re-acquisition time, and the turbidity break sigma_break. Elementary (linear "work" accounting +
            BHH + one Rayleigh integral) but not found stated in the literature for team composition; claim it
            as a modelling result, not as deep mathematics. Checked by the event-driven MC in t12_mc.py.

MODEL
-----
Area A (side L), K targets uniform, clutter objects Poisson with density lambda_c; a detector pass turns a
clutter object into a false cue with probability p_fa, so the false-cue density is lambda_fa = lambda_c p_fa.
Detector ("S", e.g. sonar AUV, thermal drone): cookie-cutter sweep width W_S, speed v, cue position error
isotropic Gaussian with per-axis std eps. Confirmer ("C", camera + light): must bring the target inside its
confirmation range r_C(sigma); detection inside r_C confirms a target and rejects clutter. Combo ("SC") carries
both. Costs c_S, c_C, c_SC; budget B:  c_S n_S + c_C n_C (+ c_SC n_SC) = B.

Cue density  rho = K/A + lambda_fa  (cues per m^2 swept, p_S = 1).

(1) Local re-acquisition. A confirmer arriving at a cue runs an outward spiral of width 2 r_C. The target
offset R is Rayleigh(eps). The spiral reaches radius R - r_C after covering area pi (R - r_C)_+^2, so
    tau_loc = pi E[(R - r_C)_+^2] / (2 r_C v),
    E[(R - r)_+^2] = 2 eps^2 e^{-r^2/2eps^2} - 2 r eps sqrt(pi/2) erfc(r / (sqrt2 eps)).        (derived)
tau_loc -> 0 for r_C >~ 3 eps and diverges like pi eps^2/(r_C v) as r_C -> 0.

(2) Per-cue confirmer work.  h = tau_dwell + tau_loc + beta / (v sqrt(rho))  [BHH travel per point;
beta ~ 0.71 optimal tour, ~0.9 for nearest-neighbour dispatch].  For a combo self-confirming from its own
sweep track the travel term is the out-and-back lateral detour W_S/(2v) instead:  h_c = tau_dwell + tau_loc +
W_S/(2v).

(3) Fluid (large-A) work accounting per unit area, by production route:
    route "SC-split" (S detects, C confirms):  S-time 1/(W_S v),  C-time rho h
    route "C-only"   (cameras sweep, width W_C = 2 r_C, detection = confirmation): C-time 1/(W_C v)
    route "combo"    (SC sweeps with sonar and self-confirms):  SC-time 1/(W_S v) + rho h_c
Pipelined operation (confirmers serve cues while detectors sweep) finishes at
    T = max(a/n_S, g/n_C),  a = A/(W_S v),  g = A rho h.
Minimising T under c_S n_S + c_C n_C = B gives a/n_S = g/n_C, i.e.

    n_C / n_S = Lambda := rho h v W_S        (optimal confirmer : detector count ratio)        (D1)
    T*_split  = A (c_S/(W_S v) + c_C rho h) / B
    $-share of confirmers = Lambda / (kappa + Lambda),  kappa = c_S/c_C.

Since T*(x) is linear in the fraction x of area swept by detectors, mixed routes are never strictly better
in the fluid limit (LP vertex): the composition CLASS is the route with the smallest $-weighted coefficient
    k_split = c_S/(W_S v) + c_C rho h,   k_conly = c_C/(2 r_C v),   k_combo = c_SC (1/(W_S v) + rho h_c),
and T* = A k_min / B.  In particular SC-split beats C-only iff
    kappa + Lambda < omega,   omega = W_S / W_C                                                  (D1')
and beats combo iff  c_SC (1/(W_S v) + rho h_c) > c_S/(W_S v) + c_C rho h  ("idle-capability" rule: a combo
pays camera $ while sweeping and sonar $ while confirming).

(4) Two-phase MCM (survey, then reacquire; nobody idle-optimised):  T = a/n_S + g/n_C; optimum
    T*_2ph = (sqrt(c_S a) + sqrt(c_C g))^2 / B  in [T*_split, 2 T*_split]  (AM-GM).  Optimal ratio
    n_C/n_S = sqrt(c_S g / (c_C a)).                                                            (derived)

(5) Finite map (F0: 40 m x 40 m, W_S often ~ L).  Use the finite-size form
    T(n_S, n_C) = max( T_sweep(n_S),  [N h_s + beta sqrt(N A)/v] / n_C + d0/v ) + tau_tail,
    N = K + lambda_fa A,  h_s = tau_dwell + tau_loc, T_sweep = ceil(L/W_S)/n_S lanes * L / v,
and enumerate integer teams (t12_best_team).  This is what MVE-0 should compare against.

(6) Turbidity and the break.  Confirmation range with a co-located light, resolved target, shot/backscatter
limited:  require e^{-2 sigma r}/r^2 >= max(1/r0^2, q sigma), giving
    r_C(sigma) = W_0(sigma R)/sigma,   R = min(r0, (q sigma)^{-1/2})       (W_0 = Lambert W)
(r0 = clear-water range; q lumps backscatter-to-contrast; q = 0 gives the attenuation-only law). The camera
cannot confirm once r_C < r_min (stand-off / forward-scatter blur / target must fit FOV). For q = 0:
    sigma_break = ln(r0 / r_min) / r_min.                                                       (derived)
Predicted H12 shape (NOT monotone, contrary to the H12 wording): in clear water C-only (all cameras, fraction 1)
wins whenever kappa + Lambda >= omega; as sigma grows W_C = 2 r_C shrinks and the class switches to SC-split
(camera fraction jumps DOWN to Lambda/(1+Lambda)); inside the SC-split regime the camera fraction RISES with
sigma once r_C approaches eps (tau_loc grows); at sigma_break no composition confirms (TTF censored).
H12's "falls with turbidity" is predicted only at the class switch, or throughout if eps << r_C(sigma) for all
sigma before the break.

NUMERICAL CHECK (t12_mc.check_grid, 18 cells x 2 scales, 80 reps; 2026-12-01):
  * Rayleigh excess formula vs 2e5-sample MC: within 0.5 %.
  * Integer team chosen by the finite-size predictor vs MC-best split team: mean regret 1.4 % (max 7.4 %) at
    200 m scale, 0.0 % (max 0.2 %) at F0 40 m scale. Fluid Lambda team: mean 3.9 % / 1.8 % (max 8.8 % / 28 %).
  * Class (split / combo / c_only): finite predictor 94 % (200 m) and 100 % (F0) correct; fluid only 72 % / 61 %
    (fluid over-predicts split because NN dispatch on moving sweep fronts costs more travel than BHH).
  * Fluid T* <= MC TTF in every cell (lower bound); finite predictor level error median -13 % / -15 %
    (range -29 %..-1 %): use it for ARGMIN / class, not absolute TTF.
  * Two-phase (MCM) / pipelined MC TTF ratio 1.23-1.40 (inside the [1, 2] bound).
  * Camera fraction vs sigma (eps = 4 m): MC-best count fraction 0.53 -> 0.71 -> 0.86 for sigma 0.2 -> 1.6 -> 5
    (rises, as predicted; finite predictor matches the MC argmin at 4/5 sigmas). With eps = 1.5 m it stays flat
    at 0.53 (7 S + 8 C) from sigma 0 to 3 while the class switches c_only -> split between sigma 0.2 and 0.8.

WHAT IS NEW vs KNOWN: Stone-Stanshine give the single-searcher effort split and "investigate immediately";
MCM practice and Sariel/CBBA allocate tasks to fixed teams. We found no closed form for the equal-$ team
composition (Lambda), the route inequality (D1'), or the turbidity-dependent class switch / break.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
from scipy.special import erfc, lambertw

BETA_TSP = 0.7124      # BHH constant, optimal tour
BETA_NN = 0.92         # nearest-neighbour static tour (~1.25 x BHH)
BETA_DYN = 1.10        # pipelined NN dispatch on cues released by moving sweep fronts (calibrated, t12_mc)


# ---------------------------------------------------------------- primitives
def rayleigh_excess_sq(eps: float, r: float) -> float:
    """E[(R - r)_+^2] for R ~ Rayleigh(eps)."""
    if eps <= 0:
        return 0.0
    z = r / (math.sqrt(2.0) * eps)
    return max(0.0, 2 * eps**2 * math.exp(-z * z) - 2 * r * eps * math.sqrt(math.pi / 2) * erfc(z))


def local_search_time(eps: float, r_c: float, v: float) -> float:
    """Expected spiral re-acquisition time for a cue with per-axis error eps, confirm range r_c."""
    if r_c <= 0:
        return math.inf
    return math.pi * rayleigh_excess_sq(eps, r_c) / (2.0 * r_c * v)


def confirm_range(sigma: float, r0: float, q: float = 0.0) -> float:
    """r_C(sigma) = W0(sigma R)/sigma, R = min(r0, (q sigma)^-1/2). sigma in 1/m."""
    if sigma <= 0:
        return r0
    R = r0 if q <= 0 else min(r0, 1.0 / math.sqrt(q * sigma))
    return float(np.real(lambertw(sigma * R))) / sigma


def sigma_break(r0: float, r_min: float, q: float = 0.0) -> float:
    """Smallest sigma at which confirm_range < r_min (camera cannot confirm). Closed form for q=0."""
    if q <= 0:
        return math.log(r0 / r_min) / r_min
    lo, hi = 1e-6, 1e3
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if confirm_range(mid, r0, q) > r_min:
            lo = mid
        else:
            hi = mid
    return hi


@dataclass
class DCParams:
    """Detect-confirm scenario. Units: m, s, $."""
    A: float = 1600.0            # area m^2
    K: int = 5                   # targets
    lam_fa: float = 0.0025       # false cues per m^2 swept
    W_S: float = 20.0            # detector sweep width (2 x lateral range)
    v: float = 1.0               # speed m/s (all types; set v_S, v_C to differ)
    v_S: float | None = None
    v_C: float | None = None
    eps: float = 1.0             # cue position error, per-axis std (m)
    r_C: float = 3.0             # confirmation range (m)
    tau_dwell: float = 5.0       # dwell per cue (s)
    c_S: float = 5000.0
    c_C: float = 4500.0
    c_SC: float = 6500.0
    B: float = 30000.0
    beta: float = BETA_NN
    r_min: float = 0.5           # confirm impossible below this range

    def vs(self):
        return self.v_S or self.v

    def vc(self):
        return self.v_C or self.v


def cue_density(p: DCParams) -> float:
    return p.K / p.A + p.lam_fa


def per_cue_work(p: DCParams, combo: bool = False) -> float:
    """h (dedicated confirmer, BHH travel) or h_c (combo self-confirm, lateral detour)."""
    if p.r_C < p.r_min:
        return math.inf
    rho = cue_density(p)
    base = p.tau_dwell + local_search_time(p.eps, p.r_C, p.vc())
    if combo:
        return base + p.W_S / (2.0 * p.vs())
    return base + p.beta / (p.vc() * math.sqrt(rho))


def load_ratio(p: DCParams) -> float:
    """Lambda = rho h v_S W_S : optimal confirmer:detector count ratio (fluid)."""
    return cue_density(p) * per_cue_work(p) * p.vs() * p.W_S


def route_coefficients(p: DCParams) -> dict:
    """$-weighted time per unit area for each production route (fluid). T* = A k / B."""
    rho = cue_density(p)
    k_split = p.c_S / (p.W_S * p.vs()) + p.c_C * rho * per_cue_work(p)
    k_conly = p.c_C / (2.0 * p.r_C * p.vc()) if p.r_C >= p.r_min else math.inf
    k_combo = p.c_SC * (1.0 / (p.W_S * p.vs()) + rho * per_cue_work(p, combo=True))
    return {"split": k_split, "c_only": k_conly, "combo": k_combo}


def fluid_optimum(p: DCParams) -> dict:
    """Equal-$ fluid optimum: class, team (continuous), T*, camera fractions."""
    k = route_coefficients(p)
    cls = min(k, key=k.get)
    out = {"class": cls, "k": k, "T": p.A * k[cls] / p.B if math.isfinite(k[cls]) else math.inf}
    if cls == "split":
        Lam = load_ratio(p)
        n_S = p.B / (p.c_S + p.c_C * Lam)
        out.update(n_S=n_S, n_C=Lam * n_S, Lambda=Lam, cam_frac_count=Lam / (1 + Lam),
                   cam_frac_dollar=Lam / (p.c_S / p.c_C + Lam))
    elif cls == "c_only":
        out.update(n_S=0.0, n_C=p.B / p.c_C, cam_frac_count=1.0, cam_frac_dollar=1.0)
    else:
        out.update(n_SC=p.B / p.c_SC, cam_frac_count=1.0, cam_frac_dollar=1.0)
    out["confirmable"] = p.r_C >= p.r_min
    return out


def two_phase_optimum(p: DCParams) -> dict:
    """MCM two-phase (survey then reacquire) fluid optimum: T = (sqrt(c_S a)+sqrt(c_C g))^2 / B."""
    a = p.A / (p.W_S * p.vs())
    g = p.A * cue_density(p) * per_cue_work(p)
    T = (math.sqrt(p.c_S * a) + math.sqrt(p.c_C * g)) ** 2 / p.B
    r = math.sqrt(p.c_S * g / (p.c_C * a))
    n_S = p.B / (p.c_S + p.c_C * r)
    return {"T": T, "n_S": n_S, "n_C": r * n_S}


# ---------------------------------------------------------------- finite-size (F0-scale) predictor
def finite_split_time(p: DCParams, n_S: int, n_C: int, pipelined: bool = True) -> float:
    """Finite-map TTF approximation for an (n_S detectors, n_C confirmers) team.

    T_sweep: lanes = ceil(L/W_S) shared over n_S detectors (lane length L, turn W_S).
    Confirm work: N (dwell + local) + beta sqrt(N A)/v spread over n_C, plus approach d0 ~ 0.52 L (mean
    corner-to-uniform-point distance 0.765 L halved for the first cue being the nearest), plus a tail of
    one service after the last release in pipelined mode.
    """
    if n_S < 1 or n_C < 1 or p.r_C < p.r_min:
        return math.inf
    L = math.sqrt(p.A)
    lanes = math.ceil(L / p.W_S)
    per = math.ceil(lanes / n_S)
    T_sweep = (per * L + (per - 1) * p.W_S) / p.vs()
    N = p.K + p.lam_fa * p.A
    h_s = p.tau_dwell + local_search_time(p.eps, p.r_C, p.vc())
    beta = BETA_DYN if (pipelined and p.beta == BETA_NN) else p.beta
    travel = beta * math.sqrt(max(N, 1.0) * p.A) / p.vc()
    work = (N * h_s + travel) / n_C + 0.52 * L / p.vc()
    if pipelined:
        tail = h_s + 0.5 * L / p.vc()      # last cue released at a far lane end; confirmer ~L/2 away
        return max(T_sweep + tail, work)
    return T_sweep + work


def finite_combo_time(p: DCParams, n: int) -> float:
    if n < 1 or p.r_C < p.r_min:
        return math.inf
    L = math.sqrt(p.A)
    lanes = math.ceil(L / p.W_S)
    per = math.ceil(lanes / n)
    N = p.K + p.lam_fa * p.A
    hc = per_cue_work(p, combo=True)
    active = min(n, lanes)               # robots beyond the lane count have nothing to sweep
    return (per * L + (per - 1) * p.W_S) / p.vs() + (N / active) * hc


def finite_conly_time(p: DCParams, n: int) -> float:
    if n < 1 or p.r_C < p.r_min:
        return math.inf
    L = math.sqrt(p.A)
    W = 2 * p.r_C
    lanes = math.ceil(L / W)
    per = math.ceil(lanes / n)
    return (per * L + (per - 1) * W) / p.vc()


def t12_best_team(p: DCParams) -> dict:
    """Enumerate integer equal-$ teams with the finite-size predictor. Returns best per class and overall."""
    best = {}
    for nS in range(1, int(p.B // p.c_S) + 1):
        nC = int((p.B - nS * p.c_S) // p.c_C)
        if nC >= 1:
            T = finite_split_time(p, nS, nC)
            if T < best.get("split", (math.inf,))[0]:
                best["split"] = (T, nS, nC)
    n = int(p.B // p.c_SC)
    best["combo"] = (finite_combo_time(p, n), 0, n)
    n = int(p.B // p.c_C)
    best["c_only"] = (finite_conly_time(p, n), 0, n)
    cls = min(best, key=lambda c: best[c][0])
    return {"class": cls, "best": best, "T": best[cls][0]}


def h12_dollar_ratio(p: DCParams) -> float:
    """$ needed by the best split team / $ needed by an all-combo (SC) team for equal fluid TTF.
    H12 predicts parity at <= 0.70."""
    k = route_coefficients(p)
    return k["split"] / k["combo"]


def camera_fraction_vs_sigma(p: DCParams, sigmas, r0: float, q: float = 0.0) -> list[dict]:
    """Sweep turbidity: r_C(sigma) -> class, camera fractions, T*. The H12 curve prediction."""
    rows = []
    for s in sigmas:
        pp = DCParams(**{**asdict(p), "r_C": confirm_range(s, r0, q)})
        fo = fluid_optimum(pp)
        rows.append({"sigma": s, "r_C": pp.r_C, "class": fo["class"], "T": fo["T"],
                     "cam_frac_count": fo.get("cam_frac_count", float("nan")),
                     "cam_frac_dollar": fo.get("cam_frac_dollar", float("nan")),
                     "confirmable": fo["confirmable"], "dollar_ratio_vs_combo": h12_dollar_ratio(pp)})
    return rows
