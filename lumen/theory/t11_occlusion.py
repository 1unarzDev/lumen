r"""T11 -- occlusion value: computable occlusion indices and the predicted heterogeneous/homogeneous gain.

STATUS SUMMARY
--------------
* known   : LOS in a Boolean field of disks (radius a, centre intensity lam): a segment of length rho is clear
            iff no centre lies in its a-neighbourhood, P = exp(-lam(2 a rho + pi a^2)) unconditioned; the decay
            rate 2 lam E[a] is the visibility exponent (Polya 1918; Calka, Michel & Paroux, arXiv 0905.4874;
            forestry gap-probability practice). Koopman: obstacles enter search only through the sweep width W.
* derived : (O1) conditional LOS law given free endpoints, P = exp(-lam(2 a rho + pi a^2 - U(rho))), U = area of
            the union of the two endpoint disks (= 2 pi a^2 for rho >= 2a). Elementary from the above.
            (O2) "geometric extinction" mu = 2 a lam turns occlusion into an attenuation of LOS, giving closed
            forms for the local hiddenness index OI(r) = 1 - 2[1-(1+mu r)e^{-mu r}]/(mu r)^2 and a static
            effective sweep width W_st(r) = 2(1-e^{-mu r})/mu  (<= W_move(r) <= 2r).
            (O3) RANGE-ADVANTAGE COMPRESSION: omega_eff(mu) = W(r_S, mu)/W(r_C, mu) falls from r_S/r_C (open) toward
            1 (dense clutter) -- occlusion erases the long-range detector's advantage. A moving sensor sees more
            than the static bound; we calibrate W_move(r, mu) = 2(1-e^{-alpha mu r})/(alpha mu) by MC (alpha is
            semi-empirical, reported in tests).
            (O4) Domination under occlusion (see t0_mechanisms): with LOS a property of position and any SNR law
            monotone decreasing in both light and camera range, a separated light+camera pair's detection set
            is contained in the union of the two combos placed at its two positions. Occlusion ALONE therefore
            never makes separation pay at equal count (proved; MC-checked in t11_mc.check_domination).
* consequence for H11 (derived under the F0 assumptions: LOS for every modality, equal mobility, targets on
  free cells, no robot-body occlusion): occlusion raises everybody's TTF, and at equal $ the heterogeneous
  advantage that comes from detector RANGE shrinks with occlusion (O3); the advantage that comes from CHEAP
  BODIES (cost) is unchanged in the fluid limit. H11's "gain grows with occlusion index" is therefore
  predicted to FAIL in F0 unless one of the escape mechanisms is present: (i) backscatter range extension
  through a light placed in the pocket (window index OI_win below), (ii) mobility/size asymmetry (small
  light robots entering pockets combos cannot), (iii) multiple entry points / distributed starts, (iv) a
  modality that does not need LOS (none in F0). The predictor below makes this quantitative.

OCCLUSION INDICES (all computable from an F0 Scene: occ grid, prior, start cells)
---------------------------------------------------------------------------------
1. local_hiddenness_index(occ, prior, r)      -- the F0-spec index (prior-weighted fraction of free cells within
   r that cannot see the cell).  In a Boolean field it equals OI(r, mu) of (O2).
2. los_extinction(occ)                        -- fitted mu-hat: slope of -log P(LOS | distance) over free pairs.
   This is the single number the predictor needs; OI(r) is its function of range.
3. reach_occlusion_index(occ, prior, start, r, vT) -- the T11 brief's index: prior mass of cells whose vantage
   set V_r(y) = {x : LOS(x,y), |x-y| <= r} contains no cell within geodesic distance vT of a start cell
   ("visible only from vantages one robot cannot reach within T").  NOTE: with co-located starts every
   robot shares the same reach set, so this index bounds the value of DISTRIBUTED STARTS / parallel tours,
   which a homogeneous team of the same body count also gets. It is reported, not used as the H11 predictor.
4. window_index(occ, prior, r_combo, r_pair)  -- prior mass whose closest LOS approach d_min(y) lies in
   (r_combo(sigma), r_pair(sigma)]: cells only a separated (backscatter-free) pair can confirm. In F0 grids
   with targets on free cells d_min = h, so this is ~0 unless r_combo < h: the light-in-pocket escape is
   predicted to be absent at F0 resolution.

H11 PREDICTOR
-------------
G(mu, sigma) = TTF_hom / TTF_het at equal $, with each route's sweep width replaced by W_move(r, mu):
  W_S -> W(r_S, mu)  (sonar range unaffected by sigma),   W_C -> W(r_C(sigma), mu).
TTF_* from t12 (finite-size form at F0 scale, fluid at large scale). hom = best of {all-combo SC, camera-only};
het = sonar-detect + camera-confirm split.
Limits (derived): mu -> 0: G = G_open (set by range ratio omega = r_S/r_C(sigma) and costs, t12 rule D1');
mu -> inf: all widths -> 2/m, search is sweep-limited and G -> min(c_C, c_SC)/c_S (cheapest-body ratio).
Between, range compression first lowers G and the cost asymptote then raises it (U-shape when G_open > G_inf).
Example (fluid, A = 200^2 m^2, K = 40, lam_fa = 0.002, eps = 1 m, r_S = 15 m,
r0 = 10 m, c_S/c_C/c_SC = 3000/4500/5500): clear water G = 0.57 at mu = 0 rising to 1.35 only at OI(6 m)
~0.99; turbid (sigma 0.4-1.0) G = 1.30 open, dip 1.16 at mu = 0.4 (OI(6 m) = 0.76), back above 1.25 only for
OI(6 m) >= 0.92.  Equal costs (c_S = c_C): G = 1.16 -> 1.02 -> 0.94 for mu = 0, 1, 3 (declines).
MC status: the W(r, mu) law (+-15 %), the OI mapping (+-0.015) and the t12 route/team predictor (class
accuracy 94-100 %) are checked separately; the composed G is NOT end-to-end checked (needs F0).
"""
from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
from numba import njit

from .t12_detect_confirm import DCParams, confirm_range, route_coefficients, t12_best_team

ALPHA_MOVE = 0.50     # moving-sensor calibration (t11_mc.fit_alpha; refit values recorded in tests)
GAMMA_MOVE = 1.45


# ---------------------------------------------------------------- Boolean-model closed forms
def boolean_mu(lam: float, a: float) -> float:
    return 2.0 * a * lam


def boolean_los_prob(rho, lam: float, a: float):
    """P(LOS over distance rho | both endpoints outside every disk)."""
    rho = np.asarray(rho, float)
    lens = np.where(rho < 2 * a,
                    2 * a * a * np.arccos(np.clip(rho / (2 * a), 0, 1))
                    - 0.5 * rho * np.sqrt(np.clip(4 * a * a - rho * rho, 0, None)), 0.0)
    union = 2 * math.pi * a * a - lens
    return np.exp(-lam * (2 * a * rho + math.pi * a * a - union))


def occlusion_index_mu(r: float, mu: float, c: float = 0.0) -> float:
    """Local hiddenness OI(r) for LOS law P(rho) = min(1, exp(c - mu rho)).
    c = 0: closed form 1 - 2[1-(1+mu r)e^{-mu r}]/(mu r)^2.  c > 0 (Boolean endpoint correction
    c = lam pi a^2, or the fitted intercept from los_extinction) is integrated numerically."""
    x = mu * r
    if x < 1e-9:
        return 0.0
    if c == 0.0:
        return 1.0 - 2.0 * (1.0 - (1.0 + x) * math.exp(-x)) / (x * x)
    rho = np.linspace(0, r, 2001)
    P = np.minimum(1.0, np.exp(c - mu * rho))
    return float(1.0 - 2.0 / r**2 * np.trapezoid(rho * P, rho))


def mu_from_occlusion_index(oi: float, r: float) -> float:
    """Invert OI(r, mu) for mu (bisection)."""
    if oi <= 0:
        return 0.0
    lo, hi = 1e-9, 1e3
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if occlusion_index_mu(r, mid) < oi:
            lo = mid
        else:
            hi = mid
    return hi


def moving_extinction(mu: float, a: float = 0.5, alpha: float | None = None, gamma: float | None = None) -> float:
    """Effective extinction m felt by a MOVING sensor: m = alpha mu (mu a)^(gamma-1) (semi-empirical; a moving
    observer is hidden only if occluders cover the whole chord of vantages, so m << mu in sparse clutter)."""
    alpha = ALPHA_MOVE if alpha is None else alpha
    gamma = GAMMA_MOVE if gamma is None else gamma
    if mu <= 0:
        return 0.0
    return alpha * mu * (mu * a) ** (gamma - 1.0)


def sweep_width(r: float, mu: float, moving: bool = True, a: float = 0.5,
                alpha: float | None = None, gamma: float | None = None) -> float:
    """Effective (Koopman) sweep width of a range-r sensor in clutter with LOS extinction mu.
    static: W = 2(1-e^{-mu r})/mu (derived from the Boolean LOS law); moving: same form with m(mu)."""
    m = moving_extinction(mu, a, alpha, gamma) if moving else mu
    if m * r < 1e-9:
        return 2.0 * r
    return 2.0 * (1.0 - math.exp(-m * r)) / m


def range_compression(r_S: float, r_C: float, mu: float, moving: bool = True) -> float:
    """omega_eff = W(r_S)/W(r_C): long-range advantage left after occlusion."""
    return sweep_width(r_S, mu, moving) / sweep_width(r_C, mu, moving)


# ---------------------------------------------------------------- H11 predictor
def h11_predicted_gain(p: DCParams, r_S: float, sigma: float, mu: float, r0: float, q: float = 0.0,
                       finite: bool = True, moving: bool = True) -> dict:
    """Predicted TTF_hom / TTF_het (equal $) for sonar-detect + camera-confirm vs best homogeneous team.

    p: scenario (A, K, lam_fa, eps, costs, B ...); W_S and r_C in p are overwritten.
    """
    r_C = confirm_range(sigma, r0, q)
    W_S = sweep_width(r_S, mu, moving)
    W_C = sweep_width(r_C, mu, moving)
    # camera-only route uses W_C = 2 r_C' in t12; express via an equivalent r_C' = W_C/2 for sweeping only
    pp = DCParams(**{**asdict(p), "W_S": W_S, "r_C": r_C})
    if finite:
        res = t12_best_team(pp)
        T = {k: v[0] for k, v in res["best"].items()}
        # camera-only with occluded width:
        from .t12_detect_confirm import finite_conly_time
        T["c_only"] = finite_conly_time(DCParams(**{**asdict(pp), "r_C": max(W_C / 2, 1e-9)}),
                                        int(p.B // p.c_C)) if r_C >= p.r_min else math.inf
    else:
        k = route_coefficients(pp)
        k["c_only"] = p.c_C / (W_C * pp.vc()) if r_C >= p.r_min else math.inf
        T = {c: p.A * v / p.B for c, v in k.items()}
    hom = min(T["combo"], T["c_only"])
    het = T["split"]
    return {"G": hom / het if het > 0 else math.nan, "T": T, "r_C": r_C, "W_S": W_S, "W_C": W_C,
            "omega_eff": W_S / W_C, "OI_rS": occlusion_index_mu(r_S, mu)}


# ---------------------------------------------------------------- grid tools for F0 scenes
@njit(cache=True)
def _los(occ, i0, j0, i1, j1):
    di = i1 - i0
    dj = j1 - j0
    n = int(4 * max(abs(di), abs(dj))) + 1
    for k in range(1, n):
        t = k / n
        ii = int(math.floor(i0 + 0.5 + t * di))
        jj = int(math.floor(j0 + 0.5 + t * dj))
        if occ[ii, jj]:
            return False
    return True


@njit(cache=True)
def _vis_count(occ, R):
    """For each free cell: (#free cells within R, #of those with LOS)."""
    H, W = occ.shape
    tot = np.zeros((H, W), np.int32)
    vis = np.zeros((H, W), np.int32)
    Ri = int(math.ceil(R))
    for i in range(H):
        for j in range(W):
            if occ[i, j]:
                continue
            for a in range(max(0, i - Ri), min(H, i + Ri + 1)):
                for b in range(max(0, j - Ri), min(W, j + Ri + 1)):
                    if occ[a, b] or (a - i) ** 2 + (b - j) ** 2 > R * R or (a == i and b == j):
                        continue
                    tot[i, j] += 1
                    if _los(occ, i, j, a, b):
                        vis[i, j] += 1
    return tot, vis


def local_hiddenness_index(occ: np.ndarray, prior: np.ndarray, r: float, h: float = 1.0) -> float:
    occ = np.ascontiguousarray(occ, dtype=np.bool_)
    tot, vis = _vis_count(occ, r / h)
    frac_hidden = np.where(tot > 0, 1.0 - vis / np.maximum(tot, 1), 0.0)
    w = np.where(occ, 0.0, prior)
    return float((w * frac_hidden).sum() / w.sum())


def los_extinction(occ: np.ndarray, h: float = 1.0, n_pairs: int = 20000, r_max: float = 15.0,
                   seed: int = 0, return_intercept: bool = False):
    """Fit mu-hat (1/m) from P(LOS | distance) over random free-cell pairs: -log P = mu rho + c."""
    occ = np.ascontiguousarray(occ, dtype=np.bool_)
    rng = np.random.default_rng(seed)
    free = np.argwhere(~occ)
    a = free[rng.integers(len(free), size=n_pairs)]
    b = free[rng.integers(len(free), size=n_pairs)]
    d = np.hypot(*(a - b).T) * h
    keep = (d > 1.5 * h) & (d <= r_max)
    a, b, d = a[keep], b[keep], d[keep]
    los = np.array([_los(occ, int(x[0]), int(x[1]), int(y[0]), int(y[1])) for x, y in zip(a, b)])
    bins = np.linspace(d.min(), d.max(), 9)
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (d >= lo) & (d < hi)
        if m.sum() > 30 and 0 < los[m].mean() < 1:
            xs.append(d[m].mean())
            ys.append(-math.log(los[m].mean()))
    if len(xs) < 2:
        mu, c = (0.0 if los.mean() > 0.99 else float("nan")), 0.0
    else:
        sl, ic = np.polyfit(xs, ys, 1)
        mu, c = max(0.0, float(sl)), max(0.0, -float(ic))
    return (mu, c) if return_intercept else mu


def _geodesic(occ, starts, h):
    from collections import deque
    H, W = occ.shape
    dist = np.full((H, W), np.inf)
    dq = deque()
    for s in starts:
        dist[s] = 0.0
        dq.append(tuple(s))
    # BFS on 8-neighbour graph with Dijkstra-ish relaxation (two edge lengths)
    import heapq
    pq = [(0.0, tuple(s)) for s in starts]
    heapq.heapify(pq)
    steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
             (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
    while pq:
        d0, (i, j) = heapq.heappop(pq)
        if d0 > dist[i, j]:
            continue
        for di, dj, c in steps:
            a, b = i + di, j + dj
            if 0 <= a < H and 0 <= b < W and not occ[a, b] and d0 + c * h < dist[a, b]:
                dist[a, b] = d0 + c * h
                heapq.heappush(pq, (dist[a, b], (a, b)))
    return dist


@njit(cache=True)
def _min_vantage_dist(occ, reach, R):
    """For each free cell y: min geodesic distance (reach) over vantages x with LOS and |x-y| <= R;
    and min Euclidean distance to a vantage that is not y itself (d_min)."""
    H, W = occ.shape
    best = np.full((H, W), np.inf)
    Ri = int(math.ceil(R))
    for i in range(H):
        for j in range(W):
            if occ[i, j]:
                continue
            for a in range(max(0, i - Ri), min(H, i + Ri + 1)):
                for b in range(max(0, j - Ri), min(W, j + Ri + 1)):
                    if occ[a, b] or (a - i) ** 2 + (b - j) ** 2 > R * R:
                        continue
                    if reach[a, b] < best[i, j] and _los(occ, i, j, a, b):
                        best[i, j] = reach[a, b]
    return best


def reach_occlusion_index(occ, prior, starts, r: float, vT: float, h: float = 1.0) -> float:
    """Prior mass visible only from vantages farther than vT (geodesic) from every start cell."""
    occ = np.ascontiguousarray(occ, dtype=np.bool_)
    reach = _geodesic(occ, [tuple(s) for s in starts], h)
    best = _min_vantage_dist(occ, reach, r / h)
    w = np.where(occ, 0.0, prior)
    return float((w * (best > vT)).sum() / w.sum())


def window_index(occ, prior, r_combo: float, r_pair: float, h: float = 1.0) -> float:
    """Prior mass whose closest LOS vantage distance d_min lies in (r_combo, r_pair]. With targets on free
    cells and robots allowed on any free cell, d_min = 0 (own cell) or h, so this is 0 unless r_combo < h."""
    occ = np.ascontiguousarray(occ, dtype=np.bool_)
    # robots may occupy any free cell including the target's neighbours; d_min = h for every free cell
    # with a free neighbour. Cells with no free neighbour are unreachable for observation at < 2h.
    H, W = occ.shape
    dmin = np.full((H, W), np.inf)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            sh = np.zeros_like(occ, dtype=bool)
            src = ~occ
            sh[max(0, di):H + min(0, di), max(0, dj):W + min(0, dj)] = \
                src[max(0, -di):H + min(0, -di), max(0, -dj):W + min(0, -dj)]
            dmin = np.where(sh & ~occ, np.minimum(dmin, h * math.hypot(di, dj)), dmin)
    w = np.where(occ, 0.0, prior)
    m = (dmin > r_combo) & (dmin <= r_pair)
    return float((w * m).sum() / w.sum())
