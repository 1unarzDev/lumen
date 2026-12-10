r"""T12b -- revised detect->confirm composition predictor (THEORY2, 2026-12-02).

Why: T12 (t12_detect_confirm) picked the wave-2b equal-$ team at chance (27 %). Five omissions were diagnosed
(WAVE2B/REPORT.md). T12b keeps T12's skeleton (detect, then confirm; pipelined split teams; combos that stall their
sweep to self-confirm) and replaces each omission with a physical term. At most THREE free parameters; everything
else is datasheet, scene geometry or kinematics.

STATUS LABELS: [known] = textbook result; [derived] = follows from stated assumptions, no fitting; [fit] = free
parameter fitted on wave-2b TTFs (THEORY2 pre-declared splits).

MODEL (per target; TTF = max over K targets; scored as the restricted mean E[min(TTF, t_max)] [known: censoring])
1. Detector channel as a HAZARD, not a cookie-cutter sweep width.  [derived]
   Scanning sonar (Ping360: one revolution per T_rev = 33 s, datasheet p_max per revolution) has per-second hazard
       lambda(r) = -ln(1 - p_step / (1 + exp((r - r50)/s))),  p_step = 1 - (1 - p_max)^(1 s / T_rev),
   r_min <= r <= r_max (the F0 conversion, mve0.cell_domain); point-blank latency 1/lambda(0) ~ 20.5 s.
   (random-glimpse / Koopman inverse-law family [known: Koopman 1946; Washburn, Search and Detection, ch. 2]).
   Detectors move on a kinematic boustrophedon: lanes = max(ceil(L / W_S), n_det), spacing L/lanes, contiguous lane
   blocks per robot, start at the map corner, ping-pong forever. Cumulative hazard H(t, x) = sum_j int lambda(|x -
   x_j(t)|) P_los dt; detection time = H^{-1}(Exp(1)).  This one term fixes three diagnosed omissions at once:
   (i) the lane cap ceil(L/W_S) no longer wastes extra detectors (they add hazard -> shorter latency);
   (ii) the scan latency (1/lambda >= T_rev / -ln(1-p_max) = 20.5 s even point-blank) is explicit;
   (iii) on a big map the same law reduces to the Koopman sweep (random/parallel search limit [known]).
2. Occlusion via the T11 Boolean LOS law  P_los(r) = exp(-c - mu r)  [known form: Polya; Calka], (mu, c) MEASURED on
   the scene generator (los_mu_w12.json), multiplying the sonar hazard and the camera sweep width
   W_C(mu) = int_{-r_C}^{r_C} P_los(|x|) dx  [derived, T11 static sweep width].
3. Camera channel: speed-limited expanding front from the start corner  [derived]
       t_C(d) = max( (a(d) - a(r_C))_+ / Phi_C,  (d - r_C)_+ / v ),   Phi_C = g n_cam W_C v
   a(d) = free area within distance d of the corner (quarter disc clipped to the square; parallel-sweep search
   [known: exhaustive search, E[max of K uniform] = K/(K+1) A/Phi]).  g = GAZE GAIN [fit, param 1]: effective
   camera sweep width / Koopman W_C of a fixed-forward camera (free aimed gaze vs lawnmower; T12 had g = 1 via a
   lane count of ceil(L / 2 r_C)).
4. Confirm cost with re-acquisition at small r_C  [derived form, fit scale]
       h = tau_dwell + A_r / (2 r_C v) + d_travel / v
   A_r = EFFECTIVE RE-ACQUISITION AREA per cue [fit, param 2] (m^2): area a confirmer must re-search around a cue
   with a 2 r_C-wide spiral (T12's Rayleigh term is the special case A_r = pi E[(R - r_C)_+^2] ~ 1 m^2; the fit
   says how much nav drift, P_d < 1 glimpses and grid motion add). tau_dwell = 6 s (T12, fixed).
   d_travel: split teams min(0.5 sqrt(A/n_C), beta sqrt(A/N_cue))  [known: nearest-of-n Poisson distance; BHH
   tour, beta 0.92]; combos 2 rbar_det out and back (hazard-weighted mean detection range) [derived].
5. Queueing (split): fluid FIFO queue of cue work (targets + mine-like clutter, arrivals ~ detector CDF F(t)),
   n_C servers; Lindley reflection Q = S - min S  [known]. Target completes at t_D + Q(t_D)/n_C + h.
   Combos: sweep clock dilates by self-confirm work, t = s + h_c N_cue F(s) / n_X  ("idle capability" [T12]).
6. Target completion = min(camera channel, detector channel + confirm) for teams that carry both.
   Param 3 (optional) eta_S = detector hazard efficiency [fit]: fraction of the datasheet hazard a planner realises
   (turns, stops, sector blanking). Default fixed at 1 unless the fit needs it.

Forecasts for regimes not yet run (120-160 m maps; air thermal) use `forecast_*` with frozen parameters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

TAU_DWELL = 1.0          # F0 camera confirms on one glimpse (dt = 1 s); T12 assumed 6 s
BETA_NN = 0.92
P_MINE = 0.45            # water Ping360 p_fa_per_clutter (fraction of clutter that is mine-like, persistent)


# ------------------------------------------------------------------------------------------------ primitives
@dataclass(frozen=True)
class Detector:
    """Cueing detector (sonar / thermal / radar). period = seconds per revolution (scanning) or per frame."""
    pd_max: float = 0.8
    r50: float = 20.0
    slope: float = 5.0
    r_max: float = 50.0
    r_min: float = 0.75
    period: float = 33.0
    half_fov: float = math.pi        # pi = 360 deg
    pos_err_frac: float = 0.035
    p_fa: float = P_MINE             # fraction of clutter objects that cue persistently

    def hazard(self, r, dt: float = 1.0):
        """Per-second hazard. The datasheet P_d is per revolution at saturation; one revolution is spread over
        period/dt steps: p_step = 1 - (1 - pd_max)^(dt/period), P_d,step(r) = p_step * logistic(r) (as F0 does,
        mve0.cell_domain), so lambda(r) = -ln(1 - P_d,step(r)) / dt."""
        r = np.asarray(r, float)
        p_step = 1.0 - (1.0 - self.pd_max) ** (min(dt / self.period, 1.0))
        pd = p_step / (1.0 + np.exp((r - self.r50) / self.slope))
        lam = -np.log1p(-np.clip(pd, 0, 1 - 1e-12)) / dt
        return np.where((r >= self.r_min) & (r <= self.r_max), lam, 0.0)


PING360 = Detector()


def los_prob(r, mu: float = 0.0, c: float = 0.0, r0: float = 1.5):
    """Boolean-model line-of-sight probability with measured slope mu and intercept c (ramped in below r0)."""
    r = np.asarray(r, float)
    if mu <= 0 and c <= 0:
        return np.ones_like(r)
    return np.exp(-mu * r - c * np.minimum(r / r0, 1.0))


def koopman_W(det: Detector, v: float, mu: float = 0.0, c: float = 0.0, n_x: int = 401) -> float:
    """Koopman sweep width of a moving detector (straight track, speed v):
    W = int (1 - exp(-int lambda(sqrt(x^2 + y^2)) dy / v)) dx, with forward FOV half-angle half_fov."""
    xs = np.linspace(-det.r_max, det.r_max, n_x)
    ys = np.linspace(-det.r_max, det.r_max, 2 * n_x)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    R = np.hypot(X, Y)
    lam = det.hazard(R) * los_prob(R, mu, c)
    if det.half_fov < math.pi - 1e-9:
        ang = np.arctan2(np.abs(X), Y)            # 0 = straight ahead
        lam = np.where(ang <= det.half_fov, lam, 0.0)
    H = lam.sum(1) * (ys[1] - ys[0]) / v
    return float(np.trapezoid(1.0 - np.exp(-H), xs))


def mean_detection_range(det: Detector, mu=0.0, c=0.0, r_cap=None) -> float:
    """Hazard-weighted mean target range at detection (disc, clipped at r_cap)."""
    r = np.linspace(0, det.r_max if r_cap is None else min(det.r_max, r_cap), 2000)
    w = det.hazard(r) * los_prob(r, mu, c) * r
    return float((w * r).sum() / max(w.sum(), 1e-12))


def corner_area(d, L: float):
    """Area of [0,L]^2 within distance d of the corner."""
    d = np.asarray(d, float)
    out = np.where(d <= L, math.pi * d * d / 4.0, 0.0)
    m = (d > L) & (d < math.sqrt(2) * L)
    dm = d[m]
    out[m] = L * np.sqrt(dm * dm - L * L) + dm * dm / 2.0 * (math.pi / 2 - 2 * np.arccos(L / dm))
    return np.where(d >= math.sqrt(2) * L, L * L, out)


# ------------------------------------------------------------------------------------------------ scenario
@dataclass
class Scenario:
    L: float                     # map side (m)
    A: float                     # free area (m^2)
    W_C: float                   # camera Koopman sweep width, open water (m)
    v: float = 0.75
    K: int = 2
    clutter: float = 0.0         # clutter objects per 100 m^2
    mu: float = 0.0              # LOS extinction slope (1/m)
    c_los: float = 0.0           # LOS intercept
    det: Detector = PING360
    W_S: float | None = None     # detector Koopman sweep width (computed if None)
    t_max: float = 1800.0
    min_start: float = 5.0

    def n_false(self) -> float:
        return self.clutter * self.A / 100.0 * self.det.p_fa


@dataclass(frozen=True)
class Team:
    name: str
    n_C: int = 0                 # camera(+light) robots without detector
    n_S: int = 0                 # detector-only robots
    n_X: int = 0                 # combo robots (detector + camera + light)

    @property
    def n_cam(self):
        return self.n_C + self.n_X

    @property
    def n_det(self):
        return self.n_S + self.n_X


def parse_team(s: str) -> Team:
    nC = nS = nX = 0
    for part in s.split("+"):
        n, code = part.strip().split()
        n = int(n)
        if code in ("LC", "TC_noT"):
            nC += n
        elif code in ("S_lo", "S", "T", "R"):
            nS += n
        elif code in ("SC_lo", "SC", "TC"):
            nX += n
        else:
            raise KeyError(code)
    return Team(s, nC, nS, nX)


@dataclass
class Params:
    g: float = 1.0               # gaze gain [fit]
    A_r: float = 1.0             # effective re-acquisition area m^2 [fit]
    xi: float = 0.5              # confirmer-to-cue distance in units of sqrt(A / n_cam) [fit]; 0.5 = idle Poisson
    eta_S: float = 1.0           # detector hazard efficiency (fixed at 1, not fitted)


# ------------------------------------------------------------------------------------------------ detector kinematics
def lawnmower_positions(L: float, W: float, n: int, v: float, T: int, dt: float = 1.0) -> np.ndarray:
    """(T, n, 2) positions of n detectors on a ping-pong boustrophedon starting from the (0, 0) corner."""
    lanes = max(int(math.ceil(L / max(W, 1e-9))), n)
    s = L / lanes
    xs = (np.arange(lanes) + 0.5) * s
    blocks = np.array_split(np.arange(lanes), n)
    out = np.zeros((T, n, 2))
    t = np.arange(T) * dt
    for j, b in enumerate(blocks):
        verts = [(0.0, 0.0)]
        up = True
        for i in b:
            y0, y1 = (0.0, L) if up else (L, 0.0)
            verts += [(xs[i], y0), (xs[i], y1)]
            up = not up
        V = np.array(verts)
        fwd = V[1:]                                     # pattern after transit
        cyc = np.concatenate([fwd, fwd[::-1][1:]], 0) if len(fwd) > 1 else fwd
        path = np.concatenate([V[:1], cyc], 0)
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        l0 = cum[1]                                     # transit length
        per = cum[-1] - l0
        lawnmower_positions.cover_time = max(getattr(lawnmower_positions, "cover_time", 0.0),
                                             (l0 + (cum[len(V) - 1] - l0)) / v)
        s_arc = t * v
        s_arc = np.where(s_arc <= l0, s_arc, l0 + np.mod(s_arc - l0, max(per, 1e-9)))
        k = np.clip(np.searchsorted(cum, s_arc, side="right") - 1, 0, len(seg) - 1)
        f = np.clip((s_arc - cum[k]) / np.maximum(seg[k], 1e-12), 0, 1)
        out[:, j, :] = path[k] + f[:, None] * (path[k + 1] - path[k])
    return out


class DetectorField:
    """Cumulative detector hazard on sampled target points (common random numbers): detection sweep-times."""

    def __init__(self, scn: Scenario, n_det: int, n_pts: int = 500, n_draw: int = 4, seed: int = 7,
                 T: int | None = None):
        rng = np.random.default_rng(seed)
        L = scn.L
        pts = []
        while len(pts) < n_pts:
            p = rng.uniform(0, L, size=(n_pts, 2))
            p = p[np.hypot(p[:, 0], p[:, 1]) >= scn.min_start]
            pts += list(p)
        self.pts = np.array(pts[:n_pts])
        self.d = np.hypot(self.pts[:, 0], self.pts[:, 1])
        self.E = rng.exponential(size=(n_pts, n_draw))
        self.T = int(T or 2 * scn.t_max)
        self.n_det = n_det
        if n_det == 0:
            self.tdet = np.full((n_pts, n_draw), np.inf)
            self.F = np.zeros(self.T)
            return
        W = scn.W_S or koopman_W(scn.det, scn.v)       # lane spacing: the planner's open-water width (policy)
        lawnmower_positions.cover_time = 0.0
        pos = lawnmower_positions(L, W, n_det, scn.v, self.T)
        self.cover_time = lawnmower_positions.cover_time   # first full pass of the slowest detector (s)
        H = np.zeros((self.T, n_pts))
        HR = np.zeros((self.T, n_pts))                  # hazard-weighted range (who detects, from how far)
        fov_frac = min(1.0, scn.det.half_fov / math.pi)  # forward imagers: orientation-averaged FOV share
        for j in range(n_det):
            dx = pos[:, j, None, :] - self.pts[None, :, :]
            r = np.hypot(dx[..., 0], dx[..., 1])
            hj = fov_frac * scn.det.hazard(r) * los_prob(r, scn.mu, scn.c_los)
            H += hj
            HR += hj * r
        self.Rdet = HR / np.maximum(H, 1e-300)          # E[range to the detecting robot | detection at t]
        self.Hc = np.cumsum(H, 0)                       # cumulative hazard at end of each 1 s step
        self.F = 1.0 - np.exp(-self.Hc).mean(1)         # detection CDF of a uniform target (per sweep-second)

    def times(self, eta: float = 1.0) -> np.ndarray:
        """(n_pts, n_draw) detection sweep-times in s (inf if never within T)."""
        if self.n_det == 0:
            return self.tdet
        out = np.empty_like(self.E)
        rng = np.empty_like(self.E)
        Hm = self.Hc * eta
        cols = np.arange(Hm.shape[1])
        for k in range(self.E.shape[1]):
            idx = np.array([np.searchsorted(Hm[:, i], self.E[i, k]) for i in range(Hm.shape[1])])
            out[:, k] = np.where(idx < self.T, idx + 1.0, np.inf)
            rng[:, k] = self.Rdet[np.minimum(idx, self.T - 1), cols]
        self.last_range = rng
        return out

    def cdf(self, eta: float = 1.0) -> np.ndarray:
        if self.n_det == 0:
            return self.F
        return 1.0 - np.exp(-self.Hc * eta).mean(1)


# ------------------------------------------------------------------------------------------------ predictor
def camera_sweep_width(scn: Scenario) -> float:
    r_c = scn.W_C / 2.0
    x = np.linspace(0, r_c, 64)
    return float(2 * np.trapezoid(los_prob(x, scn.mu, scn.c_los), x)) if r_c > 0 else 0.0


def team_samples(scn: Scenario, team: Team, prm: Params, fld: DetectorField, _cache: dict | None = None):
    """Per-target completion-time samples (n_pts, n_draw) and components."""
    v, L = scn.v, scn.L
    frac = scn.A / (L * L)
    r_c = max(scn.W_C / 2.0, 1e-3)
    # camera channel
    if team.n_cam > 0:
        Phi = prm.g * team.n_cam * camera_sweep_width(scn) * v
        a = (corner_area(fld.d, L) - corner_area(np.array([r_c]), L)[0]) * frac
        tC = np.maximum(np.maximum(a, 0) / Phi, np.maximum(fld.d - r_c, 0) / v)
    else:
        tC = np.full(fld.d.shape, np.inf)
    tC = np.broadcast_to(tC[:, None], fld.E.shape)
    if team.n_det == 0:
        return tC, dict(tC=tC)
    key = ("t", id(fld), prm.eta_S)
    if _cache is not None and key in _cache:
        tD, F, rD = _cache[key]
    else:
        tD, F = fld.times(prm.eta_S), fld.cdf(prm.eta_S)
        rD = fld.last_range
        if _cache is not None:
            _cache[key] = (tD, F, rD)
    N = scn.K + scn.n_false()
    h_loc = TAU_DWELL + prm.A_r / (2.0 * r_c * v)
    T = len(F)
    idx = np.clip(np.where(np.isfinite(tD), tD, T) - 1, 0, T - 1).astype(int)
    if team.n_X > 0 and team.n_C == 0:                  # combos self-confirm (sweep stalls)
        # v4: the confirming camera is the nearer of the detecting combo (range rD) and the nearest other camera
        # (xi sqrt(A / n_cam)). Fluid time-sharing: confirm work has priority ("investigate immediately", Stone &
        # Stanshine); robots busy confirming do not sweep, so sweep progress s lags real time t. While the first
        # detector pass is incomplete each cue costs an out-and-back detour (the combo resumes its sweep: T12
        # idle-capability rule); after it, cues are toured (BHH spacing). The mission-ending cue costs a one-way leg.
        d_conf = np.minimum(rD, prm.xi * math.sqrt(scn.A / team.n_cam))
        dbar = float(np.mean(d_conf[np.isfinite(tD)])) if np.isfinite(tD).any() else 0.0
        h_sweep = h_loc + 2.0 * dbar / v
        h_tour = h_loc + min(dbar, BETA_NN * math.sqrt(scn.A / max(N, 1.0))) / v
        n = team.n_X
        treal = np.empty(T)
        Qs = np.empty(T)
        sp, Q, t, k = 0.0, 0.0, 0.0, 0
        Fpad = np.concatenate([[0.0], F])
        while k < T and t < 4 * T:
            t += 1.0
            served = min(Q, float(n))
            Q -= served
            s_new = sp + (n - served) / n
            i0, i1 = int(sp), int(s_new)
            f0 = Fpad[min(i0, T)] + (sp - i0) * (Fpad[min(i0 + 1, T)] - Fpad[min(i0, T)])
            f1 = Fpad[min(i1, T)] + (s_new - i1) * (Fpad[min(i1 + 1, T)] - Fpad[min(i1, T)])
            Q += N * (f1 - f0) * (h_sweep if sp < fld.cover_time else h_tour)
            while k < T and k + 1 <= s_new:
                treal[k], Qs[k] = t, Q
                k += 1
            sp = s_new
        if k < T:
            treal[k:], Qs[k:] = np.inf, 0.0
        h = h_sweep
        tS = np.where(np.isfinite(tD), treal[idx] + Qs[idx] / n + h_loc + d_conf / v, np.inf)
    else:                                               # split: n_C confirmers, FIFO fluid queue
        nC = max(team.n_C, 1)
        trav = min(prm.xi * math.sqrt(scn.A / nC), BETA_NN * math.sqrt(scn.A / max(N, 1.0)))
        h = h_loc + trav / v
        arr = N * np.diff(np.concatenate([[0.0], F])) * h
        S = np.cumsum(arr - nC)
        Q = S - np.minimum(np.minimum.accumulate(S), 0.0)
        tS = np.where(np.isfinite(tD), tD + Q[idx] / nC + h, np.inf)
    return np.minimum(tC, tS), dict(tC=tC, tS=tS, h=h)


def restricted_mean_ttf(samples: np.ndarray, K: int, t_max: float, seed: int = 11) -> float:
    """E[min(max of K independent targets, t_max)] by pairing shuffled samples (CRN)."""
    x = samples.ravel()
    rng = np.random.default_rng(seed)
    m = x.copy()
    for _ in range(K - 1):
        m = np.maximum(m, x[rng.permutation(x.size)])
    return float(np.minimum(m, t_max).mean())


def predict(scn: Scenario, team: Team, prm: Params, fld: DetectorField | None = None, cache=None) -> float:
    fld = fld or DetectorField(scn, team.n_det)
    s, _ = team_samples(scn, team, prm, fld, cache)
    return restricted_mean_ttf(s, scn.K, scn.t_max)


# ------------------------------------------------------------------------------------------------ air forecasts helpers
def air_detector(r50: float, frame_s: float = 1.0, half_fov_deg: float = 28.5, p_fa: float = 0.3,
                 pd_max: float = 0.95) -> Detector:
    """Thermal imager as a cueing detector: per-frame logistic P_d (slope 0.1 r50), frame-rate hazard (no scan
    latency), forward FOV. ASSUMPTION: logistic shape; r50 from AIRCAL thermal_range."""
    return Detector(pd_max=pd_max, r50=r50, slope=0.1 * r50, r_max=2.0 * r50, r_min=0.5, period=frame_s,
                    half_fov=math.radians(half_fov_deg), pos_err_frac=0.02, p_fa=p_fa)


# ------------------------------------------------------------------------------------------------ wave-2b fit / score
import csv as _csv
import json as _json
import os as _os

DOCS = _os.path.expanduser("~/lumen/docs/experiments")
OUT = _os.path.join(DOCS, "THEORY2")
TEAMS = ["4 LC", "3 LC + 1 S_lo", "2 LC + 2 S_lo", "3 SC_lo", "4 SC_lo", "1 S_lo + 2 LC", "3 LC"]
EQUAL_USD = ["4 LC", "3 LC + 1 S_lo", "2 LC + 2 S_lo", "3 SC_lo"]
SPLITS = {"A": (lambda c: c["clutter"] in (0.0, 2.0), lambda c: c["clutter"] == 0.5),
          "B": (lambda c: c["occ"] == "open", lambda c: c["occ"] == "w12")}


def load_wave2b(path=None):
    """Conditions from WAVE2B/t12_cells.csv (cross-fitted best arm): measured TTF, original T12 prediction."""
    path = path or _os.path.join(DOCS, "WAVE2B", "t12_cells.csv")
    conds = {}
    for r in _csv.DictReader(open(path)):
        if r["selection"] != "crossfit_best_arm":
            continue
        k = (r["band"], float(r["map_m"]), float(r["clutter"]), r["occ"])
        c = conds.setdefault(k, dict(band=k[0], map_m=k[1], clutter=k[2], occ=k[3], A=float(r["A"]),
                                     W_C=float(r["W_C"]), meas={}, t12={}))
        c["meas"][r["team"]] = float(r["T_meas"])
        c["t12"][r["team"]] = float(r["T_pred"])
    los = _json.load(open(_os.path.join(OUT, "los_mu_w12.json")))
    for c in conds.values():
        h = 0.5 if (c["band"] in ("murky", "very_turbid") and c["map_m"] <= 40) else 1.0
        c["h"] = h
        mu = cl = 0.0
        if c["occ"] == "w12":
            e = los[f"{int(c['map_m'])}|{h}"]
            mu, cl = e["mu"], e["c"]
        c["scn"] = Scenario(L=c["map_m"], A=c["A"], W_C=c["W_C"], clutter=c["clutter"], mu=mu, c_los=cl)
    return [conds[k] for k in sorted(conds)]


class Model:
    def __init__(self, conds):
        self.conds = conds
        self.fields, self.cache = {}, {}

    def field(self, c, n_det):
        k = (c["map_m"], c["occ"], c["h"], n_det)
        if k not in self.fields:
            self.fields[k] = DetectorField(c["scn"], n_det)
        return self.fields[k]

    def predict_cond(self, c, prm):
        out = {}
        for t in TEAMS:
            tm = parse_team(t)
            out[t] = predict(c["scn"], tm, prm, self.field(c, tm.n_det), self.cache)
        return out

    def loss(self, prm, conds):
        e = []
        for c in conds:
            p = self.predict_cond(c, prm)
            e += [(math.log(p[t]) - math.log(c["meas"][t])) ** 2 for t in TEAMS]
        return float(np.mean(e))


def fit(model, conds):
    """Coarse grid then Nelder-Mead on (log g, log(A_r + 0.1), log xi)."""
    best = (math.inf, None)
    for g in np.geomspace(0.6, 2.0, 5):
        for a in np.concatenate([[0.0], np.geomspace(2, 128, 5)]):
            for xi in np.geomspace(0.1, 0.8, 4):
                prm = Params(g, a, xi)
                L = model.loss(prm, conds)
                if L < best[0]:
                    best = (L, prm)
    from scipy.optimize import minimize

    def unpack(x):
        return Params(math.exp(x[0]), max(math.exp(x[1]) - 0.1, 0.0), math.exp(x[2]))

    b = best[1]
    r = minimize(lambda x: model.loss(unpack(x), conds), [math.log(b.g), math.log(b.A_r + 0.1), math.log(b.xi)],
                 method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=300))
    return unpack(r.x), float(r.fun)


def score(conds, preds, label):
    """preds: list of {team: T} aligned with conds."""
    from scipy.stats import spearmanr
    hit, rho, reg, le = [], [], [], []
    for c, p in zip(conds, preds):
        m = c["meas"]
        pe = min(EQUAL_USD, key=lambda t: p[t])
        me = min(EQUAL_USD, key=lambda t: m[t])
        hit.append(int(pe == me))
        reg.append(m[pe] / m[me])
        rho.append(spearmanr([p[t] for t in TEAMS], [m[t] for t in TEAMS]).statistic)
        le += [(math.log(min(p[t], 1800.0)) - math.log(m[t])) ** 2 for t in TEAMS]
    return dict(model=label, n_cond=len(conds), top1_equal_usd=float(np.mean(hit)),
                spearman_mean=float(np.nanmean(rho)), regret_gmean=float(np.exp(np.mean(np.log(reg)))),
                regret_max=float(max(reg)), log_rmse=float(math.sqrt(np.mean(le))))


def baselines(conds_all, held):
    """always-3-SC_lo, nearest cell (split-specific rule), original T12."""
    idx = {(c["band"], c["map_m"], c["clutter"], c["occ"]): c for c in conds_all}
    out = {}
    out["always_3SC_lo"] = [{t: (1.0 if t == "3 SC_lo" else 2.0 + i) for i, t in enumerate(TEAMS)} for _ in held]
    nn = []
    for c in held:
        if c["clutter"] == 0.5:
            k = (c["band"], c["map_m"], 0.0, c["occ"])
        else:
            k = (c["band"], c["map_m"], c["clutter"], "open")
        nn.append(dict(idx[k]["meas"]))
    out["nearest_cell"] = nn
    out["T12_original"] = [c["t12"] for c in held]
    return out


def noise_ceiling(conds):
    """Fold-0 seeds predict fold-1 winner (and vice versa) using raw wave-2b rows (cross-fitted best arm)."""
    try:
        import sys
        from lumen.experiments import wave2b_analyze as W
        D = W.Data(W.read_rows(W.EVAL_DIR))
        best, _ = W.best_arm_series(D)
    except Exception as e:                              # raw rows not available
        return {"error": repr(e)[:200]}
    hit, reg = [], []
    for c in conds:
        cond = (c["band"], c["map_m"], c["clutter"], c["occ"])
        f = {fo: {t: np.mean([v for s, v in best[cond + (t,)].items() if W.FOLD[s] == fo]) for t in EQUAL_USD}
             for fo in (0, 1)}
        for a, b in ((0, 1), (1, 0)):
            pa, pb = min(f[a], key=f[a].get), min(f[b], key=f[b].get)
            hit.append(int(pa == pb))
            reg.append(f[b][pa] / f[b][pb])
    return dict(top1_equal_usd_half_vs_half=float(np.mean(hit)), regret_gmean=float(np.exp(np.mean(np.log(reg)))),
                note="8-seed half predicts the other 8-seed half; an upper reference for any predictor scored on "
                     "16-seed means (which are less noisy, so the true ceiling is somewhat higher)")


# ------------------------------------------------------------------------------------------------ forecasts
WATER_COST = {"LC": 10844.0, "S_lo": 13194.0, "SC_lo": 13694.0}
WATER_WC_80 = {"clear": 10.03, "turbid": 3.892, "murky": 1.736, "very_turbid": 1.0}    # planner W_C at h = 1 m


def team_cost(team: str, costs: dict) -> float:
    return sum(int(p.split()[0]) * costs[p.split()[1]] for p in team.split("+"))


def _winner_rows(preds: dict, equal: list, costs: dict, anchor="4 LC"):
    eq = sorted(equal, key=lambda t: preds[t])
    best = eq[0]
    return dict(pred_equal_usd_winner=best, pred_runner_up=eq[1], margin_runner_over_winner=preds[eq[1]] / preds[best],
                ratio_anchor_over_winner=preds[anchor] / preds[best],
                usd={t: team_cost(t, costs) for t in preds})


def forecast_water_long(prm: Params, maps=(120.0, 160.0), clutters=(0.0, 0.5, 2.0), occs=("open", "w12")):
    los = _json.load(open(_os.path.join(OUT, "los_mu_w12.json")))
    rows = []
    for L in maps:
        for occ in occs:
            e = los.get(f"{int(L)}|1.0", {}) if occ == "w12" else {}
            free = e.get("free_frac", 1.0) if occ == "w12" else ((L - 2) / L) ** 2
            fields = {}
            for b, wc in WATER_WC_80.items():
                for cl in clutters:
                    scn = Scenario(L=L, A=L * L * free, W_C=wc, clutter=cl, mu=e.get("mu", 0.0), c_los=e.get("c", 0.0),
                                   t_max=3600.0)
                    preds = {}
                    for t in TEAMS:
                        tm = parse_team(t)
                        if tm.n_det not in fields:
                            fields[tm.n_det] = DetectorField(scn, tm.n_det)
                        preds[t] = predict(scn, tm, prm, fields[tm.n_det], {})
                    spl = ["4 LC", "3 LC + 1 S_lo", "2 LC + 2 S_lo"]
                    bs = min(spl, key=preds.get)
                    rows.append(dict(domain="water", band=b, map_m=L, clutter=cl, occ=occ, t_max=3600.0,
                                     pred_ttf_restricted_mean=preds,
                                     camera_fraction_best_4robot_split={"4 LC": 1.0, "3 LC + 1 S_lo": .75,
                                                                        "2 LC + 2 S_lo": .5}[bs],
                                     **_winner_rows(preds, EQUAL_USD, WATER_COST)))
    return rows


AIR = {
    # costs: docs/design/cost_model.yaml; speeds/ranges: domain YAMLs + AIRCAL-F0 (C_L 0.02); thermal r50 from
    # photometry.calib.thermal_range; camera W_C = 0.85 * 2 r_h sin(fov/2) (water W_C / r50 ratio transferred)
    "swarm": dict(L=40.0, v=0.45, t_max=1800.0, clutter=1.0, cam_fov=90.0, H_cam=0.0, H_th=0.0,
                  cam_r50={"dark": 60.0, "smoke": 4.34, "dense_smoke": 2.80}, th_r50={"dark": 49.0, "smoke": 49.0,
                                                                                    "dense_smoke": 49.0},
                  th_pfa=0.25, radar=dict(pd_max=0.6, r50=7.0, slope=1.5, r_max=15.0, half_fov=60.0, p_fa=0.2),
                  costs={"LC": 675.0, "T": 725.0, "TC": 895.0, "R": 715.0},
                  equal=["4 LC", "3 TC", "1 T + 3 LC", "2 T + 2 LC", "3 T + 1 LC", "2 R + 2 LC"],
                  sub=["3 LC", "2 LC", "1 T + 1 LC", "2 TC"]),
    "drone": dict(L=200.0, v=5.0, t_max=1200.0, clutter=0.05, cam_fov=60.0, H_cam=10.0, H_th=30.0,
                  cam_r50={"dark": 124.7, "fog": 11.94, "smoke": 21.5}, th_r50={"dark": 58.8, "fog": 58.8,
                                                                             "smoke": 58.8},
                  th_pfa=0.3, radar=dict(pd_max=0.6, r50=12.0, slope=3.0, r_max=30.0, half_fov=60.0, p_fa=0.2),
                  costs={"LC": 2479.0, "T": 2000.0, "TC": 2699.0, "R": 1990.0},
                  equal=["4 LC", "4 TC", "2 T + 2 LC", "4 T + 1 LC", "2 R + 2 LC"],
                  sub=["3 LC", "2 TC", "2 LC + 1 T", "1 LC + 2 T", "1 LC + 2 R"]),
}


def forecast_air(prm: Params):
    rows = []
    for dom, a in AIR.items():
        L = a["L"]
        for band, r50 in a["cam_r50"].items():
            r_h = math.sqrt(max(r50 ** 2 - a["H_cam"] ** 2, 0.0))
            W_C = 0.85 * 2 * r_h * math.sin(math.radians(a["cam_fov"] / 2))
            rt = math.sqrt(max(a["th_r50"][band] ** 2 - a["H_th"] ** 2, 1.0))
            dets = {"T": air_detector(rt, half_fov_deg=28.5, p_fa=a["th_pfa"]),
                    "R": Detector(pd_max=a["radar"]["pd_max"], r50=a["radar"]["r50"], slope=a["radar"]["slope"],
                                  r_max=a["radar"]["r_max"], r_min=0.5, period=1.0,
                                  half_fov=math.radians(a["radar"]["half_fov"]), pos_err_frac=0.05,
                                  p_fa=a["radar"]["p_fa"])}
            preds, fields = {}, {}
            for t in a["equal"] + a["sub"]:
                kind = "R" if " R" in t else "T"
                det = dets[kind]
                scn = Scenario(L=L, A=L * L, W_C=W_C, v=a["v"], clutter=a["clutter"], det=det, t_max=a["t_max"])
                tm = parse_team(t)
                k = (kind, tm.n_det)
                if k not in fields:
                    fields[k] = DetectorField(scn, tm.n_det)
                preds[t] = predict(scn, tm, prm, fields[k], {})
            rows.append(dict(domain=dom, band=band, map_m=L, clutter=a["clutter"], occ="open", t_max=a["t_max"],
                             camera_r50_m=r50, camera_horizontal_m=r_h, W_C=W_C, thermal_horizontal_r50_m=rt,
                             thermal_koopman_W=koopman_W(dets["T"], a["v"]), pred_ttf_restricted_mean=preds,
                             equal_usd_panels=a["equal"], **_winner_rows(preds, a["equal"], a["costs"])))
    return rows


# ------------------------------------------------------------------------------------------------ main
def _write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = _csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def main():
    import hashlib
    import time
    conds = load_wave2b()
    M = Model(conds)
    score_rows, split_params = [], {}
    for name, (fs, vs) in SPLITS.items():
        F = [c for c in conds if fs(c)]
        V = [c for c in conds if vs(c)]
        prm, L = fit(M, F)
        split_params[name] = dict(vars(prm), fit_loss=L)
        score_rows.append(dict(split=name, side="fit", **score(F, [M.predict_cond(c, prm) for c in F], "T12b")))
        score_rows.append(dict(split=name, side="heldout", **score(V, [M.predict_cond(c, prm) for c in V], "T12b")))
        for k, pp in baselines(conds, V).items():
            score_rows.append(dict(split=name, side="heldout", **score(V, pp, k)))
        print(name, prm, flush=True)
    prm, L = fit(M, conds)
    allp = [M.predict_cond(c, prm) for c in conds]
    score_rows.append(dict(split="all", side="in-sample", **score(conds, allp, "T12b")))
    score_rows.append(dict(split="all", side="in-sample", **score(conds, [c["t12"] for c in conds], "T12_original")))
    _write_csv(_os.path.join(OUT, "scores.csv"), score_rows)
    cells = []
    for c, p in zip(conds, allp):
        for t in TEAMS:
            cells.append(dict(band=c["band"], map_m=c["map_m"], clutter=c["clutter"], occ=c["occ"], team=t,
                              T_meas=c["meas"][t], T12b_pred=p[t], T12_pred=c["t12"][t],
                              log_err_T12b=math.log(p[t] / c["meas"][t])))
    _write_csv(_os.path.join(OUT, "t12b_cells.csv"), cells)
    nc = noise_ceiling(conds)
    sha = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    summary = dict(written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), code_sha256=sha,
                   params_all=vars(prm), loss_all=L, split_params=split_params, noise_ceiling=nc)
    _json.dump(summary, open(_os.path.join(OUT, "summary.json"), "w"), indent=1)
    fc = dict(written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), status="PRE-REGISTERED forecasts",
              model="lumen/theory/t12b.py", code_sha256=sha, params_frozen=vars(prm),
              scoring="restricted mean TTF E[min(TTF, t_max)], K = 2 targets; teams scored per cell as in WAVE2B",
              water_long=forecast_water_long(prm), air=forecast_air(prm))
    _json.dump(fc, open(_os.path.join(OUT, "forecasts.json"), "w"), indent=1)
    _figure(cells)
    print(_json.dumps(summary, indent=1))


def _figure(cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    cols = dict(zip(TEAMS, ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3"]))
    for ax, key, ttl in ((axs[0], "T12_pred", "T12 (original)"), (axs[1], "T12b_pred", "T12b (all-cell fit)")):
        for t in TEAMS:
            rr = [r for r in cells if r["team"] == t]
            ax.scatter([min(r[key], 4000) for r in rr], [r["T_meas"] for r in rr], s=14, color=cols[t], label=t)
        ax.plot([20, 3000], [20, 3000], "k--", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(ttl); ax.set_xlabel("predicted TTF (s)")
    axs[0].set_ylabel("measured restricted-mean TTF (s)")
    axs[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(_os.path.join(OUT, "fig_t12b.png"), dpi=130)


if __name__ == "__main__":
    main()
