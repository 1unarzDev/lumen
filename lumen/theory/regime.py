r"""Dimensionless regime map for sensor composition (GEN-THEORY, D0053/D0054, 2026-12-02).

Question: when does a detect->confirm team (wide cheap detector + camera-light confirmers) beat a camera-only team,
expressed in a few physical ratios that transfer across environments (water families, air domains) and sensors
(scanning sonar, FLS, side-scan, thermal, radar)?

STATUS LABELS: [known] textbook result; [derived] follows from stated assumptions without fitting; [empirical] fitted.

ELEMENTARY RATIOS (inputs; all physical, no outcome data)
  rho_W  = W_S(mu, c) / W_C(mu, c)         effective detector/camera sweep-width ratio (~ r_S / r_C, LOS-compressed;
                                            T11 law P_los = exp(-c - mu r) [known form, measured per family])
  Lam    = kappa A / (n_S W_S v tau)        map area in detector-latency areas; tau = point-blank detection latency
                                            (scan period / -ln(1 - p_max); Ping360 20.5 s, frame imagers ~0.3 s)
                                            small Lam => latency-bound (why 40 m murky maps lose, SONARSWEEP)
  Gam    = N_cue h / (n_cam T_ref)          confirm load: cue count (targets + mine-like clutter) x confirm cost per
                                            cue (dwell + re-acquisition A_r / (2 r_C v) + travel) / camera search time
  zeta   = h / T_ref                        single-confirm overhead (re-acquisition at tiny r_C)
  cost   = team $ / anchor $                enters through team size at equal $ (1 S_lo + 2 LC = 80 % of 4 LC)
TWO MAP AXES [derived]
  X = T_ref / T_S      detection advantage = (n_S rho_W / (4 g)) * Lam / (1 + Lam)  (+ transit floor)
  Y = (b T_Q + c h) / T_ref = b Gam + c zeta        confirm burden
  Pipeline H_pipe = 1 / (a / X + Y); camera channel of the hetero team adds in rate (cameras search while idle).
  WIN RULE: hetero beats camera-only iff  a / X + Y < 1 + (camera-channel credit)  ~  a / X + b Gam + c zeta < 1.
  a, b, c [empirical] O(1) shape coefficients fitted on wave-2b (=1 would make the law fully derived).
  T_ref = kappa A / (g 4 W_C v) (4 camera robots; kappa = K/(K+1) expected max of K uniform targets [known]);
  g, A_r, xi frozen from T12b (THEORY2) -- not refitted here.
  Censoring: restricted mean of an exponential-like time, E[min(T, t_max)] = t_max (1 - exp(-T / t_max)) [known].

Outputs (docs/experiments/GEN-THEORY/): regime_fit.json, regime_points.csv, sonarsweep_scores.csv,
sonarsweep_pred.csv, family_los.csv, forecasts_D0053.json, fig_regime_map.png.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, replace

import numpy as np

from . import t12b
from .t12b import Detector, Params, Scenario, koopman_W, mean_detection_range, parse_team

DOCS = os.path.expanduser("~/lumen/docs/experiments")
OUT = os.path.join(DOCS, "GEN-THEORY")
T12B_FROZEN = Params(g=1.1165249059889655, A_r=22.505338626278622, xi=0.3284362508876014, eta_S=1.0)
P_MINE = 0.45
FIT_TEAMS = ["3 LC + 1 S_lo", "2 LC + 2 S_lo", "1 S_lo + 2 LC", "3 SC_lo", "4 SC_lo"]   # pre-declared, vs 4 LC
REF = "4 LC"


# ------------------------------------------------------------------------------------------------ physics pieces
def latency(det: Detector) -> float:
    """Point-blank mean detection latency (s): one revolution/frame per `period`, p_max per revolution [derived]."""
    return det.period / -math.log(max(1.0 - det.pd_max, 1e-9)) if det.period > 1.0 else \
        1.0 / -math.log(max(1.0 - det.pd_max, 1e-9))


def restricted(T: float, t_max: float) -> float:
    """E[min(X, t_max)] for exponential X with mean T [known]."""
    return t_max * (1.0 - math.exp(-T / t_max)) if math.isfinite(T) else t_max


_KW_CACHE: dict = {}


def det_width(det: Detector, v: float, mu: float, c: float) -> float:
    k = (det, v, round(mu, 5), round(c, 5))
    if k not in _KW_CACHE:
        _KW_CACHE[k] = koopman_W(det, v, mu, c, n_x=201)
    return _KW_CACHE[k]


def sidescan_width(r50: float, slope: float, pd_max: float, swath: float, gap: float) -> float:
    """Lateral-range-curve width of a side-scan pair, one look per pass [known: Koopman lateral range curve]."""
    x = np.linspace(gap, swath, 400)
    return float(2 * np.trapezoid(pd_max / (1 + np.exp((x - r50) / slope)), x))


@dataclass
class Cond:
    L: float
    A: float
    W_C: float                  # planner camera sweep width, open (m) = 2 r_C
    clutter: float = 0.0        # objects / 100 m^2
    mu: float = 0.0
    c: float = 0.0
    det: Detector = t12b.PING360
    W_S: float | None = None    # override (side-scan); else Koopman from det
    tau: float | None = None    # override latency
    fa_mult: float = 1.0
    v: float = 0.75
    K: int = 2
    t_max: float = 1800.0
    label: str = ""
    los: str = "static"         # 'static' (T12b: P_los(r) on every look) | 'moving' (T11 moving-sensor extinction)


def effective_los(cd: Cond):
    """(mu, c) seen by a sensor. static: measured pair law; moving: T11 m = 0.5 mu (mu a)^0.45, a = 0.5 m, c = 0
    (a moving observer is hidden only if occluders cover the whole chord of vantages) [semi-empirical, T11]."""
    if cd.los == "moving":
        from .t11_occlusion import moving_extinction
        return moving_extinction(cd.mu, 0.5), 0.0
    return cd.mu, cd.c


def regime_vars(cd: Cond, team: str, prm: Params = T12B_FROZEN) -> dict:
    """Elementary ratios, map axes and component times for one (condition, team) [derived]."""
    tm = parse_team(team)
    kap = cd.K / (cd.K + 1.0)
    mu, cc = effective_los(cd)
    scn = Scenario(L=cd.L, A=cd.A, W_C=cd.W_C, mu=mu, c_los=cc, v=cd.v)
    W_Ce = t12b.camera_sweep_width(scn)
    W_Se = cd.W_S if cd.W_S is not None else det_width(cd.det, cd.v, mu, cc)
    if cd.W_S is not None and (mu > 0 or cc > 0):            # side-scan: LOS-average the lateral curve
        W_Se = cd.W_S * math.exp(-cc) * (1 - math.exp(-mu * cd.W_S / 2)) / max(mu * cd.W_S / 2, 1e-9)
    tau = cd.tau if cd.tau is not None else latency(cd.det)
    r_c = max(cd.W_C / 2.0, 1e-3)
    T_ref = kap * cd.A / (prm.g * 4 * W_Ce * cd.v)
    out = dict(W_Ce=W_Ce, W_Se=W_Se, tau=tau, T_ref=T_ref, rho_W=W_Se / max(W_Ce, 1e-9), L_over_rS=cd.L / cd.det.r50,
               r_S_over_r_C=cd.det.r50 / r_c, mu_rS=mu * cd.det.r50, mu_rC=mu * r_c)
    if tm.n_det == 0:
        T_cam = T_ref * 4.0 / tm.n_cam
        out.update(T_team=T_cam, X=0.0, Y=0.0, Lam=0.0, Gam=0.0, zeta=0.0, T_S=math.inf, T_Q=0.0, h=0.0)
        return out
    q = min(1.0, cd.det.p_fa * cd.fa_mult)
    N = cd.K + q * cd.clutter * cd.A / 100.0
    n_cam = max(tm.n_cam, 1)
    d = min(prm.xi * math.sqrt(cd.A / n_cam), t12b.BETA_NN * math.sqrt(cd.A / max(N, 1.0)))
    h = t12b.TAU_DWELL + prm.A_r / (2 * r_c * cd.v) + d / cd.v
    if tm.n_C == 0:                                            # combos: out-and-back detour per cue
        rbar = min(mean_detection_range(cd.det, mu, cc), prm.xi * math.sqrt(cd.A / n_cam)) \
            if cd.W_S is None else min(cd.W_S / 4, prm.xi * math.sqrt(cd.A / n_cam))
        h = t12b.TAU_DWELL + prm.A_r / (2 * r_c * cd.v) + 2 * rbar / cd.v
    Lam = kap * cd.A / (tm.n_det * W_Se * cd.v * tau)
    T_S = tau + kap * max(cd.A / (tm.n_det * W_Se * cd.v), max(cd.L - cd.det.r50, 0.0) / cd.v)
    T_Q = N * h / n_cam
    out.update(Lam=Lam, Gam=T_Q / T_ref, zeta=h / T_ref, X=T_ref / T_S, T_S=T_S, T_Q=T_Q, h=h, N_cue=N,
               n_cam=tm.n_cam, n_det=tm.n_det)
    return out


def predict_H(rv: dict, coef, t_max: float = 1800.0) -> float:
    """H = T_ref / T_team (restricted means). coef = (a, b, c)."""
    a, b, c = (tuple(coef) + (0.0,))[:3]
    if rv["X"] == 0.0:
        return restricted(rv["T_ref"], t_max) / restricted(rv["T_team"], t_max)
    T_P = a * rv["T_S"] + b * rv["T_Q"] + c * rv["h"]
    u = min(0.95, b * rv["T_Q"] / T_P)                       # camera time spent confirming
    T_cam = rv["T_ref"] * 4.0 / rv["n_cam"] / (1.0 - u)
    T_team = 1.0 / (1.0 / T_cam + 1.0 / T_P)                # independent channels: rates add [derived approx]
    return restricted(rv["T_ref"], t_max) / restricted(T_team, t_max)


def win_margin(rv: dict, coef) -> float:
    """a/X + b Gam + c zeta (pipeline-only win rule: < 1 => hetero wins without camera credit)."""
    a, b, c = (tuple(coef) + (0.0,))[:3]
    return a / rv["X"] + b * rv["Gam"] + c * rv["zeta"]


# ------------------------------------------------------------------------------------------------ data
def wave2b_conds():
    """(cond_key, Cond, measured {team: TTF}) from WAVE2B t12_cells (cross-fit best arm) via t12b.load_wave2b."""
    out = []
    for c in t12b.load_wave2b():
        s = c["scn"]
        cd = Cond(L=s.L, A=s.A, W_C=s.W_C, clutter=s.clutter, mu=s.mu, c=s.c_los,
                  label=f"{c['band']}|{int(c['map_m'])}|{c['clutter']}|{c['occ']}")
        out.append((c, cd, c["meas"]))
    return out


def fit_coef(rows):
    """rows: list of (rv, H_meas). Least squares on log H over (log a, log b); c (zeta weight) fixed at 0 -- a free
    c went to 0 on every wave-2b split (single-confirm overhead is already inside T_Q)."""
    from scipy.optimize import minimize

    def loss(x):
        co = tuple(np.exp(x))
        return float(np.mean([(math.log(predict_H(rv, co)) - math.log(H)) ** 2 for rv, H in rows]))

    best = min(((loss(np.log([a, b])), (a, b)) for a in (.5, 1, 2, 4) for b in (.25, .5, 1, 2)))
    r = minimize(loss, np.log(best[1]), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-7, maxiter=600))
    return tuple(float(v) for v in np.exp(r.x)), float(r.fun)


def score_H(pred, meas, verdicts=None):
    from scipy.stats import spearmanr
    p, m = np.log(np.asarray(pred)), np.log(np.asarray(meas))
    out = dict(n=len(p), log_rmse=float(np.sqrt(np.mean((p - m) ** 2))), bias=float(np.mean(p - m)),
               spearman=float(spearmanr(p, m).statistic), sign_acc=float(np.mean((p > 0) == (m > 0))))
    if verdicts is not None:
        dec = [i for i, v in enumerate(verdicts) if v in ("MATERIAL", "SMALL", "HARMFUL")]
        out["n_decisive"] = len(dec)
        out["sign_acc_decisive"] = float(np.mean([(p[i] > 0) == (verdicts[i] != "HARMFUL") for i in dec])) \
            if dec else float("nan")
    return out


def sonarsweep_rows(fa_mode="all", team="1 S_lo + 2 LC"):
    path = os.path.join(DOCS, "SONARSWEEP", "cells.csv")
    return [r for r in csv.DictReader(open(path)) if r["team"] == team and r["fa_mode"] == fa_mode]


def sweep_det(r50: float) -> Detector:
    return replace(t12b.PING360, r50=r50, slope=r50 / 4.0)


# ------------------------------------------------------------------------------------------------ family LOS
def measure_family_los(seeds=range(6), sizes=(40.0, 80.0)):
    """(mu, c) of the Boolean LOS law on scene.py generators at their default occlusion knob (and a high one)."""
    from ..world import scene as S
    from .t11_occlusion import los_extinction
    specs = [("wreck_field", {}), ("harbour", {}), ("harbour", {"n_hulls": 10}), ("cave", {}),
             ("cave", {"fill": 0.40}), ("rooms", {"room_m": 8.0}), ("rooms", {"room_m": 16.0})]
    rows = []
    for gen, kw in specs:
        for L in sizes:
            mus, cs, ff = [], [], []
            for sd in seeds:
                rng = np.random.default_rng(1000 + sd)
                n = int(L)
                occ = S._largest_component(S.GENERATORS[gen](rng, n, n, 1.0, **kw))
                mu, c = los_extinction(occ, 1.0, n_pairs=6000, r_max=min(30.0, L / 2), seed=sd, return_intercept=True)
                if math.isfinite(mu):
                    mus.append(mu), cs.append(c), ff.append(float((~occ).mean()))
            rows.append(dict(generator=gen, knob=json.dumps(kw), map_m=L, mu=float(np.mean(mus)),
                             mu_sd=float(np.std(mus)), c=float(np.mean(cs)), free_frac=float(np.mean(ff)),
                             n_seeds=len(mus)))
    return rows


def measure_waterenv_los(seeds=range(3), sizes=(40.0, 80.0), levels=("L0", "L1", "L2", "L3", "L4")):
    """(mu, c) of the LOS law on GEN-WATERENV generators (lumen/world/water_extra.py), measured with that module's own
    los_curve + fit_los_law. 'binary' = occluders only; 'env' = what Env applies (LOS x target-cell kelp tau)."""
    from ..world import water_extra as WX
    sha = hashlib.sha256(open(WX.__file__, "rb").read()).hexdigest()
    rows = []
    for fam in WX.WATER_EXTRA_FAMILIES:
        for lv in levels:
            for L in sizes:
                acc = {k: [] for k in ("mu", "c", "mu_env", "c_env", "ff", "tau_t")}
                for sd in seeds:
                    sc = WX.make_water_scene(fam, 500 + sd, size_m=L, level=lv)
                    for mode, km, kc in (("binary", "mu", "c"), ("env", "mu_env", "c_env")):
                        f = WX.fit_los_law(*WX.los_curve(sc, r_max=min(30.0, L / 2), n_pairs=12000, mode=mode, seed=sd))
                        acc[km].append(f["mu"]), acc[kc].append(f["c"])
                    acc["ff"].append(float((~sc.occ).mean()))
                    tr = np.asarray(sc.transmission)
                    acc["tau_t"].append(float((tr * sc.prior).sum()))
                m = {k: float(np.nanmean(v)) for k, v in acc.items()}
                rows.append(dict(family=fam, level=lv, map_m=L, mu=m["mu"], c=m["c"], mu_env=m["mu_env"],
                                 c_env=m["c_env"], free_frac=m["ff"], prior_mean_target_tau=m["tau_t"],
                                 clutter_default=WX.CLUTTER_DEFAULT[fam], n_seeds=len(seeds), water_extra_sha256=sha))
    return rows


def load_genwaterenv_los():
    """GEN-WATERENV's own published LOS fits (los_fits.csv + indices.csv occ_frac), if present. Returns rows shaped
    like measure_waterenv_los (mu_env/c_env = binary fit; kelp also gets a 'path' row: kelp optical depth along the
    ray, the physical model) and the files' sha256."""
    d = os.path.join(DOCS, "GEN-WATERENV")
    fp, ip = os.path.join(d, "los_fits.csv"), os.path.join(d, "indices.csv")
    if not (os.path.exists(fp) and os.path.exists(ip)):
        return [], {}
    from ..world.water_extra import CLUTTER_DEFAULT
    occ = {(r["family"], r["level"], float(r["size_m"])): float(r["occ_frac"]) for r in csv.DictReader(open(ip))}
    rows = []
    for r in csv.DictReader(open(fp)):
        k = (r["family"], r["level"], float(r["size_m"]))
        fam = r["family"] + ("" if r["mode"] == "binary" else f"[{r['mode']}]")
        rows.append(dict(family=fam, level=r["level"], map_m=k[2], mu_env=float(r["mu"]), c_env=float(r["c"]),
                         free_frac=1.0 - occ.get(k, 0.0), clutter_default=CLUTTER_DEFAULT[r["family"]]))
    shas = {os.path.basename(x): hashlib.sha256(open(x, "rb").read()).hexdigest() for x in (fp, ip)}
    return rows, shas


def forecast_waterenv(coef, sigma, rows):
    """Point forecasts on GEN-WATERENV families x levels (env-mode LOS law; family default clutter)."""
    out = []
    for r in rows:
        for band in ("clear", "turbid", "murky", "very_turbid"):
            cd = water_cond(band, r["map_m"], r["clutter_default"], r["mu_env"], r["c_env"], free_frac=r["free_frac"])
            rec = dict(family=r["family"], level=r["level"], band=band, map_m=r["map_m"], clutter=r["clutter_default"],
                       mu=round(r["mu_env"], 4), c=round(r["c_env"], 3))
            for t, k in (("1 S_lo + 2 LC", "split_1S2LC_vs_4LC"), ("3 SC_lo", "combo_3SC_vs_4LC"),
                         ("2 LC + 2 S_lo", "split_2S2LC_vs_4LC")):
                rec[k] = band_falsifier(predict_H(regime_vars(cd, t), coef), sigma)
            out.append(rec)
    return out


# ------------------------------------------------------------------------------------------------ main
def _w(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def sha_self() -> str:
    return hashlib.sha256(open(__file__, "rb").read()).hexdigest()


def run_fit(los="static"):
    """Fit (a, b) on wave-2b; pre-declared splits A (clutter .5 held out) and B (w12 held out) as THEORY2."""
    data = [(c, replace(cd, los=los), m) for c, cd, m in wave2b_conds()]
    pts, rows_all = [], []
    for c, cd, meas in data:
        for t in FIT_TEAMS:
            rv = regime_vars(cd, t)
            H = meas[REF] / meas[t]
            rows_all.append((rv, H, c))
    splits = {"A": lambda c: c["clutter"] != 0.5, "B": lambda c: c["occ"] == "open"}
    res = {}
    for nm, f in splits.items():
        co, L = fit_coef([(rv, H) for rv, H, c in rows_all if f(c)])
        held = [(rv, H) for rv, H, c in rows_all if not f(c)]
        res[nm] = dict(coef=co, fit_loss=L, heldout=score_H([predict_H(rv, co) for rv, _ in held], [H for _, H in held]))
    co, L = fit_coef([(rv, H) for rv, H, _ in rows_all])
    res["all"] = dict(coef=co, fit_loss=L,
                      insample=score_H([predict_H(rv, co) for rv, _, _ in rows_all], [H for _, H, _ in rows_all]))
    res["unit_coef_insample"] = score_H([predict_H(rv, (1, 1)) for rv, _, _ in rows_all],
                                        [H for _, H, _ in rows_all])
    for (rv, H, c), t in zip(rows_all, [t for _ in data for t in FIT_TEAMS]):
        pts.append(dict(source="wave2b", band=c["band"], map_m=c["map_m"], clutter=c["clutter"], occ=c["occ"],
                        team=t, r50=20.0, fa_mult=1.0, H_meas=H, H_pred=predict_H(rv, co), X=rv["X"], Lam=rv["Lam"],
                        rho_W=rv["rho_W"], Gam=rv["Gam"], zeta=rv["zeta"], margin=win_margin(rv, co),
                        r_S_over_r_C=rv["r_S_over_r_C"], L_over_rS=rv["L_over_rS"], mu_rS=rv["mu_rS"]))
    return res, pts, data


def run_sonarsweep(coef, data, fa_mode="all", team="1 S_lo + 2 LC"):
    """Out-of-sample: SONARSWEEP varies r50 (5-30 m) and FA multiplier (0.5-4) for 1 S_lo + 2 LC vs 4 LC."""
    base = {(c["band"], int(c["map_m"]), float(c["clutter"]), c["occ"]): cd for c, cd, _ in data}
    nominal = {(c["band"], int(c["map_m"]), float(c["clutter"]), c["occ"]): m[REF] / m[team]
               for c, _, m in data}
    preds, pts = [], []
    for r in sonarsweep_rows(fa_mode, team):
        k = (r["band"], int(float(r["map_m"])), float(r["clutter"]), r["occ"])
        cd = replace(base[k], det=sweep_det(float(r["r50"])), fa_mult=float(r["fa_mult"]))
        rv = regime_vars(cd, team)
        Hm = float(r["ratio_of_means"])
        Hp = predict_H(rv, coef)
        preds.append(dict(key=k, r50=float(r["r50"]), fa=float(r["fa_mult"]), H_meas=Hm, H_paired=float(r["H"]),
                          verdict=r["verdict"], H_regime=Hp, H_nominal=nominal[k], cd=cd))
        pts.append(dict(source=f"sonarsweep_{fa_mode}", band=k[0], map_m=k[1], clutter=k[2], occ=k[3],
                        team=team, r50=float(r["r50"]), fa_mult=float(r["fa_mult"]), H_meas=Hm, H_pred=Hp,
                        X=rv["X"], Lam=rv["Lam"], rho_W=rv["rho_W"], Gam=rv["Gam"], zeta=rv["zeta"],
                        margin=win_margin(rv, coef), r_S_over_r_C=rv["r_S_over_r_C"], L_over_rS=rv["L_over_rS"],
                        mu_rS=rv["mu_rS"], verdict=r["verdict"]))
    return preds, pts


def t12b_sonarsweep(preds, team="1 S_lo + 2 LC"):
    """Frozen T12b (THEORY2 params) on the same SONARSWEEP cells [out-of-sample for T12b too]."""
    los = json.load(open(os.path.join(DOCS, "THEORY2", "los_mu_w12.json")))
    fields, out = {}, []
    for p in preds:
        band, L, cl, occ = p["key"]
        cd = p["cd"]
        det = replace(cd.det, p_fa=min(1.0, P_MINE * p["fa"]))
        scn = Scenario(L=float(L), A=cd.A, W_C=cd.W_C, clutter=cl, mu=cd.mu, c_los=cd.c, det=det)
        nd = parse_team(team).n_det
        kf = (L, occ, p["r50"], nd)
        if kf not in fields:
            fields[kf] = (t12b.DetectorField(replace(scn, det=replace(det, p_fa=P_MINE)), nd, n_pts=300),
                          t12b.DetectorField(scn, 0, n_pts=300))
        f1, f0 = fields[kf]
        t_team = t12b.predict(scn, parse_team(team), T12B_FROZEN, f1, {})
        t_ref = t12b.predict(scn, parse_team("4 LC"), T12B_FROZEN, f0, {})
        out.append(t_ref / t_team)
    return out


def within_group_spearman(preds, key_pred):
    """Mean Spearman across r50 x FA inside each (band, map, clutter, occ) group: tests the r50/FA response alone."""
    from scipy.stats import spearmanr
    g = {}
    for p in preds:
        g.setdefault(p["key"], []).append(p)
    rs = [spearmanr([q[key_pred] for q in v], [q["H_meas"] for q in v]).statistic for v in g.values() if len(v) > 3]
    return float(np.nanmean(rs))


def breakeven_r50(coef, data, band, L, fa, team="1 S_lo + 2 LC"):
    """r50 (m) where the geometric-mean H over clutter {.5, 2} x {open, w12} crosses 1 (regime model)."""
    base = [cd for c, cd, _ in data if c["band"] == band and int(c["map_m"]) == L and c["clutter"] in (0.5, 2.0)]
    grid = np.linspace(3.0, 40.0, 75)
    lh = np.array([np.mean([math.log(predict_H(regime_vars(replace(cd, det=sweep_det(r), fa_mult=fa), team), coef))
                            for cd in base]) for r in grid])
    if lh[0] > 0:
        return "<3"
    if lh[-1] < 0:
        return ">40"
    i = int(np.argmax(lh > 0))
    return float(grid[i - 1] + (grid[i] - grid[i - 1]) * (-lh[i - 1]) / (lh[i] - lh[i - 1]))


# ------------------------------------------------------------------------------------------------ forecasts
WATER_COST = {"LC": 10844.0, "S_lo": 13194.0, "SC_lo": 13694.0, "S": 40344.0, "SC": 40844.0, "S_ss": 15524.0}
# planner camera sweep width W_C (m) by band (wave-2b t12_cells; very_turbid at 80 m h = 1); harbour band ASSUMED
# W_C = 0.54 * 2 r50 with r50 0.58 m (AIRCAL-F0 water r50 at C_L .36; the ratio W_C / 2 r50 of very_turbid)
WATER_WC = {"clear": 10.03, "turbid": 3.892, "murky": 1.736, "very_turbid": 1.0, "harbour": 0.63}
FLS_GEMINI = Detector(pd_max=0.9, r50=47.0, slope=4.0, r_max=120.0, r_min=0.5, period=0.1,
                      half_fov=math.radians(60.0), pos_err_frac=0.0175, p_fa=0.3)  # LITVAL + GEN-SENSORS fls_gemini720
FLS_OCULUS = replace(FLS_GEMINI, r50=40.0, slope=8.0, half_fov=math.radians(65.0))                             # water.yaml default sonar
SS_OMNISCAN = dict(r50=35.0, slope=8.0, pd_max=0.86, swath=50.0, gap=3.0, p_fa=0.3)  # water.yaml sidescan_lo


def band_falsifier(H_pred: float, sigma_log: float) -> dict:
    """90 % prediction band from the out-of-sample log-RMSE, and a sign rule for decisive forecasts."""
    lo, hi = H_pred * math.exp(-1.645 * sigma_log), H_pred * math.exp(1.645 * sigma_log)
    sign = "hetero wins" if H_pred > math.exp(0.3) else ("camera-only wins" if H_pred < math.exp(-0.3) else "near tie")
    return dict(H_pred=round(H_pred, 3), band90=[round(lo, 3), round(hi, 3)], call=sign)


def water_cond(band: str, L: float, clutter: float, mu: float, c: float, free_frac: float | None = None, **kw) -> Cond:
    ff = ((L - 2) / L) ** 2 if free_frac is None else free_frac
    return Cond(L=L, A=L * L * ff, W_C=WATER_WC[band], clutter=clutter, mu=mu, c=c, **kw)


def forecast_water_families(coef, sigma, fam_los):
    """H(team vs 4 LC) for new water families. Function of (mu, c) (grid) + provisional point forecasts."""
    teams = ["1 S_lo + 2 LC", "3 SC_lo", "2 LC + 2 S_lo"]
    grid = []
    for band in ("turbid", "murky", "very_turbid", "harbour"):
        for L in (40.0, 80.0):
            for cl in (0.5, 2.0):
                for mu in (0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3):
                    for c in (0.0, 0.25, 0.5, 0.8):
                        if mu == 0.0 and c > 0:
                            continue
                        cd = water_cond(band, L, cl, mu, c)
                        row = dict(band=band, map_m=L, clutter=cl, mu=mu, c=c)
                        for t in teams:
                            row[f"H[{t}]"] = round(predict_H(regime_vars(cd, t), coef), 3)
                        grid.append(row)
    pts = []
    analog = {"harbour": ("harbour", '{"n_hulls": 10}'), "flooded": ("rooms", '{"room_m": 8.0}'),
              "cave": ("cave", "{}")}
    for fam, (gen, knob) in analog.items():
        for L in (40.0, 80.0):
            e = next(r for r in fam_los if r["generator"] == gen and r["knob"] == knob and r["map_m"] == L)
            for band in ("turbid", "murky", "very_turbid"):
                for cl in (0.5, 2.0):
                    cd = water_cond(band, L, cl, e["mu"], e["c"], free_frac=e["free_frac"])
                    rv = regime_vars(cd, "1 S_lo + 2 LC")
                    H = predict_H(rv, coef)
                    H3 = predict_H(regime_vars(cd, "3 SC_lo"), coef)
                    pts.append(dict(family=fam, los_source=f"scene.py {gen} {knob} (provisional analogue)", band=band,
                                    map_m=L, clutter=cl, mu=round(e["mu"], 4), c=round(e["c"], 3),
                                    X=round(rv["X"], 3), Gam=round(rv["Gam"], 3),
                                    split_1S2LC_vs_4LC=band_falsifier(H, sigma),
                                    combo_3SC_vs_4LC=band_falsifier(H3, sigma)))
    # kelp: thin optical occluders; acoustics either transparent (stems) or opaque (gas-filled fronds) -- two cases
    kelp = []
    for mu in (0.05, 0.1, 0.2):
        for band in ("turbid", "murky", "very_turbid"):
            for L in (40.0, 80.0):
                cd_o = water_cond(band, L, 2.0, mu, 0.0)
                Ho = predict_H(regime_vars(cd_o, "1 S_lo + 2 LC"), coef)
                rv_t = regime_vars(cd_o, "1 S_lo + 2 LC")
                rv_t0 = regime_vars(replace(cd_o, mu=0.0), "1 S_lo + 2 LC")
                rv_t = dict(rv_t, T_S=rv_t0["T_S"], X=rv_t["T_ref"] / rv_t0["T_S"])   # sonar sees through kelp
                Ht = predict_H(rv_t, coef)
                kelp.append(dict(family="kelp", mu_optical=mu, band=band, map_m=L, clutter=2.0,
                                 acoustically_opaque=band_falsifier(Ho, sigma),
                                 acoustically_transparent=band_falsifier(Ht, sigma)))
    return grid, pts, kelp


def forecast_water_sensors(coef, sigma):
    """New detectors on the wave-2b conditions (open + measured w12 LOS): FLS (Gemini-class r50 47 m; Oculus 40 m),
    side-scan pair; Ping360 r50 10/15 m (plausible band, SONARSWEEP)."""
    los = json.load(open(os.path.join(DOCS, "THEORY2", "los_mu_w12.json")))
    ss_W = sidescan_width(SS_OMNISCAN["r50"], SS_OMNISCAN["slope"], SS_OMNISCAN["pd_max"], SS_OMNISCAN["swath"],
                          SS_OMNISCAN["gap"])
    sensors = {
        "S_lo Ping360 r50 20 (nominal)": dict(det=t12b.PING360, unit="S_lo"),
        "S_lo Ping360 r50 12 (plausible)": dict(det=sweep_det(12.0), unit="S_lo"),
        "S FLS Gemini-class r50 47": dict(det=FLS_GEMINI, unit="S"),
        "S FLS Oculus LF r50 40": dict(det=FLS_OCULUS, unit="S"),
        "S_ss side-scan pair": dict(det=replace(t12b.PING360, r50=35.0, p_fa=0.3), unit="S_ss", W_S=ss_W, tau=1.0),
    }
    rows = []
    for band in ("clear", "turbid", "murky", "very_turbid"):
        for L in (40.0, 80.0, 160.0):
            for occ in ("open", "w12"):
                e = los.get(f"{int(L)}|1.0", {}) if occ == "w12" else {}
                ff = e.get("free_frac", 0.78) if occ == "w12" else None
                for cl in (0.5, 2.0):
                    base = water_cond(band, L, cl, e.get("mu", 0.0), e.get("c", 0.0), free_frac=ff,
                                      t_max=3600.0 if L > 80 else 1800.0)
                    for nm, s in sensors.items():
                        cd = replace(base, det=s["det"], W_S=s.get("W_S"), tau=s.get("tau"))
                        rv = regime_vars(cd, "1 S + 2 LC")
                        H = predict_H(rv, coef, cd.t_max)
                        usd = WATER_COST[s["unit"]] + 2 * WATER_COST["LC"]
                        rows.append(dict(band=band, map_m=L, occ=occ, clutter=cl, sensor=nm, team=f"1 {s['unit']} + 2 LC",
                                         usd_frac_4LC=round(usd / (4 * WATER_COST["LC"]), 3), X=round(rv["X"], 3),
                                         Lam=round(rv["Lam"], 2), rho_W=round(rv["rho_W"], 2), Gam=round(rv["Gam"], 3),
                                         **band_falsifier(H, sigma)))
    return rows, ss_W


AIR_SRC = os.path.join(DOCS, "AIRWAVE", "t12b_forecasts.json")


def forecast_air(coef, sigma):
    """Regime-map forecasts on the AIRWAVE registered cells (same (A, mu, c, W_C, thermal r50) as the T12b forecast),
    plus thermal / radar break-even ranges per domain x band (function of r50, for GEN-SENSORS' per-band profiles)."""
    src = json.load(open(AIR_SRC))
    rows, brk = [], []
    for cell in src["cells"]:
        a = t12b.AIR[cell["domain"]]
        th = t12b.air_detector(cell["thermal_horizontal_r50"], p_fa=a["th_pfa"])
        cd = Cond(L=a["L"], A=cell["A"], W_C=cell["W_C"], clutter=a["clutter"], mu=cell["mu"], c=max(cell["c_los"], 0),
                  det=th, v=a["v"], t_max=a["t_max"])
        hs = {t: predict_H(regime_vars(cd, t), coef, a["t_max"]) for t in cell["pred_ttf"] if " R" not in t}
        eq = [t for t in hs if t in a["equal"]]
        best = max(eq, key=hs.get)
        het = [t for t in eq if t != "4 LC"]
        bh = max(het, key=hs.get)
        rows.append(dict(domain=cell["domain"], family=cell["family"], level=cell["level"], band=cell["band"],
                         oi_cam=cell["oi_cam"], oi_th=cell["oi_th"],
                         H_vs_4LC={k: round(v, 3) for k, v in hs.items()}, pred_equal_usd_winner=best,
                         best_thermal_team=bh, best_thermal_vs_4LC=band_falsifier(hs[bh], sigma),
                         t12b_pred_H11=round(cell["pred_H11"], 3), t12b_best_homog=cell["best_homog"]))
    for dom, a in t12b.AIR.items():
        for band, r50c in a["cam_r50"].items():
            r_h = math.sqrt(max(r50c ** 2 - a["H_cam"] ** 2, 0.0))
            W_C = 0.85 * 2 * r_h * math.sin(math.radians(a["cam_fov"] / 2))
            team = "2 T + 2 LC"
            out = dict(domain=dom, band=band, camera_r50=r50c, W_C=round(W_C, 2), team=team)
            for kind in ("thermal", "radar"):
                def H_at(r):
                    if kind == "thermal":
                        det = t12b.air_detector(r, p_fa=a["th_pfa"])
                    else:
                        rr = a["radar"]
                        det = Detector(pd_max=rr["pd_max"], r50=r, slope=r * rr["slope"] / rr["r50"], r_max=2.5 * r,
                                       r_min=0.5, period=1.0, half_fov=math.radians(rr["half_fov"]), p_fa=rr["p_fa"])
                    cd = Cond(L=a["L"], A=a["L"] ** 2, W_C=W_C, clutter=a["clutter"], det=det, v=a["v"],
                              t_max=a["t_max"])
                    return predict_H(regime_vars(cd, team), coef, a["t_max"])
                grid = np.geomspace(1.0, 150.0, 40)
                lh = np.array([math.log(H_at(r)) for r in grid])
                if lh[0] > 0:
                    be = "<1"
                elif lh[-1] < 0:
                    be = ">150"
                else:
                    i = int(np.argmax(lh > 0))
                    be = round(float(grid[i - 1] * (grid[i] / grid[i - 1]) ** (-lh[i - 1] / (lh[i] - lh[i - 1]))), 2)
                out[f"{kind}_breakeven_r50_m"] = be
                nominal = a["th_r50"][band] if kind == "thermal" else a["radar"]["r50"]
                out[f"{kind}_nominal_r50_m"] = nominal
                out[f"{kind}_H_at_nominal"] = round(H_at(math.sqrt(max(nominal ** 2 - a["H_th"] ** 2, 1.0))
                                                         if kind == "thermal" else nominal), 3)
            brk.append(out)
    return rows, brk


# ------------------------------------------------------------------------------------------------ figure + main
def figure(pts, coef, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a, b = coef[:2]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    xs = np.geomspace(0.15, 30, 300)
    ax.plot(xs, np.where(xs > a, (1 - a / xs) / b, np.nan), "k-", lw=1.2,
            label=f"pipeline-only break-even  {a:.2f}/X + {b:.2f} Γ = 1")
    ax.plot(xs, np.where(xs > a / 2, (2 - a / xs) / (2 * b), np.nan), "k--", lw=1.0,
            label="H = 1 incl. camera credit, 2 camera robots (1 S_lo + 2 LC):  a/X + 2bΓ = 2")
    for src, mk in (("wave2b", "o"), ("sonarsweep_all", "^")):
        P = [p for p in pts if p["source"] == src]
        sc = ax.scatter([p["X"] for p in P], [p["Gam"] for p in P], c=[math.log(p["H_meas"]) for p in P],
                        cmap="coolwarm_r", vmin=-1.2, vmax=1.2, marker=mk, s=18 if mk == "o" else 14,
                        edgecolors="k" if mk == "o" else "none", linewidths=0.3, alpha=0.85,
                        label={"wave2b": "wave-2b (fit; 5 sonar teams)", "sonarsweep_all": "SONARSWEEP (out-of-sample)"}[src])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("X = T_ref / T_S   (detection advantage: ρ_W·Λ/(1+Λ), occlusion-adjusted)")
    ax.set_ylabel("Γ = N_cue·h / (n_cam·T_ref)   (confirm load)")
    ax.set_ylim(0.02, 30)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("measured log H  (H = TTF(4 LC) / TTF(team); blue = team wins)")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Sensor-composition regime map (water, F0); hetero wins below/right of the line", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    fitp = os.path.join(OUT, "regime_fit.json")
    fit = json.load(open(fitp))
    coef = tuple(fit["coef_ab"])
    res, pts, data = run_fit(fit["selected_los"])
    assert np.allclose(res["all"]["coef"], coef, rtol=1e-3), "refit differs from frozen regime_fit.json"
    # out-of-sample: SONARSWEEP (mode all + ml; 1 S_lo + 2 LC); frozen T12b and a no-effect baseline
    scores = []
    for mode, team in (("all", "1 S_lo + 2 LC"), ("ml", "1 S_lo + 2 LC"), ("all", "3 SC_lo")):
        preds, spts = run_sonarsweep(coef, data, mode, team)
        pts += spts
        t12 = t12b_sonarsweep(preds, team)
        for p, t in zip(preds, t12):
            p["H_T12b"] = t
        Hm, v = [p["H_meas"] for p in preds], [p["verdict"] for p in preds]
        for nm, k in (("regime_map", "H_regime"), ("T12b_frozen", "H_T12b"), ("no_effect_wave2b_nominal", "H_nominal")):
            scores.append(dict(fa_mode=mode, team=team, model=nm, **score_H([p[k] for p in preds], Hm, v),
                               within_group_spearman=within_group_spearman(preds, k)))
        if mode == "all" and team == "1 S_lo + 2 LC":
            _w(os.path.join(OUT, "sonarsweep_pred.csv"),
               [dict(band=p["key"][0], map_m=p["key"][1], clutter=p["key"][2], occ=p["key"][3], r50=p["r50"],
                     fa_mult=p["fa"], H_meas=round(p["H_meas"], 4), verdict=p["verdict"],
                     H_regime=round(p["H_regime"], 4), H_T12b=round(p["H_T12b"], 4),
                     H_nominal=round(p["H_nominal"], 4)) for p in preds])
    _w(os.path.join(OUT, "sonarsweep_scores.csv"), scores)
    be = []
    meas_be = {(r["band"], r["map_m"], float(r["at"])): r["be_H1"] for r in
               csv.DictReader(open(os.path.join(DOCS, "SONARSWEEP", "breakeven.csv")))
               if r["source"] == "pooled" and r["fa_mode"] == "all" and r["axis"] == "r50"
               and r["team"] == "1 S_lo + 2 LC"}
    for band in ("murky", "very_turbid"):
        for L in (40, 80):
            for fa in (0.5, 1.0, 2.0, 4.0):
                be.append(dict(band=band, map_m=L, fa_mult=fa, r50_breakeven_regime=breakeven_r50(coef, data, band, L, fa),
                               r50_breakeven_measured=meas_be.get((band, str(L), fa))))
    _w(os.path.join(OUT, "breakeven_r50.csv"), be)
    _w(os.path.join(OUT, "regime_points.csv"), pts)
    figure(pts, coef, os.path.join(OUT, "fig_regime_map.png"))
    sigma = [s for s in scores if s["fa_mode"] == "all" and s["model"] == "regime_map"][0]["log_rmse"]  # 1 S_lo+2 LC
    # forecasts
    famp = os.path.join(OUT, "family_los.csv")
    if not os.path.exists(famp):
        _w(famp, measure_family_los())
    fam = [dict(r, map_m=float(r["map_m"]), mu=float(r["mu"]), c=float(r["c"]), free_frac=float(r["free_frac"]))
           for r in csv.DictReader(open(famp))]
    grid, fam_pts, kelp = forecast_water_families(coef, sigma, fam)
    wenv_p = os.path.join(OUT, "waterenv_los.csv")
    gw_rows, gw_sha = load_genwaterenv_los()
    try:
        wenv = measure_waterenv_los()
        _w(wenv_p, wenv)
        own_kelp_env = [dict(r, family=r["family"] + "[env]") for r in wenv if r["family"] == "kelp_forest"]
        src_rows = (gw_rows + own_kelp_env) if gw_rows else wenv
        wenv_fc = forecast_waterenv(coef, sigma, src_rows)
        _w(os.path.join(OUT, "forecast_waterenv.csv"),
           [dict({k: v for k, v in r.items() if not isinstance(v, dict)},
                 **{f"{k}.{kk}": vv for k, v in r.items() if isinstance(v, dict) for kk, vv in v.items()})
            for r in wenv_fc])
    except Exception as e:                               # GEN-WATERENV module absent or broken
        wenv, wenv_fc = [], [dict(error=repr(e)[:300])]
    _w(os.path.join(OUT, "forecast_water_mu_c_grid.csv"), grid)
    sens, ss_W = forecast_water_sensors(coef, sigma)
    _w(os.path.join(OUT, "forecast_water_sensors.csv"), sens)
    air, air_be = forecast_air(coef, sigma)
    _w(os.path.join(OUT, "forecast_air_breakeven.csv"), air_be)
    sha = sha_self()
    fc = dict(
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        status="PRE-REGISTERED (D0053/D0054) before any new-family, new-sensor or air-wave evaluation row exists",
        model="lumen/theory/regime.py", code_sha256=sha, regime_fit=dict(file="regime_fit.json", coef_ab=coef,
                                                                        frozen_utc=fit["written_utc"]),
        t12b_params_frozen=vars(T12B_FROZEN),
        evidence_absent_at_write={p_: (not os.path.exists(os.path.expanduser(p_))) for p_ in (
            "~/lumen/docs/experiments/GEN-WATERENV", "~/lumen/lumen/world/water_extra.py", "~/lumen/lumen/sensors",
            "~/lumen/docs/experiments/GEN-SENSORS", "~/lumen/docs/experiments/GEN-AIR",
            "~/lumen/docs/experiments/AIRWAVE/eval_rows")},
        sigma_log_out_of_sample=sigma,
        procedure=("For a new family: measure (mu, c) with t11_occlusion.los_extinction on >= 6 seeds of the new generator "
                   "(pairs within min(30 m, L/2)) BEFORE any evaluation; plug into regime_vars/predict_H with coef_ab "
                   "(this file, sha above). The grid in forecast_water_mu_c_grid.csv is the same function tabulated."),
        falsification=dict(
            per_forecast=("Score H = TTF(4 LC)/TTF(team) per band x map pooled over clutter x occlusion levels (restricted "
                          "means, paired seeds, D0037 classes). A forecast FAILS if the measured pooled H lies outside "
                          "band90, or if call = 'hetero wins' and the verdict is HARMFUL (or 'camera-only wins' and the "
                          "verdict is MATERIAL/SMALL)."),
            per_family=("The family-level law FAILS if > 1/3 of its forecasts fail (expected ~10 % under the model), or if "
                        "the family-pooled geometric-mean |log(H_meas / H_pred)| > 0.40 (model bias .16 + 2 sigma/sqrt(12))."),
            ordering=("Across families at fixed band x map, measured log H must rank with predicted log H "
                      "(Spearman > 0); occlusion lowers H for every detect-confirm team (no family where adding "
                      "occluders raises H by > 10 %)."),
            sensors=("FLS: the 40 m murky loss of the Ping360 team is a LATENCY effect -> a Gemini/Oculus-class FLS team "
                     "must beat 4 LC on 40 m murky maps where 1 S_lo + 2 LC does not (H_FLS / H_Ping360 >= 1.3); "
                     "fails if H_FLS <= H_Ping360 at 40 m murky. Side-scan: same latency argument (one look per pass) "
                     "-> side-scan team >= Ping360 team in murky/very_turbid 80 m open; fails if < 0.8x."),
            air=("Air cells scored with the AIRWAVE registered contrasts; the regime call per cell must agree in sign "
                 "with the measured H(best thermal team vs 4 LC) in >= 70 % of decisive cells (H13 transfer bar).")),
        water_families_genwaterenv=dict(
            note=("PRIMARY family forecasts: GEN-WATERENV generators (water_extra.py, sha in waterenv_los.csv) measured "
                  "by this worker with that module's los_curve/fit_los_law ('env' mode = LOS x target-cell kelp tau, "
                  "what Env applies); uniform-prior regime model (the families' structure-biased priors are NOT "
                  "modelled: expect over-prediction of H where targets hug occluders). If water_extra.py changes "
                  "before evaluation, re-measure (mu, c) and recompute with the frozen coef; do not refit."),
            los_source=("GEN-WATERENV los_fits.csv (binary; kelp 'path') + this worker's 'env'-mode kelp measurement"
                        if gw_rows else "this worker's measurement (waterenv_los.csv)"),
            genwaterenv_file_sha256=gw_sha,
            forecasts=wenv_fc, los_cross_check="waterenv_los.csv (own measurement, h = 1 m)",
            table="forecast_waterenv.csv"),
        water_families=dict(point_forecasts=fam_pts, kelp=kelp, mu_c_grid="forecast_water_mu_c_grid.csv",
                            los_measured="family_los.csv (scene.py analogues: secondary/provisional, kept "
                                         "for the (mu, c) function check)"),
        water_sensors=dict(table="forecast_water_sensors.csv", sidescan_W_S_m=ss_W,
                           headline=[r for r in sens if r["clutter"] == 0.5 and r["occ"] == "open"
                                     and r["band"] in ("murky", "very_turbid")]),
        air=dict(cells=air, breakeven="forecast_air_breakeven.csv", breakeven_rows=air_be,
                 t12b_forecasts=dict(file="docs/experiments/AIRWAVE/t12b_forecasts.json",
                                     written_utc=json.load(open(AIR_SRC))["written_utc"],
                                     note="NOT reissued: T12b parameters unchanged since registration; GEN-SENSORS "
                                          "bug fixes do not touch T12b inputs (A, mu, c, ranges). Regime map is a "
                                          "second, independent forecaster on the same cells.")),
        status_labels=dict(known=["Koopman lateral-range / sweep width", "Boolean LOS law form exp(-c - mu r)",
                                  "E[max of K uniform] = K/(K+1)", "restricted mean of exponential", "BHH tour",
                                  "fluid queue"],
                           derived=["X = T_ref/T_S = (n_S rho_W/4g) Lam/(1+Lam)", "Gam = N_cue h/(n_cam T_ref)",
                                    "win rule a/X + b Gam < 1 (+ camera credit)", "latency term tau (scan period)",
                                    "side-scan width", "kelp transparent/opaque bracket"],
                           empirical=["a, b (wave-2b fit)", "g, A_r, xi (T12b, THEORY2 fit)",
                                      "(mu, c) per family (measured on generators)", "sonar/thermal r50, FA (assumed)"]),
        prior_failures=["T12 top-1 equal-$ = 27 % ~ chance (WAVE2B); Spearman .21",
                        "T12b held-out top-1 .19/.50, regret up to 2.3x; structure revised after residuals (THEORY2)",
                        "T5 direction right, magnitudes 1.3-2.1x overstated in water (MSCAL)",
                        "T11 predicted H11 control failure correctly in direction only; combined G never checked end-to-end",
                        "regime map under-predicts very_turbid H (bias -0.16 log on SONARSWEEP) and calls r50 5 m "
                        "very_turbid a loss where the sim shows 1.3x wins"],
    )
    json.dump(fc, open(os.path.join(OUT, "forecasts_D0053.json"), "w"), indent=1)
    print(json.dumps(dict(scores=scores, breakeven=be, sec=time.time() - t0), indent=1))


if __name__ == "__main__":
    main()
