import math
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lumen.theory import regime as R  # noqa: E402
from lumen.theory.t12b import PING360  # noqa: E402

COEF = (2.0, 0.4)


def murky80(**kw):
    return R.Cond(L=80.0, A=6084.0, W_C=1.736, clutter=0.5, **kw)


def test_ping360_latency_and_restricted_mean():
    assert 19.0 < R.latency(PING360) < 22.0            # 33 s / -ln(0.2)
    assert R.latency(R.FLS_GEMINI) < 1.0               # frame imager: no scan latency
    assert R.restricted(1e9, 1800.0) == 1800.0
    assert abs(R.restricted(10.0, 1800.0) - 10.0) < 0.05


def test_camera_only_team_ratio_is_count_ratio():
    rv = R.regime_vars(murky80(), "3 LC")
    assert rv["X"] == 0.0
    H = R.predict_H(rv, COEF, t_max=1e9)
    assert abs(H - 0.75) < 1e-6


def test_X_decomposition_matches_definition():
    rv = R.regime_vars(murky80(), "1 S_lo + 2 LC")
    kap = 2 / 3
    lam = kap * 6084.0 / (1 * rv["W_Se"] * 0.75 * rv["tau"])
    assert abs(rv["Lam"] - lam) < 1e-9
    # X = (n_S rho_W / 4g) Lam/(1+Lam) when the transit floor does not bind
    X = (1 * rv["rho_W"] / (4 * R.T12B_FROZEN.g)) * lam / (1 + lam)
    assert abs(rv["X"] - X) / X < 1e-6


def test_monotone_in_detector_range_and_turbidity():
    Hs = [R.predict_H(R.regime_vars(replace(murky80(), det=R.sweep_det(r)), "1 S_lo + 2 LC"), COEF)
          for r in (5, 10, 20, 30)]
    assert all(b > a for a, b in zip(Hs, Hs[1:]))
    clear = R.predict_H(R.regime_vars(replace(murky80(), W_C=10.03), "1 S_lo + 2 LC"), COEF)
    vturb = R.predict_H(R.regime_vars(replace(murky80(), W_C=1.0), "1 S_lo + 2 LC"), COEF)
    assert clear < 1.0 < vturb                          # turbidity sets the sensor mix


def test_false_alarms_and_occlusion_lower_H():
    base = R.predict_H(R.regime_vars(murky80(), "1 S_lo + 2 LC"), COEF)
    fa = R.predict_H(R.regime_vars(replace(murky80(), fa_mult=2.0), "1 S_lo + 2 LC"), COEF)
    occ = R.predict_H(R.regime_vars(replace(murky80(), mu=0.087, c=0.33), "1 S_lo + 2 LC"), COEF)
    assert fa < base and occ < base


def test_small_map_is_latency_bound():
    small = R.regime_vars(R.Cond(L=40.0, A=1521.0, W_C=1.736, clutter=0.5), "1 S_lo + 2 LC")
    big = R.regime_vars(murky80(), "1 S_lo + 2 LC")
    assert small["Lam"] < big["Lam"] and small["X"] < big["X"]
    fls = R.regime_vars(R.Cond(L=40.0, A=1521.0, W_C=1.736, clutter=0.5, det=R.FLS_GEMINI), "1 S + 2 LC")
    assert fls["Lam"] > 10 * small["Lam"]               # FLS removes the 33 s revolution


def test_sidescan_width_and_band_falsifier():
    W = R.sidescan_width(35.0, 8.0, 0.86, 50.0, 3.0)
    assert 40.0 < W < 70.0
    b = R.band_falsifier(2.0, 0.32)
    assert b["band90"][0] < 2.0 < b["band90"][1] and b["call"] == "hetero wins"
    assert R.band_falsifier(1.0, 0.32)["call"] == "near tie"


def test_frozen_fit_reproduces():
    import json
    p = os.path.join(R.OUT, "regime_fit.json")
    if not os.path.exists(p):
        return
    fit = json.load(open(p))
    res, _, _ = R.run_fit(fit["selected_los"])
    assert all(abs(x - y) / y < 1e-3 for x, y in zip(res["all"]["coef"], fit["coef_ab"]))
    assert res["A"]["heldout"]["spearman"] > 0.7 and res["B"]["heldout"]["spearman"] > 0.7
