import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lumen.theory.t12_detect_confirm import (DCParams, rayleigh_excess_sq, confirm_range, sigma_break,
                                             fluid_optimum, two_phase_optimum, load_ratio, t12_best_team)
from lumen.theory.t12_mc import check_grid, mc_best_split


def test_rayleigh_excess_matches_mc():
    rng = np.random.default_rng(0)
    for eps, r in [(1, 0.5), (2, 1), (1, 3)]:
        R = np.hypot(*rng.normal(0, eps, (2, 100000)))
        assert abs(np.mean(np.maximum(R - r, 0) ** 2) - rayleigh_excess_sq(eps, r)) < 0.03 * eps**2 + 1e-3


def test_confirm_range_and_break():
    assert confirm_range(0.0, 10) == 10
    assert abs(confirm_range(0.4, 20) - 4.0) < 0.1          # turbid-water calibration band 2-5 m
    sb = sigma_break(20, 0.5)
    assert abs(confirm_range(sb, 20) - 0.5) < 1e-6
    assert abs(sb - math.log(40) / 0.5) < 1e-9


def test_fluid_two_phase_bound():
    p = DCParams(A=200.0**2, K=40, lam_fa=0.004)
    fo, tp = fluid_optimum(p), two_phase_optimum(p)
    if fo["class"] == "split":
        assert fo["T"] <= tp["T"] <= 2 * fo["T"] + 1e-9
        assert abs(fo["n_C"] / fo["n_S"] - load_ratio(p)) < 1e-9


def test_mc_grid_predictions():
    rows = check_grid(reps=20, large=False)
    regret = [r["regret_finite"] for r in rows]
    acc = np.mean([r["mc_by_class"][r["class_pred_finite"]] <= 1.05 * min(r["mc_by_class"].values()) for r in rows])
    assert max(regret) < 0.10 and acc >= 0.85
    assert all(r["fluid_T"] <= r["mc_T"] for r in rows)          # fluid is a lower bound in every cell
    assert all(1.0 <= r["twophase_ratio"] <= 2.0 for r in rows)


def test_camera_fraction_rises_with_sigma_when_cue_error_large():
    from dataclasses import asdict
    base = DCParams(A=200.0**2, K=40, lam_fa=0.002, W_S=30.0, eps=4.0, c_S=3000, c_C=4500, c_SC=5500, B=60000)
    fr = []
    for s in (0.2, 5.0):
        p = DCParams(**{**asdict(base), "r_C": confirm_range(s, 10.0)})
        rows = mc_best_split(p, reps=15)
        b = min(rows, key=lambda r: r[2])
        fr.append(b[1] / (b[0] + b[1]))
    assert fr[1] > fr[0] + 0.15
