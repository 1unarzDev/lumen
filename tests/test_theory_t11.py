import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lumen.theory.t11_mc import check_los_law, check_index_mapping, check_domination, moving_sweep_width
from lumen.theory.t11_occlusion import (sweep_width, boolean_mu, h11_predicted_gain, range_compression,
                                        reach_occlusion_index, window_index)
from lumen.theory.t12_detect_confirm import DCParams


def test_boolean_los_law():
    for rho, mc, pred in check_los_law(n=2500):
        assert abs(mc - pred) < 0.03


def test_index_mapping_grid_vs_closed_form():
    for r in check_index_mapping(lams=(0.02, 0.1)):
        assert abs(r["OI_grid"] - r["OI_closed"]) < 0.04
        assert abs(r["mu_hat"] - r["mu_bool"]) < 0.3 * r["mu_bool"] + 0.01


def test_moving_sweep_width_law():
    for lam, r in [(0.5, 5.0), (1.0, 10.0)]:
        w = moving_sweep_width(r, lam, 0.5, n_targets=250)
        assert abs(sweep_width(r, boolean_mu(lam, 0.5)) / w - 1) < 0.25


def test_range_compression_monotone():
    w = [range_compression(15, 2, mu) for mu in (0, 0.3, 1, 3)]
    assert all(a > b for a, b in zip(w, w[1:])) and w[-1] < 1.6


def test_domination_and_backscatter_bound():
    r = check_domination(n_worlds=25)
    assert all(v[1] == 0 for v in r.values())
    rb = check_domination(n_worlds=25, backscatter=True)
    assert all(v[2] == 0 for v in rb.values())      # E2 bound never violated


def test_h11_high_occlusion_limit_is_cost_ratio():
    p = DCParams(A=200.0**2, K=40, lam_fa=0.002, eps=1.0, c_S=3000, c_C=4500, c_SC=5500, B=60000)
    g = h11_predicted_gain(p, r_S=15, sigma=0.4, mu=50.0, r0=10, finite=False)["G"]
    assert abs(g - 4500 / 3000) < 0.1


def test_grid_indices_run():
    occ = np.zeros((20, 20), bool); occ[5:15, 10] = True
    prior = np.ones_like(occ, float)
    oi = reach_occlusion_index(occ, prior, [(0, 0)], r=4.0, vT=8.0)
    assert 0 < oi < 1
    assert window_index(occ, prior, 2.0, 5.0) == 0.0
