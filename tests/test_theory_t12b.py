import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lumen.theory.t12b import (PING360, DetectorField, Params, Scenario, corner_area, koopman_W, los_prob,  # noqa
                               parse_team, predict, restricted_mean_ttf)


def test_ping360_koopman_width_matches_planner():
    # the cue planner's own sweep width for the Ping360 at 0.75 m/s is 45.5 m (wave-2b rows)
    assert abs(koopman_W(PING360, 0.75) - 45.5) < 1.0


def test_ping360_point_blank_latency():
    lam0 = float(PING360.hazard(np.array([1.0]))[0])
    assert 18.0 < 1.0 / lam0 < 23.0          # ~ 33 s / -ln(0.2) = 20.5 s
    assert PING360.hazard(np.array([0.5]))[0] == 0.0     # inside r_min


def test_corner_area_limits():
    L = 40.0
    assert abs(corner_area(np.array([L]), L)[0] - math.pi * L * L / 4) < 1e-6
    assert abs(corner_area(np.array([math.sqrt(2) * L]), L)[0] - L * L) < 1e-6
    a = corner_area(np.linspace(0, 60, 50), L)
    assert np.all(np.diff(a) >= -1e-9)


def test_los_prob_open_is_one():
    assert np.allclose(los_prob(np.array([0.0, 5.0, 30.0])), 1.0)
    assert los_prob(np.array([20.0]), 0.1, 0.3)[0] < los_prob(np.array([5.0]), 0.1, 0.3)[0]


def test_parse_team():
    t = parse_team("3 LC + 1 S_lo")
    assert (t.n_C, t.n_S, t.n_X) == (3, 1, 0)
    t = parse_team("4 SC_lo")
    assert (t.n_cam, t.n_det) == (4, 4)


def test_restricted_mean_bounds():
    x = np.full((10, 2), 5000.0)
    assert restricted_mean_ttf(x, 2, 1800.0) == 1800.0


def test_monotone_in_team_size_and_detectors():
    scn = Scenario(L=40.0, A=1521.0, W_C=1.736)
    prm = Params(1.1, 15.0, 0.3)
    f0, f1, f2 = DetectorField(scn, 0, n_pts=200), DetectorField(scn, 1, n_pts=200), DetectorField(scn, 2, n_pts=200)
    t3 = predict(scn, parse_team("3 LC"), prm, f0)
    t4 = predict(scn, parse_team("4 LC"), prm, f0)
    assert t4 < t3                                     # more cameras search faster
    s1 = predict(scn, parse_team("2 LC + 1 S_lo"), prm, f1)
    s2 = predict(scn, parse_team("2 LC + 2 S_lo"), prm, f2)
    assert s2 < s1                                     # second detector helps at 40 m (no lane cap)
    assert s1 < t4                                     # murky: a sonar beats an extra camera


def test_clutter_slows_sonar_teams_not_camera_teams():
    prm = Params(1.1, 15.0, 0.3)
    a = Scenario(L=40.0, A=1521.0, W_C=1.736, clutter=0.0)
    b = Scenario(L=40.0, A=1521.0, W_C=1.736, clutter=2.0)
    f = DetectorField(a, 1, n_pts=200)
    assert predict(b, parse_team("3 LC + 1 S_lo"), prm, f) > predict(a, parse_team("3 LC + 1 S_lo"), prm, f)
    f0 = DetectorField(a, 0, n_pts=200)
    assert abs(predict(b, parse_team("4 LC"), prm, f0) - predict(a, parse_team("4 LC"), prm, f0)) < 1e-9


def test_occlusion_slows_sonar():
    prm = Params(1.1, 15.0, 0.3)
    a = Scenario(L=40.0, A=1444.0, W_C=3.89)
    b = Scenario(L=40.0, A=1444.0, W_C=3.89, mu=0.128, c_los=0.55)
    ta = predict(a, parse_team("2 LC + 2 S_lo"), prm, DetectorField(a, 2, n_pts=200))
    tb = predict(b, parse_team("2 LC + 2 S_lo"), prm, DetectorField(b, 2, n_pts=200))
    assert tb > ta
