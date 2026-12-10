from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.25")

import numpy as np
import pytest

from lumen.phys import medium as M

R, G, B = 0, 1, 2


@pytest.mark.parametrize("t", ["I", "IA", "IB", "II", "1C"])
def test_red_attenuates_faster_than_green_in_clear_and_oceanic_water(t):
    c = np.array(M.water_jerlov(t).c)
    assert c[R] > c[G]


@pytest.mark.parametrize("t", ["3C", "5C", "7C", "9C"])
def test_turbid_coastal_blue_dies_first(t):
    """Solonenko & Mobley IOPs: particle scattering dominates, blue has the largest c; red ~ green (Jerlov)."""
    c = np.array(M.water_jerlov(t).c)
    assert c[B] > c[G] and c[B] > c[R]


def test_coastal_sequence_monotone_in_green():
    cg = [float(M.water_jerlov(t).c[G]) for t in M.COASTAL_SEQUENCE]
    assert all(np.diff(cg) > 0)


@pytest.mark.parametrize("c530", [0.05, 0.15, 0.4, 1.0, 2.19, 4.0, 8.0])
def test_water_from_c530_hits_target_and_is_physical(c530):
    m = M.water_from_c530(c530)
    assert abs(float(m.c[G]) - c530) / c530 < 1e-5
    om = np.array(m.omega)
    assert np.all((om >= 0) & (om < 1)) and np.all(np.array(m.c) > 0)
    assert float(m.is_water) == 1.0
    # W8: water phase function is the Petzold-fitted two-term HG (back lobe on), was single HG(0.92)
    assert float(m.back_beta) == pytest.approx(M.BACK_BETA_WATER) and float(m.g) == pytest.approx(M.G_WATER)


def test_water_from_c530_monotone_per_band():
    cs = np.array([np.array(M.water_from_c530(c).c) for c in np.geomspace(0.05, 6, 30)])
    assert np.all(np.diff(cs, axis=0) > -1e-6)


def test_petzold_green_band_matches_measurement():
    for name, (c, a, b) in M.PETZOLD.items():
        m = M.water_petzold(name)
        assert abs(float(m.c[G]) - c) < 1e-3 * c + 1e-4
        assert abs(float(m.omega[G]) - b / c) < 2e-3


def test_ntu_conversion_kaolin():
    assert abs(float(M.ntu_to_c660(1.0)) - 0.63) < 1e-9
    c1 = np.array(M.water_from_turbidity(1.0).c)
    c6 = np.array(M.water_from_turbidity(6.0).c)
    assert np.all(c6 > c1)
    # 6 FTU kaolin is ~4 /m (Sorensen 2023's top turbidity): attenuation length ~0.25 m
    assert 3.0 < c6[G] < 6.0


def test_milk_scales_linearly():
    c1 = np.array(M.water_with_milk(0.05).c)
    c2 = np.array(M.water_with_milk(0.10).c)
    w = np.array(M.water_with_milk(0.0).c)
    assert np.allclose(c2 - w, 2 * (c1 - w), rtol=1e-4)


def test_air_koschmieder_and_kinds():
    for V in (12.0, 50.0, 200.0, 1000.0):
        f = M.air(V, "fog")
        assert np.allclose(np.array(f.c), 3.912 / V, rtol=1e-6)        # fog is spectrally neutral
        assert float(f.back_beta) > 0
        s = np.array(M.air(V, "smoke").c)
        assert s[R] < s[G] < s[B]                                       # Angstrom > 0
        assert float(M.air(V, "fog").c_lwir) > float(M.air(V, "smoke").c_lwir)
    assert float(M.air(50, "fog").c_nir) / float(M.air(50, "fog").c[G]) == pytest.approx(1.024, rel=1e-3)
    assert float(M.water_jerlov("I").c_lwir) > 1e4


def test_ambient_presets_and_depth_decay():
    a = M.AMBIENT_LUX
    assert a["overcast_moonless"] < a["moonless_clear"] < a["quarter_moon"] < a["full_moon"] < \
        a["civil_twilight_end"] < a["sunset"]
    kd = M.jerlov_band_iops("3C")[2]
    e = [M.ambient_underwater_lux(1000.0, z, kd) for z in (0, 2, 5, 10, 20)]
    assert all(np.diff(e) < 0) and e[0] < 1000.0
    assert abs(np.sum(M.photopic_weights()) - 1) < 1e-9


# ------------------------------------------------------------------------------------------------ W8 additions
def test_default_albedo_follows_petzold_regression_and_sweep_reaches_targets():
    for c530 in (0.4, 0.8, 2.19):
        m = M.water_from_c530(c530)
        assert float(m.omega[G]) == pytest.approx(M.omega_petzold(c530), abs=1e-5)
    assert 0.53 < M.omega_petzold(0.398) < 0.57 and 0.85 < M.omega_petzold(2.19) < 0.92
    for om in (0.45, 0.55, 0.65, 0.75, 0.85):
        m = M.water_from_c530(0.6, omega_g=om)
        assert float(m.omega[G]) == pytest.approx(om, abs=1e-5)
        assert float(m.c[G]) == pytest.approx(0.6, rel=1e-5)
    # Jerlov albedo still reachable, and the albedo change keeps c per band
    mj, mp = M.water_from_c530(0.6, omega_g="jerlov"), M.water_from_c530(0.6)
    assert np.allclose(np.array(mj.c), np.array(mp.c), rtol=1e-5)
    assert float(mj.omega[G]) > 0.8 > float(mp.omega[G])


def test_absorption_blue_to_green_ratio_stays_inside_sirius_range():
    """CHECK_optics_rovframe: measured K_B/K_G 1.06-1.27; the albedo change must not over-absorb blue."""
    for c530 in (0.4, 0.6, 0.8):
        m = M.water_from_c530(c530)
        a = np.array(m.c) * (1 - np.array(m.omega))
        assert 1.0 < a[B] / a[G] < 1.45
    p = M.water_petzold("coastal")
    a = np.array(p.c) * (1 - np.array(p.omega))
    assert a[B] / a[G] < 1.45


def test_band_weights_are_normalised_and_red_centre_moves_red_absorption():
    W = M.band_weights()
    assert np.allclose(W.sum(axis=1), 1.0) and np.all(W >= 0)
    a6 = M._band(M.A_PURE, 600.0)[R]
    a63 = M._band(M.A_PURE, 630.0)[R]
    a65 = M._band(M.A_PURE, 650.0)[R]
    assert a6 < a63 < a65 and 0.27 < a63 < 0.33       # Pope & Fry a_w 0.29 /m at 630 nm


def test_two_term_phase_matches_petzold_back_fraction():
    from lumen.phys import optics as O
    g, be, g2 = M.G_WATER, M.BACK_BETA_WATER, M.BACK_G2_WATER
    bt = (1 - be) * float(O.hg_back_fraction(g)) + be * (1 - float(O.hg_back_fraction(g2)))
    assert 0.013 < bt < 0.020
    p180 = float(O.phase(-1.0, g, be, g2))
    assert 0.0030 < p180 < 0.0047                      # Petzold coastal/harbour p(180) 0.0033-0.0050 /sr
    assert p180 / float(O.hg(-1.0, 0.92)) > 1.8
