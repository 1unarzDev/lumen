"""GATE-F2: Mitsuba setup checks and F2/F0 bridge (lumen.f2). Mitsuba tests skip if mitsuba is not installed."""
import math

import numpy as np
import pytest

from lumen.f2 import cells as C
from lumen.f2 import f0ref
from lumen.f2 import scene as S
from lumen.params import load_domain
from lumen.photometry import f0 as ph

DOM = load_domain("water")
CAMP = ph.camera_params(DOM.modality("camera"))


# ------------------------------------------------------------------------------------------ no mitsuba needed
@pytest.mark.parametrize("deg", [10, 20, 40, 60])
def test_beam_omega_matches_f0(deg):
    th = math.radians(deg)
    assert abs(S.beam_omega(th) / ph.light_omega(th) - 1) < 1e-4


@pytest.mark.parametrize("deg", [10, 20, 40, 60])
def test_beam_truncation_small(deg):
    assert S.beam_truncation(math.radians(deg)) < 0.03


def test_beam_texture_centre_and_edge():
    th = math.radians(20)
    cf, cb = S.beam_cutoffs(th)
    tex = S.beam_texture(th, cf, n=256)[..., 0]
    assert tex.max() > 0.99 and tex[0, 128] < 0.01
    assert cb is None and S.beam_cutoffs(math.radians(60))[1] is not None


def test_cells_deterministic_and_configs():
    a = C.sample_scenes("water_murky", 5, seed=3, n_retro=1)
    b = C.sample_scenes("water_murky", 5, seed=3, n_retro=1)
    assert a == b
    assert len(C.scene_configs(a[0])) == 6 and len(C.scene_configs(a[-1])) == 5
    for sc in a[:5]:
        assert 0.5 <= sc["tau"] <= 3.0
        for _, g in C.scene_configs(sc):
            L = g["lights"][0]
            # every light aims at the target centre
            assert abs(math.atan2(-L["y"], g["r"] - L["x"]) - L["aim"]) < 1e-12


def test_detect_matches_camera_pd():
    """f0ref.detect on F0's native electrons reproduces camera_pd's SNR and P_d."""
    m = DOM.medium("murky")
    g = {"r": 2.0, "size": 1.0, "rho": 0.15, "lights": [
        {"x": 0.0, "y": 1.0, "aim": math.atan2(-1.0, 2.0), "theta": math.radians(20), "flux": 1000.0}]}
    f = f0ref.f0_radiance(g, m, CAMP)
    L = g["lights"][0]
    out = ph.camera_pd((0, 0), [[2.0, 0.0]], ph.make_lights(0, 1.0, L["aim"], L["theta"], 1000.0),
                       f0ref.medium_vec(m), CAMP, ph.target_params(0.15, 0, math.radians(1), 1.0, 1.0),
                       pd_floor=0.0, force_b=True)
    npx = (1.0 * CAMP[ph.CFPX] / 2.0) ** 2
    d = f0ref.detect(f["N_sig_native"], f["B_native"], CAMP, npx)
    assert abs(d["snr"] / out.snr[0] - 1) < 1e-9
    assert abs(d["pd"] - out.pd[0]) < 1e-9
    # image convention conserves total light
    k = CAMP[ph.CK]
    assert abs((f["L_sig"] + f["L_veil"]) * k - (out.n_sig[0] + out.b[0])) / (out.n_sig[0] + out.b[0]) < 1e-9


# ------------------------------------------------------------------------------------------ mitsuba
mi = pytest.importorskip("mitsuba")


@pytest.fixture(scope="module")
def mit():
    return S.mi_init(threads=4)


def test_inverse_square_and_beam_profile(mit):
    from lumen.f2 import validate
    for case, ratio, _ in validate.inverse_square():
        assert abs(ratio - 1) < 0.01, case


def test_beer_lambert(mit):
    from lumen.f2 import validate
    for case, ratio, rse in validate.beer_lambert(passes=8):
        assert abs(ratio - 1) < max(0.02, 4 * rse), case


def test_single_scatter_matches_f0_quadrature(mit):
    from lumen.f2 import validate
    for case, ratio, rse in validate.single_scatter(CAMP, rel_tol=0.02):
        assert abs(ratio - 1) < max(0.04, 4 * rse), (case, ratio, rse)
