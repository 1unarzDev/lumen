"""AIRFIX changes 5 + 6 (kernel level): partial-occlusion visible fractions (numba == numpy reference), the 3-D
altitude camera model (reduces to the 2-D kernel at z = 0) and the slant canopy transmission twin."""
import math

import numpy as np
import pytest

from lumen.params import load_domain
from lumen.photometry import f0 as ph
from lumen.photometry.calib import domain_camera_inputs
from lumen.world.air import slant_transmission

DR = load_domain("drone")


def _lights2d():
    th = DR.beam_half_rad()
    return ph.make_lights([0.0, 0.15, 4.0], [0.0, 0.0, -3.0], [0.0, 0.0, 0.7], [th[1], th[1], th[2]],
                          [3200.0, 1600.0, 3200.0], cells=[0, 0, 7])


@pytest.mark.parametrize("band", ["dark", "fog", "smoke"])
@pytest.mark.parametrize("inc", ["const", "sphere"])
def test_vis_numba_equals_numpy_reference(band, inc):
    med, camp, tgt = domain_camera_inputs(DR, band, "dark", incidence=inc)
    rng = np.random.default_rng(1)
    cells = rng.uniform(1.0, 25.0, (150, 2))
    L = _lights2d()
    vc = rng.uniform(0.0, 1.0, len(cells))
    vc[:5] = 0.0
    vl = rng.uniform(0.0, 1.0, (len(cells), len(L)))
    a = ph.camera_pd((0.0, 0.0), cells, L, med, camp, tgt, vis_cam=vc, vis_light=vl, pd_floor=0.0)
    b = ph.camera_pd_ref((0.0, 0.0), cells, L, med, camp, tgt, vis_cam=vc, vis_light=vl, pd_floor=0.0)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12)
    assert np.all(a.pd[:5] == 0.0)
    ones = ph.camera_pd((0.0, 0.0), cells, L, med, camp, tgt, vis_cam=np.ones(len(cells)),
                        vis_light=np.ones((len(cells), len(L))))
    plain = ph.camera_pd((0.0, 0.0), cells, L, med, camp, tgt)
    for x, y in zip(ones, plain):                       # v = 1 is exactly the legacy arithmetic
        assert np.array_equal(x, y)
    full = ph.camera_pd((0.0, 0.0), cells, L, med, camp, tgt, vis_cam=vc, vis_light=np.ones_like(vl))
    assert np.all(full.pd <= plain.pd + 1e-15) and np.all(a.pd <= full.pd + 1e-15)


@pytest.mark.parametrize("band", ["dark", "fog", "dense_smoke"])
@pytest.mark.parametrize("inc", ["const", "sphere"])
def test_3d_kernel_reduces_to_2d_at_zero_height(band, inc):
    med, camp, tgt = domain_camera_inputs(DR, band, "dark", incidence=inc)
    if inc == "const":
        tgt = ph.target_params(*tgt[:5], incidence="const")
    rng = np.random.default_rng(2)
    cells = rng.uniform(0.5, 25.0, (120, 2))
    L = _lights2d()
    L[:, ph.LCELL] = -1
    L3 = ph.make_lights3(L[:, ph.LX], L[:, ph.LY], 0.0, np.stack([np.cos(L[:, ph.LAIM]), np.sin(L[:, ph.LAIM]),
                                                                  np.zeros(len(L))], 1), L[:, ph.LTH], 1.0)
    L3[:, ph.L3I0] = L[:, ph.LI0]
    a = ph.camera_pd((0.3, -0.2), cells, L, med, camp, tgt, pd_floor=0.0)
    b = ph.camera_pd_3d((0.3, -0.2, 0.0), cells, L3, med, camp, tgt, pd_floor=0.0)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-12)


def test_altitude_decides_camera_in_fog():
    """Fog (camera r50 ~12 m): a nadir camera+light sees a ground target from 10 m, not from 30 m."""
    med, camp, tgt = domain_camera_inputs(DR, "fog", "dark")
    th = DR.beam_half_rad()[1]
    out = {}
    for H in (10.0, 30.0):
        L3 = ph.make_lights3(0.15, 0.0, H, (0.0, 0.0, -1.0), th, 3200.0)
        out[H] = ph.camera_pd_3d((0.0, 0.0, H), [[0.0, 0.0], [3.0, 0.0]], L3, med, camp, tgt).pd
    assert out[10.0][0] > 0.5 and out[30.0].max() < 0.05
    medd, campd, tgtd = domain_camera_inputs(DR, "dark", "dark")
    L3 = ph.make_lights3(0.15, 0.0, 30.0, (0.0, 0.0, -1.0), th, 3200.0)
    assert ph.camera_pd_3d((0.0, 0.0, 30.0), [[0.0, 0.0]], L3, medd, campd, tgtd).pd[0] > 0.5


def test_slant_vis_matches_air_reference():
    rng = np.random.default_rng(3)
    tau = rng.uniform(0.05, 1.0, (30, 30))
    h = 2.0
    for _ in range(200):
        s = tuple(rng.integers(0, 30, 2))
        d = tuple(rng.integers(0, 30, 2))
        H = float(rng.uniform(21.0, 60.0))
        ref = slant_transmission(tau, h, s, d, altitude_m=H)
        got = ph.slant_vis(tau.ravel(), 30, 30, h, (s[1] + 0.5) * h, (s[0] + 0.5) * h, H, (d[1] + 0.5) * h,
                           (d[0] + 0.5) * h, 20.0, 5.0, 4)
        assert got == pytest.approx(ref, rel=1e-9)


def test_thermal_vis_and_slant_range():
    th = DR.modality("thermal")
    scale = th["dT_K"] * 1000.0 / th["net_d_mK"]
    sf = DR.data["targets"]["size_m"] * th["f_px"]
    args = (scale, 0.039, sf, th["n50_px"], th["n_cap"], th["snr_th"], th["snr_s"])
    p1 = ph._thermal_pd_r(40.0, 1.0, *args)
    p5 = ph._thermal_pd_r(40.0, 0.3, *args)
    p_far = ph._thermal_pd_r(math.hypot(40.0, 30.0), 1.0, *args)
    assert p1 > p5 > 0 and p1 > p_far
