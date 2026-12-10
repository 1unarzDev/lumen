"""MSCAL: opt-in multiple-scattering correction of F0 (lumen.photometry.mscal). Flag OFF must be bit-identical to the
legacy F0; flag ON must apply exactly the fitted per-light signal / veil factors in both implementations."""
from __future__ import annotations

import math

import numpy as np
import pytest

from lumen.params import load_domain
from lumen.photometry import f0 as ph
from lumen.photometry import mscal

WATER = load_domain("water")


def _setup(band="murky", domain=WATER):
    m = domain.medium(band)
    camp = ph.camera_params(domain.modality("camera"), 0.0)
    return m, camp


@pytest.fixture(autouse=True)
def _flag_off():
    ph.set_ms_correction(False)
    yield
    ph.set_ms_correction(False)


def _random_case(rng, n_cells=25, n_lights=3):
    cells = rng.uniform(-6, 6, (n_cells, 2))
    cells[:, 0] = np.abs(cells[:, 0]) + 0.5
    L = ph.make_lights(rng.uniform(-2, 2, n_lights), rng.uniform(-2, 2, n_lights), rng.uniform(-1, 1, n_lights),
                       np.radians(rng.choice([10, 20, 40, 60], n_lights)), rng.uniform(100, 3000, n_lights))
    return cells, L


# ------------------------------------------------------------------------------------------------- flag OFF
def test_default_is_off_and_vector_unchanged():
    assert not ph.ms_correction_enabled()
    for dom, bands in (("water", ["clear", "turbid", "murky", "very_turbid"]), ("drone", ["fog", "dense_fog"]),
                       ("swarm", ["smoke"])):
        d = load_domain(dom)
        for b in bands:
            m = d.medium(b)
            legacy = ph.medium_vec(m["sigma"], m.get("omega", 0.9), m.get("g", 0.9), back_lobe=m.get("back_lobe"))
            v = ph.medium_vec_for(m)
            assert v.shape == legacy.shape and v.tobytes() == legacy.tobytes()
            assert ph.medium_vec_for(m, ms_correction=False).tobytes() == legacy.tobytes()


@pytest.mark.parametrize("band", ["clear", "turbid", "murky"])
def test_block_with_flag_zero_is_bit_identical(band):
    """A block present but disabled (flag 0) runs the legacy arithmetic exactly (numba and numpy)."""
    m, camp = _setup(band)
    base = ph.medium_vec_for(m)
    blk = mscal.ms_block_for(m).copy()
    blk[0] = 0.0
    off_blk = ph.medium_vec(m["sigma"], m["omega"], m["g"], ms=blk)
    rng = np.random.default_rng(3)
    for inc in ("const", "sphere"):
        tgt = ph.target_params(0.15, 0.0, 0.02, 1.0, 1.0, incidence=inc)
        cells, L = _random_case(rng)
        for fn in (ph.camera_pd, ph.camera_pd_ref):
            a = fn((0, 0), cells, L, base, camp, tgt, force_b=True)
            b = fn((0, 0), cells, L, off_blk, camp, tgt, force_b=True)
            for x, y in zip(a, b):
                assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


def test_global_flag_restores():
    m, _ = _setup()
    ph.set_ms_correction(True)
    assert ph.medium_vec_for(m).size == mscal.MS_LEN
    ph.set_ms_correction(False)
    assert ph.medium_vec_for(m).size == 5


# ------------------------------------------------------------------------------------------------- flag ON
@pytest.mark.parametrize("band", ["clear", "turbid", "murky", "very_turbid"])
def test_numba_matches_numpy_reference_on(band):
    m, camp = _setup(band)
    med = ph.medium_vec_for(m, ms_correction=True)
    assert med.size == mscal.MS_LEN and med[mscal.MS_FLAG] == 1.0
    rng = np.random.default_rng(11)
    for inc in ("const", "sphere"):
        tgt = ph.target_params(0.05, 0.0, 0.02, 1.0, 1.0, incidence=inc)
        cells, L = _random_case(rng)
        a = ph.camera_pd((0, 0), cells, L, med, camp, tgt, force_b=True)
        b = ph.camera_pd_ref((0, 0), cells, L, med, camp, tgt, force_b=True)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("band,y,x,th", [("murky", 0.25, 0.0, 20), ("murky", 2.0, 0.0, 40), ("turbid", 1.0, 0.0, 10),
                                         ("turbid", 0.6, 2.0, 60), ("clear", 3.0, 0.0, 20)])
def test_single_light_factors_exact(band, y, x, th):
    """One light: N_sig scales by f_s and the scattered veil (B - glow) by f_v, as mscal.factors says."""
    m, camp = _setup(band)
    tgt = ph.target_params(0.05, 0.0, 0.02, 1.0, 1.0)
    R = 2.2 / m["sigma"]
    cells = np.array([[R, 0.0]])
    aim = math.atan2(-y, R - x)
    L = ph.make_lights(x, y, aim, math.radians(th), 3000.0)
    off = ph.camera_pd((0, 0), cells, L, ph.medium_vec_for(m), camp, tgt, force_b=True, pd_floor=0.0)
    on = ph.camera_pd((0, 0), cells, L, ph.medium_vec_for(m, ms_correction=True), camp, tgt, force_b=True,
                      pd_floor=0.0)
    s = m["sigma"]
    rl = math.hypot(R - x, y)
    fs, fv = mscal.factors(mscal.ms_block_for(m), s * R, s * rl, s * abs(y), x / R, math.radians(th))
    med0 = ph.medium_vec_for(m)
    g = float(ph._glow_frac_np(np.array([R]), 1.0, med0[0], med0[3], med0[4])[0]) / math.exp(-s * R)
    np.testing.assert_allclose(on.n_sig[0] / off.n_sig[0], fs, rtol=1e-10)
    veil_off = off.b[0] - off.n_sig[0] * g
    veil_on = on.b[0] - on.n_sig[0] * g
    np.testing.assert_allclose(veil_on / veil_off, fv, rtol=1e-8)


def test_factors_clamped_outside_fitted_range():
    blk = mscal.ms_block_for(WATER.medium("murky"))
    a = mscal.factors(blk, 50.0, 50.0, 50.0, 1.0, math.radians(20))
    b = mscal.factors(blk, 1e3, 1e3, 1e3, 1.0, math.radians(20))
    assert np.allclose(a, b)
    assert all(mscal.F_MIN <= float(v) <= mscal.F_MAX for v in a)


def test_band_lookup():
    t = mscal.load_table()
    assert set(t["bands"]) >= {"water_clear", "water_turbid", "water_murky", "fog_V50", "fog_V20", "smoke"}
    assert mscal.ms_block_for(WATER.medium("dark")) is None
    clear = mscal.ms_block_for(WATER.medium("clear"))
    mod = mscal.ms_block_for(WATER.medium("moderate"))
    # moderate / very_turbid now have their own F2 rows (lumen-w4f2-1 calibration scenes): exact-match entries
    assert {"water_moderate", "water_very_turbid"} <= set(t["bands"])
    np.testing.assert_allclose(mod, mscal._block(t["bands"]["water_moderate"]))
    np.testing.assert_allclose(mscal.ms_block_for(WATER.medium("very_turbid")),
                               mscal._block(t["bands"]["water_very_turbid"]))
    # a water-like medium between two fitted bands interpolates log f linearly in omega
    m = dict(WATER.medium("clear"))
    m["omega"] = 0.5 * (WATER.medium("clear")["omega"] + WATER.medium("moderate")["omega"])
    np.testing.assert_allclose(mscal.ms_block_for(m), 0.5 * clear + 0.5 * mod)
    # above the fitted water omega range (harbour): held at the highest-omega fitted band (very_turbid)
    np.testing.assert_allclose(mscal.ms_block_for(WATER.medium("harbour")),
                               mscal.ms_block_for(WATER.medium("very_turbid")))
    drone = load_domain("drone")
    assert mscal.ms_block_for(drone.medium("fog")) is not None
    assert mscal.ms_block_for(drone.medium("haze")) is None      # back-lobe medium without F2 rows: no correction


def test_correction_direction_matches_gate_f2():
    """Signal raised (F2 > F0 everywhere in GATE-F2), lateral veil raised relative to co-located in turbid water."""
    blk = mscal.ms_block_for(WATER.medium("turbid"))
    s = WATER.medium("turbid")["sigma"]
    fs, _ = mscal.factors(blk, 2.0, 2.0, 0.0, 0.0, math.radians(20))
    assert fs > 1.3
    _, fv_colo = mscal.factors(blk, 2.0, 2.0, s * 0.25, 0.0, math.radians(20))
    _, fv_lat = mscal.factors(blk, 2.0, 2.0, s * 3.0, 0.0, math.radians(20))
    assert fv_lat > fv_colo


def test_env_uses_flag():
    from lumen.sim.env import Env, TeamSpec
    from lumen.world.scene import make_scene
    sc = make_scene("open", seed=1, size_m=20.0, domain=WATER)
    team = TeamSpec.from_codes(["LC", "LC"], WATER)
    e0 = Env(sc, team, WATER, band="murky", seed=1)
    ph.set_ms_correction(True)
    e1 = Env(sc, team, WATER, band="murky", seed=1)
    ph.set_ms_correction(False)
    assert e0.medium.size == 5 and e1.medium.size == mscal.MS_LEN


def test_3d_kernel_ignores_block():
    m, camp = _setup("turbid")
    tgt = ph.target_params(0.05, 0.0, 0.02, 1.0, 1.0)
    L3 = ph.make_lights3([0.0], [0.0], [5.0], [(0.0, 0.0, -1.0)], [math.radians(30)], [3000.0])
    cells = np.array([[1.0, 0.5], [2.0, -1.0]])
    a = ph.camera_pd_3d((0.0, 0.0, 5.0), cells, L3, ph.medium_vec_for(m), camp, tgt, force_b=True)
    b = ph.camera_pd_3d((0.0, 0.0, 5.0), cells, L3, ph.medium_vec_for(m, ms_correction=True), camp, tgt,
                        force_b=True)
    for x, y in zip(a, b):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


def test_headlamp_anchor_still_in_band_with_correction():
    """CALIB-F0's water anchor (co-located headlamp 1-2 attenuation lengths, Jaffe 1988) still holds with the
    correction on at the unchanged C_L = 0.36 (so C_L needs no refit)."""
    from lumen.photometry.calib import headlamp_range
    ph.set_ms_correction(True)
    try:
        for b in ("clear", "turbid", "murky", "very_turbid"):
            lo, hi = WATER.calib_band(b)
            r = headlamp_range(WATER, b, "dark")
            assert lo <= r <= hi, (b, r, lo, hi)
    finally:
        ph.set_ms_correction(False)
