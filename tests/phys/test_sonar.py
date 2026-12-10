"""lumen.phys.sonar: Francois-Garrison absorption vs NPL's reference implementation, TL, noise, datasheet max ranges
from the sonar equation, ROC behaviour (Rayleigh and K), reverberation, geometry, scan period, throughput."""
from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.25")

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lumen.core.types import Lights, Medium, SensorPose, SurfacePhys, TargetPhys
from lumen.phys import sonar as S

LIGHTS = Lights(jnp.zeros((1, 3)), jnp.array([[1.0, 0, 0]]), jnp.zeros(1), jnp.zeros(1), jnp.ones(1),
                jnp.zeros(1, jnp.int32), jnp.zeros(1))
SONARS = {"oculus_lf": S.OCULUS_LF, "oculus_hf": S.OCULUS_HF, "gemini": S.GEMINI, "ping360": S.PING360,
          "omniscan_fs": S.OMNISCAN_FS}


def water(f_khz, c_vis=0.4, T=S.REF_T, Sal=S.REF_S, D=S.REF_D):
    f = lambda x: jnp.asarray(x, jnp.float32)
    return Medium(c=jnp.full(3, c_vis), omega=jnp.full(3, 0.5), g=f(0.92), back_beta=f(0.0), back_g2=f(0.0),
                  c_nir=f(2.0), beta_pi_nir=f(0.0), c_lwir=f(1e3), alpha_ac=S.alpha_fg(f_khz, T, Sal, D),
                  ambient_lux=f(0.0), is_water=f(1.0))


def target(ts, w=0.5, h=0.5):
    f = lambda x: jnp.asarray(x, jnp.float32)
    i = lambda x: jnp.asarray(x, jnp.int32)
    return TargetPhys(f(w), f(h), jnp.full(3, 0.5), f(0.3), f(0.0), f(ts), f(0.0), i(0), i(0), i(0))


POSE = SensorPose(jnp.array([0.0, 0.0, -5.0], jnp.float32), jnp.eye(3, dtype=jnp.float32))
CAP = jax.jit(S.capability)


def cap(spec, r, ts, med=None, ctx=None, z=-5.0, y=0.0, pose=POSE):
    med = water(float(spec.f_khz)) if med is None else med
    ctx = S.default_ctx(S.REF_SEA_STATE) if ctx is None else ctx
    return CAP(spec, pose, LIGHTS, jnp.zeros(1), jnp.array([r, y, z], jnp.float32), target(ts), med, ctx=ctx)


# ------------------------------------------------------------------------------------------------ propagation
# Reference values computed with NPL's own JavaScript implementation of Francois & Garrison 1982
# (resource.npl.co.uk/acoustics/techguides/seaabsorption, function alpha_FrancoisGarrison), dB/km.
NPL_FG = [((100, 10, 35, 0, 8), 33.63031641787126), ((300, 10, 35, 0, 8), 73.13931091527795),
          ((450, 10, 35, 10, 8), 109.57012604126119), ((720, 10, 35, 10, 8), 208.51286132504404),
          ((750, 10, 35, 10, 8), 222.25475189389613), ((750, 4, 35, 0, 8), 257.1284726011641),
          ((750, 25, 35, 0, 8), 236.85964990099615), ((1200, 10, 35, 10, 8), 495.17207257679485),
          ((1000, 10, 35, 0, 8), 358.578585475564), ((750, 15, 0, 5, 7), 145.96891838689922)]


@pytest.mark.parametrize("args,ref", NPL_FG)
def test_francois_garrison_matches_npl(args, ref):
    assert float(S.alpha_fg(*args)) * 1e3 == pytest.approx(ref, rel=1e-4)


def test_transmission_loss_and_noise():
    a = float(S.alpha_fg(750.0))
    assert float(S.transmission_loss(100.0, a)) == pytest.approx(40.0 + 100.0 * a, abs=1e-4)
    assert float(S.transmission_loss(50.0, a)) == pytest.approx(20 * math.log10(50) + 50 * a, abs=1e-4)
    # Mellen thermal noise dominates at MHz: NSD(750 kHz, calm) = -15 + 20 log10(750)
    assert float(S.noise_spectral_density(750.0, 0.0)) == pytest.approx(-15 + 20 * math.log10(750), abs=0.05)
    assert float(S.noise_spectral_density(10.0, 6.0)) > float(S.noise_spectral_density(10.0, 1.0))
    assert float(S.directivity_index(1 * math.pi / 180, 20 * math.pi / 180)) == pytest.approx(33.14, abs=0.01)


# ------------------------------------------------------------------------------------------------ datasheet ranges
def _r50(spec, ts):
    lo, hi = float(spec.r_min) + 0.5, 400.0
    sp = spec._replace(r_max=jnp.asarray(1e4, jnp.float32))
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if float(cap(sp, mid, ts).p_det) >= 0.5:
            lo = mid
        else:
            hi = mid
    return lo


def _reference_detector(spec):
    """The datasheet max-range convention: Rayleigh background, no discrete clutter, no image floor."""
    return spec._replace(k_shape=jnp.asarray(0.0, jnp.float32), disc_q=jnp.asarray(0.0, jnp.float32),
                         floor_w=jnp.asarray(0.0, jnp.float32))


def _thermal(spec):
    """The optimistic end of the floor sweep: thermal noise + reverberation only (floor_w = 0)."""
    return spec._replace(floor_w=jnp.asarray(0.0, jnp.float32))


@pytest.mark.parametrize("name", list(SONARS))
def test_datasheet_max_range_reproduced(name):
    """TS_REF (from the Gemini's published source level at its 120 m datasheet range) is detected at 50 % exactly at
    each sonar's datasheet max range, through the full capability path (geometry, TL, noise, DI, ROC) with the
    reference (Rayleigh) detector. For Gemini this checks the TS_REF derivation; for the others derive_esl."""
    assert _r50(_reference_detector(SONARS[name]), S.TS_REF) == pytest.approx(S.DATASHEET_MAX_RANGE[name], rel=0.01)


def test_uatd_detector_shortens_reference_range():
    """The default (UATD-calibrated K + discrete) detector needs ~12 dB more SNR at P_fa 1e-6 than the Rayleigh
    reference, so TS_REF is reached short of the datasheet range."""
    for name in ("gemini", "oculus_lf"):
        r = _r50(_thermal(SONARS[name]), S.TS_REF)
        assert 0.6 * S.DATASHEET_MAX_RANGE[name] < r < 0.95 * S.DATASHEET_MAX_RANGE[name]


def test_reference_target_and_source_levels_are_plausible():
    assert -5.0 < S.TS_REF < 3.0                   # a ~1-2 m sphere-equivalent target for "max range"
    assert 140.0 < S.PING360_SL < 230.0            # lower bound (50 m is a range-setting cap)
    assert float(S.GEMINI.esl_db) == pytest.approx(198.0 + 10 * math.log10(70e-6), abs=1e-3)
    assert S.ping360_tau(50.0) == pytest.approx(8000 * 50 / 1500 * 1e-6)
    assert S.TS_ROV_BLUEROV2 == pytest.approx(-18.5, abs=0.1)
    assert float(S.ts_sphere(2.0)) == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------------------------------------ ROC
def test_pd_monotone_in_range_ts_and_pfa():
    sp = _thermal(S.OCULUS_LF)
    p_r = [float(cap(sp, r, -15.0).p_det) for r in (10, 40, 70, 90, 100, 110)]
    assert all(a >= b - 1e-7 for a, b in zip(p_r, p_r[1:])) and p_r[0] > 0.99 and p_r[-1] < 0.5
    p_ts = [float(cap(sp, 95.0, ts).p_det) for ts in (-30, -20, -15, -10, 0)]
    assert all(a <= b + 1e-7 for a, b in zip(p_ts, p_ts[1:]))
    p_fa = [float(cap(sp._replace(p_fa=jnp.asarray(q)), 95.0, -15.0).p_det) for q in (1e-8, 1e-6, 1e-4, 1e-2)]
    assert all(a <= b + 1e-7 for a, b in zip(p_fa, p_fa[1:]))


def test_rayleigh_roc_closed_form_and_k_distribution():
    q = 1e-4
    assert float(S._p_d_rayleigh(0.0, q)) == pytest.approx(q, rel=1e-5)
    snr = 10.0 ** 1.5
    assert float(S._p_d_rayleigh(snr, q)) == pytest.approx(q ** (1 / (1 + snr)), rel=1e-5)
    n, er = 1e-3, 1.0
    # zero signal -> P_d = P_fa (threshold calibrated on the K background)
    assert float(S._p_d_k(0.0, n, er, q, 1.0)) == pytest.approx(q, rel=0.05)
    # large shape -> Rayleigh; spiky clutter (small shape) needs a higher threshold -> lower P_d at equal mean SNR
    es = 30.0
    pr = float(S._p_d_rayleigh(es / (n + er), q))
    assert float(S._p_d_k(es, n, er, q, 200.0)) == pytest.approx(pr, abs=0.02)
    pk = [float(S._p_d_k(es, n, er, q, nu)) for nu in (0.5, 2.0, 20.0)]
    assert pk[0] < pk[1] < pk[2] <= pr + 0.02


def test_bottom_reverberation_lowers_snr_and_k_option():
    sp = _thermal(S.OCULUS_LF)
    p = SensorPose(jnp.array([0.0, 0.0, -5.0], jnp.float32),
                   jnp.asarray([[math.cos(0.12), 0, math.sin(0.12)], [0, 1, 0], [-math.sin(0.12), 0, math.cos(0.12)]],
                               jnp.float32))                         # boresight 6.9 deg down: beam reaches the seabed
    c_free = S.default_ctx(2.0)
    c_bot = c_free._replace(bottom_depth=jnp.asarray(10.0), bottom_sb_db=jnp.asarray(-10.0))
    a = cap(sp, 50.0, -20.0, ctx=c_free, z=-9.5, pose=p)
    b = cap(sp, 50.0, -20.0, ctx=c_bot, z=-9.5, pose=p)
    assert float(b.snr) < float(a.snr)
    pk = [float(cap(sp._replace(k_shape=jnp.asarray(nu)), 50.0, -40.0, ctx=c_bot, z=-9.5, pose=p).p_det)
          for nu in (0.0, 0.5, 5.0)]
    assert pk[1] <= pk[2] + 1e-6 and all(0.0 <= x <= 1.0 for x in pk)


# ------------------------------------------------------------------------------------------------ geometry
def test_geometry_fov_sigma_and_media():
    sp = S.OCULUS_LF
    c = cap(sp, 40.0, -15.0)
    assert float(c.sigma_z) == pytest.approx(40.0 * float(sp.vbw) / math.sqrt(12), rel=1e-5)
    assert float(c.sigma_xr) == pytest.approx(S.XR_SPREAD_DEFAULT * 40.0 * float(sp.hbw) / math.sqrt(12), rel=1e-5)
    c2 = cap(sp._replace(xr_spread=jnp.asarray(1.5, jnp.float32)), 40.0, -15.0)
    assert float(c2.sigma_xr) == pytest.approx(1.5 * 40.0 * float(sp.hbw) / math.sqrt(12), rel=1e-5)
    assert float(c.sigma_z) > 5 * float(c.sigma_xr) and np.all(np.asarray(c.p_attr) == 0.0)
    assert float(cap(sp, 40.0, -15.0, y=100.0).in_fov) == 0.0          # outside 130 deg
    assert float(cap(sp, 40.0, -15.0, z=-30.0).in_fov) == 0.0          # outside the 20 deg vertical beam
    assert float(cap(sp, 130.0, -15.0).in_fov) == 0.0                  # beyond range setting
    murky = water(750.0, c_vis=3.0)
    assert float(cap(sp, 80.0, -15.0, med=murky).p_det) == pytest.approx(float(cap(sp, 80.0, -15.0).p_det))
    air = water(750.0)._replace(is_water=jnp.asarray(0.0))
    assert float(cap(sp, 20.0, -15.0, med=air).p_det) == 0.0
    hh, hv, rmin, rmax = S.fov(S.PING360)
    assert float(hh) == pytest.approx(math.pi) and float(rmax) == 50.0
    assert float(S.power_w(S.PING360)) == 5.0


def test_ping360_revisit_from_range_setting():
    assert float(S.revisit_s(S.ping360(1.0))) == pytest.approx(3.42, rel=1e-4)
    assert float(S.revisit_s(S.ping360(50.0))) == pytest.approx(33.0, rel=1e-4)
    assert float(S.revisit_s(S.PING360, 10.0)) < float(S.revisit_s(S.PING360, 30.0))
    assert float(S.revisit_s(S.OCULUS_LF)) == pytest.approx(max(1 / 40.0, 2 * 120 / 1500))


def test_clutter_and_map_range():
    sp = _thermal(S.GEMINI)          # the seabed-object term is checked on the thermal end (the floor hides TS -20)
    ctx = S.default_ctx(2.0)._replace(bottom_depth=jnp.asarray(8.0), clutter_density=jnp.asarray(0.01))
    p = SensorPose(jnp.array([0.0, 0.0, -2.0], jnp.float32),
                   jnp.asarray([[math.cos(0.2), 0, math.sin(0.2)], [0, 1, 0], [-math.sin(0.2), 0, math.cos(0.2)]],
                               jnp.float32))
    r = jnp.array([5.0, 20.0, 40.0, 200.0])
    cd = np.asarray(S.clutter_density(sp, p, water(720.0), ctx, r))
    # background clusters: P_fa per cell, discrete exceedances (all of P_fa at 1e-6) grouped over xr_spread cells
    x_t = float(S.spec_threshold(sp))
    per_cell = float(S._p_body(x_t, sp.k_shape)) + float(S._p_disc(x_t, sp.disc_q, sp.disc_db_dec)) / float(sp.xr_spread)
    assert per_cell == pytest.approx(float(sp.p_fa) / float(sp.xr_spread), rel=0.05)
    cell = per_cell / (float(sp.dr) * 5.0 * float(sp.hbw))
    assert cd[0] == pytest.approx(cell, rel=1e-4)                     # beam not yet on the seabed at 5 m
    assert cd[2] > per_cell / (float(sp.dr) * 40.0 * float(sp.hbw))   # discrete seabed objects detected on the seabed
    assert cd[3] == 0.0                                               # beyond the range setting
    wall = SurfacePhys(jnp.asarray(0.3), jnp.asarray(-30.0))
    m = [float(S.max_map_range(s, POSE, water(float(s.f_khz)), wall)) for s in SONARS.values()]
    assert all(0.0 < x <= float(s.r_max) + 1e-3 for x, s in zip(m, SONARS.values()))


def test_throughput_1e5_pairs():
    n = 100_000
    xy = jax.random.uniform(jax.random.PRNGKey(0), (n, 2), minval=-80.0, maxval=80.0)
    tp = jnp.concatenate([xy, jnp.full((n, 1), -6.0)], 1)
    T = jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), target(-15.0))
    ctx = S.default_ctx(2.0)._replace(bottom_depth=jnp.asarray(10.0))
    med = water(750.0)
    rates = {}
    for nu in (0.0, 1.0):
        sp = S.OCULUS_LF._replace(k_shape=jnp.asarray(nu))
        f = jax.jit(jax.vmap(lambda q, t: S.capability(sp, POSE, LIGHTS, jnp.zeros(1), q, t, med, ctx=ctx)))
        f(tp, T).p_det.block_until_ready()
        t0 = time.perf_counter()
        for _ in range(5):
            f(tp, T).p_det.block_until_ready()
        rates[nu] = 5 * n / (time.perf_counter() - t0)
    print(f"\nsonar capability evals/s ({jax.devices()[0].platform}): Rayleigh {rates[0.0]:.3e}, K {rates[1.0]:.3e}")
    assert min(rates.values()) > 1e5
