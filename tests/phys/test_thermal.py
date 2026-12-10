"""lumen.phys.thermal: Johnson/TTPF detection ranges vs FLIR TN_0002, NETD and LWIR extinction limits, water cut-off,
person in water (head and shoulders only), warm attribute, throughput."""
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

from lumen.core.types import ATTR_WARM, ClutterCtx, Lights, Medium, SensorPose, SurfacePhys, TargetPhys
from lumen.phys import thermal as TH

LIGHTS = Lights(jnp.zeros((1, 3)), jnp.array([[1.0, 0, 0]]), jnp.zeros(1), jnp.zeros(1), jnp.ones(1),
                jnp.zeros(1, jnp.int32), jnp.zeros(1))


def medium(c_lwir=0.0, water=0.0):
    f = lambda x: jnp.asarray(x, jnp.float32)
    return Medium(c=jnp.zeros(3), omega=jnp.ones(3), g=f(0.85), back_beta=f(0.0), back_g2=f(0.0), c_nir=f(0.0),
                  beta_pi_nir=f(0.0), c_lwir=f(c_lwir), alpha_ac=f(0.0), ambient_lux=f(0.0), is_water=f(water))


def target(w, h, dT=8.0):
    f = lambda x: jnp.asarray(x, jnp.float32)
    i = lambda x: jnp.asarray(x, jnp.int32)
    return TargetPhys(f(w), f(h), jnp.full(3, 0.5), f(0.3), f(0.0), f(-20.0), f(dT), i(0), i(0), i(1))


POSE = SensorPose(jnp.array([0.0, 0.0, 2.0], jnp.float32), jnp.eye(3, dtype=jnp.float32))
CAP = jax.jit(TH.capability)


def cap(spec, r, tgt, med=None, zc=None, pose=POSE):
    zc = 2.0 if zc is None else zc                       # level line of sight unless given
    med = medium() if med is None else med
    return CAP(spec, pose, LIGHTS, jnp.zeros(1), jnp.array([r, 0.0, zc], jnp.float32), tgt, med)


def r50(spec, tgt, med=None, zc=None):
    lo, hi = 1.0, 5000.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if float(cap(spec, mid, tgt, med, zc).p_det) >= 0.5:
            lo = mid
        else:
            hi = mid
    return lo


FLIR_OBS = dict(n50_det=TH.N50_DETECT_FLIR, sigma_clutter=0.0)    # FLIR TN_0002 human observer, NETD-limited scene


def test_detection_range_matches_flir_tn0002_with_observer_n50():
    """FLIR TN_0002 (human observer): 1.5 px across a 0.75 m critical dimension at 50 %. Boson 640 14 mm: IFOV
    0.857 mrad -> 0.75 / (1.5 x 0.857e-3) = 583 m; Lepton 3.5 (57 deg / 160 px) -> 74 m. (These were the module
    defaults before the automated-detector N50 and the clutter term; the geometry check keeps them explicitly.)"""
    sq = target(0.75, 0.75, dT=8.0)
    assert r50(TH.boson640(**FLIR_OBS), sq) == pytest.approx(0.75 / (1.5 * 12e-6 / 14e-3), rel=0.03)
    assert r50(TH.lepton35(**FLIR_OBS), sq) == pytest.approx(
        0.75 / (1.5 * 2 * math.tan(28.5 * math.pi / 180) / 160), rel=0.03)
    # standing person 1.8 x 0.5: sqrt(area) critical dimension (0.95 m) -> within 30 % of FLIR's 0.75 m tables
    assert r50(TH.boson640(**FLIR_OBS), target(0.5, 1.8)) == pytest.approx(583.0, rel=0.30)


def test_automated_detector_n50_scales_range():
    """Default N50 = 13.9 px across sqrt(w h) (Pohang LWIR fit, CHECK_camera_maritime.md): a warm target's 50 %
    range is 1.5 / 13.9 of the human-observer range (TTPF(1) = 0.5, SNR saturated), and the warm-attribute N50 keeps
    FLIR's recognition / detection ratio (4)."""
    sq = target(0.75, 0.75, dT=8.0)
    assert float(TH.BOSON640.n50_det) == pytest.approx(13.9)
    assert float(TH.BOSON640.n50_rec) == pytest.approx(4.0 * 13.9, rel=1e-5)
    assert r50(TH.BOSON640, sq) == pytest.approx(0.75 / (13.9 * 12e-6 / 14e-3), rel=0.03)
    # very close, very large target: finite (the old x^E form overflowed float32 to NaN) and at p_max
    c = cap(TH.BOSON640, 2.0, target(0.5, 1.8))
    assert bool(jnp.isfinite(c.p_det)) and float(c.p_det) == pytest.approx(1.0, abs=1e-5)
    c = cap(TH.boson640(p_max=0.6), 2.0, target(0.5, 1.8))
    assert float(c.p_det) == pytest.approx(0.6, abs=1e-5)


def test_clutter_term_effective_noise():
    """SNR = dT_app / sqrt(NETD^2 + sigma_clutter^2): a 0.5 K target (catalog buoy) is NETD-detectable but lost in
    0.25 K target-scale clutter (Pohang night buoys); a person (8 K) keeps its range."""
    buoy = target(0.45, 0.45, dT=0.5)
    c0 = cap(TH.boson640(sigma_clutter=0.0), 20.0, buoy)
    c1 = cap(TH.BOSON640, 20.0, buoy)
    assert float(c0.snr) == pytest.approx(0.5 / 0.05, rel=1e-4)
    assert float(c1.snr) == pytest.approx(0.5 / math.sqrt(0.05 ** 2 + 0.25 ** 2), rel=1e-4)
    assert float(c0.p_det) > 0.9 and float(c1.p_det) < 0.05
    person = target(0.45, 0.30)
    assert r50(TH.BOSON640, person, zc=0.15) == pytest.approx(r50(TH.boson640(sigma_clutter=0.0), person, zc=0.15),
                                                              rel=0.02)


def test_netd_and_extinction_limit_range():
    # NETD-limited scene (sigma_clutter 0, FLIR observer N50) so NETD is the noise term being tested
    weak = target(0.75, 0.75, dT=0.25)          # 5 x NETD: SNR-limited before pixel-limited
    b = lambda **kw: TH.boson640(**FLIR_OBS, **kw)
    assert r50(b(), weak) < r50(b(), target(0.75, 0.75, 8.0))
    assert r50(b(netd_mk=40.0), weak) > r50(b(netd_mk=60.0), weak)
    fog = [r50(b(), target(0.5, 1.8), medium(c)) for c in (0.0, 0.01, 0.04, 0.16)]
    assert all(a > b for a, b in zip(fog, fog[1:]))


def test_water_cutoffs_and_person_in_water():
    person = target(0.5, 1.8)
    assert float(cap(TH.BOSON640, 50.0, person, medium(water=1.0)).p_det) == 0.0     # sensor underwater
    diver = target(0.5, 1.8)
    assert float(cap(TH.BOSON640, 50.0, diver, zc=-2.0).p_det) == 0.0               # fully submerged
    head = target(0.4, 0.3)                                                          # head and shoulders above water
    r_head = r50(TH.BOSON640, head, zc=0.15)
    r_stand = r50(TH.BOSON640, person, zc=0.9)
    assert r_head < 0.5 * r_stand
    half = cap(TH.BOSON640, 100.0, target(0.4, 0.6), zc=0.0)                         # half submerged: 0.3 m visible
    full = cap(TH.BOSON640, 100.0, target(0.4, 0.3), zc=0.15)
    assert float(half.n_px) == pytest.approx(float(full.n_px), rel=1e-4)


def test_warm_attribute_and_sigmas():
    p = target(0.5, 1.8)
    near, far = cap(TH.BOSON640, 60.0, p), cap(TH.BOSON640, 400.0, p)
    a_near, a_far = np.asarray(near.p_attr), np.asarray(far.p_attr)
    assert a_near[ATTR_WARM] > a_far[ATTR_WARM] >= 0.5 and a_near[0] == 0.0 and a_near[1] == 0.0
    assert float(near.p_det) > float(far.p_det)
    # bearing-only: range sigma from the ground-plane intersection grows ~ r^2 / h
    drone = SensorPose(jnp.array([0.0, 0.0, 40.0], jnp.float32),
                       jnp.asarray([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]], jnp.float32))
    s1 = cap(TH.BOSON640, 40.0, p, zc=0.9, pose=drone)
    s2 = cap(TH.BOSON640, 80.0, p, zc=0.9, pose=drone)
    assert float(s2.sigma_r) > 2.0 * float(s1.sigma_r) and float(s1.sigma_xr) < 1.0
    assert float(cap(TH.BOSON640, 50.0, p, zc=2.0).sigma_r) == 1e3                  # level view: no range


def test_fov_power_clutter():
    hh, hv, _, _ = TH.fov(TH.BOSON640)
    assert 2 * float(hh) * 180 / math.pi == pytest.approx(30.7, abs=0.2)          # 14 mm: 30.7 deg (FLIR lists 32)
    assert float(TH.power_w(TH.LEPTON35)) == pytest.approx(0.15)
    assert float(cap(TH.BOSON640, 50.0, target(0.5, 1.8), zc=40.0).in_fov) == 0.0
    ctx = ClutterCtx(*(jnp.asarray(x, jnp.float32) for x in (2.0, 0.0, jnp.inf, -27.0, 0.01)))
    r = jnp.array([10.0, 50.0, 200.0])
    cd = np.asarray(TH.clutter_density(TH.BOSON640, POSE, medium(), ctx, r))
    assert np.all(cd > 0.0) and cd[0] > cd[-1]
    assert np.all(np.asarray(TH.clutter_density(TH.BOSON640, POSE, medium(water=1.0), ctx, r)) == 0.0)
    assert float(TH.max_map_range(TH.BOSON640, POSE, medium(), SurfacePhys(jnp.asarray(0.2), jnp.asarray(-20.0)))) == 0


def test_throughput_1e5_pairs():
    n = 100_000
    xy = jax.random.uniform(jax.random.PRNGKey(0), (n, 2), minval=0.0, maxval=600.0)
    tp = jnp.concatenate([xy, jnp.full((n, 1), 0.9)], 1)
    T = jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), target(0.5, 1.8))
    med = medium(0.01)
    f = jax.jit(jax.vmap(lambda q, t: TH.capability(TH.BOSON640, POSE, LIGHTS, jnp.zeros(1), q, t, med)))
    f(tp, T).p_det.block_until_ready()
    t0 = time.perf_counter()
    for _ in range(5):
        f(tp, T).p_det.block_until_ready()
    rate = 5 * n / (time.perf_counter() - t0)
    print(f"\nthermal capability evals/s ({jax.devices()[0].platform}): {rate:.3e}")
    assert rate > 1e5
