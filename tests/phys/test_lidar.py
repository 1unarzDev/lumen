"""lumen.phys.lidar: VLP-16 geometry vs manual, oracle parity with photometry/lidar.py (v2 kernel), ring gaps at the
ASV geometry (mount ~1.0 m above water, few-degree roll/pitch), counting, clutter, map range, throughput."""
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

from lumen.core.types import ClutterCtx, Lights, Medium, SensorPose, SurfacePhys, TargetPhys
from lumen.photometry import lidar as L
from lumen.phys import lidar as LJ

D2R = math.pi / 180.0
LIGHTS = Lights(jnp.zeros((1, 3)), jnp.array([[1.0, 0, 0]]), jnp.zeros(1), jnp.zeros(1), jnp.ones(1),
                jnp.zeros(1, jnp.int32), jnp.zeros(1))
KAPPA, BS = L.fog_optics_905()


def medium(V=None, water=0.0):
    a = 0.0 if V is None else KAPPA * 3.912 / V
    f = lambda x: jnp.asarray(x, jnp.float32)
    return Medium(c=jnp.zeros(3), omega=jnp.ones(3), g=f(0.85), back_beta=f(0.0), back_g2=f(0.0), c_nir=f(a),
                  beta_pi_nir=f(a * BS), c_lwir=f(0.0), alpha_ac=f(0.0), ambient_lux=f(0.0), is_water=f(water))


def target(w=0.5, h=0.5, rho=0.3):
    f = lambda x: jnp.asarray(x, jnp.float32)
    i = lambda x: jnp.asarray(x, jnp.int32)
    return TargetPhys(f(w), f(h), jnp.full(3, 0.5), f(rho), f(0.0), f(-15.0), f(0.0), i(0), i(0), i(0))


def rot(roll=0.0, pitch=0.0, yaw=0.0):
    """world-from-sensor, Z-Y-X (yaw, pitch, roll) in degrees; positive pitch tilts the boresight down."""
    cy, sy = math.cos(yaw * D2R), math.sin(yaw * D2R)
    cp, sp = math.cos(pitch * D2R), math.sin(pitch * D2R)
    cr, sr = math.cos(roll * D2R), math.sin(roll * D2R)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return jnp.asarray(Rz @ Ry @ Rx, jnp.float32)


def pose(h=1.0, roll=0.0, pitch=0.0):
    return SensorPose(jnp.array([0.0, 0.0, h], jnp.float32), rot(roll, pitch))


CAP = jax.jit(LJ.capability)


def cap(spec, p, r, tgt, med, y=0.0):
    zc = 0.5 * float(tgt.height)                       # floating target: extent [0, h], centre at h/2
    return CAP(spec, p, LIGHTS, jnp.zeros(1), jnp.array([r, y, zc], jnp.float32), tgt, med)


# ------------------------------------------------------------------------------------------------ geometry
def test_vlp16_ring_angles_match_manual():
    el, mask = LJ.ring_elevations(LJ.VLP16)
    got = np.sort(np.asarray(el)[np.asarray(mask) > 0]) / D2R
    np.testing.assert_allclose(got, np.arange(-15, 16, 2), atol=1e-4)      # manual Rev F Table 9-1
    assert sorted(LJ.VLP16_ELEV_DEG) == list(range(-15, 16, 2))
    assert float(LJ.azimuth_step(LJ.VLP16)) / D2R == pytest.approx(0.199, abs=1e-3)   # Table 8-1: 0.2 deg @ 600 rpm
    assert float(LJ.azimuth_step(LJ.vlp16(rpm=1200))) / D2R == pytest.approx(0.398, abs=2e-3)
    s = LJ.VLP16                                     # Table F-2: spot 15.4 x 11.0 mm @ 1 m, 159.6 mm vertical @ 100 m
    assert float(s.d0_h + s.div_h) == pytest.approx(15.4e-3, rel=1e-5)
    assert float(s.d0_v + s.div_v * 100.0) == pytest.approx(159.6e-3, rel=0.01)
    hh, hv, rmin, rmax = LJ.fov(s)
    assert float(hh) == pytest.approx(math.pi) and float(hv) == pytest.approx(15 * D2R, rel=1e-5)
    assert float(LJ.power_w(s)) == 8.0 and float(LJ.revisit_s(s)) == pytest.approx(0.1)


def test_os1_and_mid360_specs():
    el, mask = LJ.ring_elevations(LJ.OS1_64)
    e = np.asarray(el)[np.asarray(mask) > 0] / D2R
    assert e.size == 64 and e.min() == pytest.approx(-21.2, abs=1e-4) and e.max() == pytest.approx(21.2, abs=1e-4)
    assert float(LJ.azimuth_step(LJ.OS1_64)) == pytest.approx(2 * math.pi / 1024)
    lo, hi = LJ.fov_v_bounds(LJ.MID360)
    assert float(lo) / D2R == pytest.approx(-7.0, abs=1e-4) and float(hi) / D2R == pytest.approx(52.0, abs=1e-4)
    assert float(LJ.MID360.pts_per_frame) == pytest.approx(20000.0)


# ------------------------------------------------------------------------------------------------ oracle parity
CASES = [(V, a, rc) for V in (None, 1000, 200, 50, 20, 10) for a in (None, 0.5, 0.1) for rc in (0.1, 0.8)]


@pytest.mark.parametrize("mode,rm", [("last", 1), ("strongest", 0)])
def test_r50_parity_with_numba_oracle(mode, rm):
    """Parity with the oracle (full overlap: r_full_ovl = 0; r50 takes the effective extinction directly). The oracle
    blanks AFTER return selection ("post"), so a Strongest fog peak inside the 1 m blanking window still wins the shot
    there; lumen (W7 P1) does not let an unreported peak win. Strongest parity is therefore checked with the blanking
    range moved inside the peak (0.5 m < r_pk 0.92 m), where both rules agree. Parity covers the margin (r50) only:
    the biaxial overlap (set to 0 here), eta_ext (r50 takes the effective extinction), the range-independent fog
    survival, the silhouette fill and the percolation false-cluster rule are lumen-only additions from the real-data
    checks (intended divergence; the oracle is left as it was)."""
    import dataclasses
    worst = 0.0
    for V, a_m, rc in CASES:
        spec = LJ.vlp16(rho_cal=rc, return_mode=rm, r_full_ovl=0.0)
        osp = L.VLP16
        if rm == 0:
            spec = spec._replace(r_blank=jnp.asarray(0.5, jnp.float32))
            osp = dataclasses.replace(L.VLP16, r_blank_m=0.5)
        nth = L.calibrate_threshold(rc, spec=osp, kernel_version="v2")
        alpha = 0.0 if V is None else KAPPA * 3.912 / V
        beta = alpha * BS
        ro = L.r50(0.3, alpha, nth, beta, a_m, spec=osp, kernel_version="v2", return_mode=mode, r_max=131.0)
        rj = float(LJ.r50(spec, 0.3, alpha, beta, a_m))
        if ro == 0.0:
            assert rj == 0.0
        else:
            worst = max(worst, abs(rj - ro) / ro)
    assert worst < 0.02, worst


def test_strongest_peak_inside_blanking_does_not_win():
    """W7 P1: the VLP-16 fog peak (r_pk ~ 0.92-0.95 m) lies inside the 1 m blanking range, so it never competes with
    the target: Strongest = Last for the VLP-16 at every visibility (Jokela 2019: the factory-Strongest VLP-16 saw the
    90 % plate at 10.5 m in V = 15 m fog)."""
    for V in (None, 200, 50, 15):
        alpha = 0.0 if V is None else KAPPA * 3.912 / V
        beta = alpha * BS
        _, _, r_pk = LJ.medium_ctx(LJ.VLP16, alpha, beta)
        if V is not None:
            assert float(r_pk) < float(LJ.VLP16.r_blank)
        for rfo in (0.0, 3.0):
            rs = float(LJ.r50(LJ.vlp16(return_mode=0, r_full_ovl=rfo), 0.9, alpha, beta, 0.5))
            rl = float(LJ.r50(LJ.vlp16(return_mode=1, r_full_ovl=rfo), 0.9, alpha, beta, 0.5))
            assert rs == pytest.approx(rl, rel=1e-4) and rs > 5.0
    # a peak beyond the blanking range still wins the shot (peak rule kept)
    a = KAPPA * 3.912 / 15.0
    s0 = LJ.vlp16(return_mode=0, r_full_ovl=0.0)._replace(r_blank=jnp.asarray(0.5, jnp.float32))
    assert float(LJ.r50(s0, 0.9, a, a * BS, 0.5)) < 2.0


def test_threshold_calibration_reproduces_datasheet_ranges():
    clear = medium()
    # VLP-16: r50 = 100 m at rho_cal in clear air (A-S0-1 convention of the oracle)
    assert float(LJ.r50(LJ.vlp16(rho_cal=0.1), 0.1, 0.0, 0.0)) == pytest.approx(100.0, rel=1e-3)
    # OS1: P_point = 0.9 at 90 m on 10 % -> margin = sigma Phi^-1(0.9) there
    p = LJ.p_point(LJ.OS1_64, jnp.asarray(90.0), jnp.log(0.1), 0.0, 0.0, 1.0)
    assert float(p) == pytest.approx(0.9, abs=1e-3)
    # sigma_ln from Ouster rev6 (45 m @ 90 %, 55 m @ 50 % on 10 %): ratio of r50 to r90 = exp(1.2816 sigma / 2)
    assert math.exp(1.2816 * 0.30 / 2) == pytest.approx(55 / 45, rel=0.03)
    del clear


# ------------------------------------------------------------------------------------------------ ring gaps
def test_ring_gap_small_buoy_asv_geometry():
    """0.5 m tall floating buoy at 20 m, VLP-16 ~1.0 m above the water: rings at -1 and -3 deg straddle the buoy
    (it spans -2.9..-1.4 deg) so it gets no ring at level trim; a degree of pitch or a different mast height
    puts a ring on it."""
    spec = LJ.vlp16(k_min=1)
    buoy = target(0.5, 0.5)
    clear = medium()
    hits, misses = [], []
    for h in (0.8, 1.0, 1.2):
        for pitch in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
            for roll in (-3.0, 0.0, 3.0):
                c = cap(spec, pose(h, roll, pitch), 20.0, buoy, clear)
                (hits if float(c.n_px) >= 1.0 else misses).append((h, pitch, roll, float(c.n_px), float(c.p_det)))
    c0 = cap(spec, pose(1.0), 20.0, buoy, clear)
    assert float(c0.n_px) == 0.0 and float(c0.p_det) == 0.0
    assert len(hits) > 0 and len(misses) > 0
    assert all(p_det > 0.5 for *_, p_det in hits)
    assert all(p_det == 0.0 for *_, p_det in misses)
    c1 = cap(spec, pose(1.0, 0.0, 1.0), 20.0, buoy, clear)        # 1 deg nose-down puts the -1 deg ring at -2 deg
    assert float(c1.n_px) >= 1.0


def test_small_target_falls_between_rings_at_range():
    """Expected point count vs range matches the analytic ring crossings of a 0.3 m float from 1.0 m height."""
    spec = LJ.vlp16(k_min=1)
    tgt = target(0.3, 0.3)
    for r in np.linspace(5.0, 60.0, 23):
        c = cap(spec, pose(1.0), float(r), tgt, medium())
        rf = r - 0.15                                                       # front face
        z = 1.0 + rf * np.tan(np.array(LJ.VLP16_ELEV_DEG) * D2R)           # ring heights at the face
        hv = 0.5 * float(spec.d0_v + spec.div_v * rf)                        # half vertical footprint
        if not np.any((z > -hv) & (z < 0.3 + hv)):
            assert float(c.n_px) == 0.0, r
        elif np.any((z > hv) & (z < 0.3 - hv)):
            assert float(c.n_px) > 0.5, r


def test_point_count_and_k_min():
    """Close target fully covered by rings: points = (rings in extent) x (azimuth samples across the width)."""
    tgt = target(1.0, 2.0)
    r = 8.0
    c = cap(LJ.vlp16(k_min=1), pose(1.0), r, tgt, medium())
    z = 1.0 + (r - 0.5) * np.tan(np.array(LJ.VLP16_ELEV_DEG) * D2R)
    n_rings = np.sum((z > 0.0) & (z < 2.0))
    n_az = 2 * math.atan(0.5 / r) / float(LJ.VLP16.az_step)
    assert float(c.n_px) == pytest.approx(n_rings * n_az, rel=0.02)
    p = [float(cap(LJ.vlp16(k_min=k), pose(1.0), 30.0, target(0.6, 1.0), medium()).p_det) for k in (1, 3, 10, 30)]
    assert all(a >= b - 1e-6 for a, b in zip(p, p[1:])) and p[0] > 0.9 and p[-1] < 0.1


def test_fog_reduces_detection_and_water_or_submerged_gives_zero():
    tgt = target(1.0, 1.5, 0.3)
    p = [float(cap(LJ.vlp16(k_min=3), pose(1.0), 25.0, tgt, medium(V)).p_det) for V in (None, 200, 50, 20)]
    assert p[0] > 0.99 and p[-1] < 0.01 and all(a >= b - 1e-6 for a, b in zip(p, p[1:]))
    assert float(cap(LJ.VLP16, pose(1.0), 10.0, tgt, medium(water=1.0)).p_det) == 0.0
    sub = CAP(LJ.VLP16, pose(1.0), LIGHTS, jnp.zeros(1), jnp.array([10.0, 0, -1.0]), tgt, medium())
    assert float(sub.p_det) == 0.0
    c = cap(LJ.VLP16, pose(1.0), 10.0, tgt, medium())
    assert np.all(np.asarray(c.p_attr) == 0.0)
    assert 0.0 < float(c.sigma_r) < 0.05 and float(c.sigma_xr) < 0.2


def test_mid360_poisson_and_fov():
    tgt = target(0.5, 0.5)
    p = [float(cap(LJ.mid360(k_min=3), pose(1.0), r, tgt, medium()).p_det) for r in (8.0, 12.0, 20.0, 40.0)]
    assert p[0] > 0.9 and all(a >= b - 1e-6 for a, b in zip(p, p[1:])) and p[-1] < 0.05
    # at 5 m the buoy (depression 5.7..11.3 deg) is partly below the -7 deg lower FOV edge: fewer points than at 8 m
    near = cap(LJ.mid360(k_min=3), pose(1.0), 5.0, tgt, medium())
    assert float(near.n_px) < float(cap(LJ.mid360(k_min=3), pose(1.0), 8.0, tgt, medium()).n_px)
    # target straight above the 52 deg upper edge is out of FOV
    c = CAP(LJ.MID360, pose(1.0), LIGHTS, jnp.zeros(1), jnp.array([1.0, 0.0, 5.0]), tgt, medium())
    assert float(c.in_fov) == 0.0


# ------------------------------------------------------------------------------------------------ clutter / map
def ctx(ss=0.0, rain=0.0):
    f = lambda x: jnp.asarray(x, jnp.float32)
    return ClutterCtx(f(ss), f(rain), f(jnp.inf), f(-27.0), f(0.0))


def test_sea_surface_returns_vs_sea_state():
    r = jnp.array([5.0, 8.0, 12.0, 20.0])
    sea = lambda ss: np.asarray(LJ.point_clutter(LJ.VLP16, pose(1.0), medium(), ctx(ss), r)[1])
    s0, s2, s5 = sea(0.0), sea(2.0), sea(5.0)
    assert np.all(s0 == 0.0)                           # calm water: no returns at grazing (Halterman & Bruch 2010)
    assert np.all(s5 >= s2) and s5[1] > s2[1] > 0.0    # whitecaps grow with wind
    assert float(sea(5.0)[-1]) < float(sea(5.0)[0])
    g, W = LJ.sea_surface_backscatter(jnp.asarray(0.0), jnp.asarray(7.0))
    assert float(g) == pytest.approx(LJ.RHO_FRESNEL / (4 * math.pi * (0.003 + 5.12e-3 * 7.0)), rel=1e-4)
    assert float(W) == pytest.approx(2.95e-6 * 7.0 ** 3.52, rel=1e-4)


def test_fog_halo_and_cluster_density():
    r = jnp.array([1.5, 3.0, 8.0, 30.0])
    last = LJ.vlp16(return_mode=1)
    v_clear = np.asarray(LJ.point_clutter(last, pose(1.0), medium(), ctx(), r)[0])
    v_fog = np.asarray(LJ.point_clutter(last, pose(1.0), medium(50), ctx(), r)[0])
    assert np.all(v_clear == 0.0) and v_fog[0] > 0.0 and v_fog[-1] == 0.0
    cd = np.asarray(LJ.clutter_density(last, pose(1.0), medium(50), ctx(), r))
    assert cd[0] > 0.0 and cd[-1] < 1e-12
    rain = np.asarray(LJ.point_clutter(last, pose(1.0), medium(), ctx(rain=50.0), r)[0])
    assert rain[0] >= 0.0
    assert np.all(np.asarray(LJ.clutter_density(last, pose(1.0), medium(water=1.0), ctx(5.0), r)) == 0.0)


def test_max_map_range():
    p = pose(1.0)
    wall = SurfacePhys(jnp.asarray(0.2), jnp.asarray(-20.0))
    clear = float(LJ.max_map_range(LJ.vlp16(rho_cal=0.8), p, medium(), wall))
    assert clear == pytest.approx(100.0 * math.sqrt(0.2 / 0.8), rel=1e-3)
    fog = [float(LJ.max_map_range(LJ.vlp16(), p, medium(V), wall)) for V in (200, 50, 20)]
    assert clear > fog[0] > fog[1] > fog[2] > 0.0


@pytest.mark.skipif(not os.environ.get("LUMEN_PERF_TESTS"), reason="timing test; set LUMEN_PERF_TESTS=1 on an idle machine")
def test_throughput_1e5_pairs():
    n = 100_000
    xy = jax.random.uniform(jax.random.PRNGKey(0), (n, 2), minval=-60.0, maxval=60.0)
    tp = jnp.concatenate([xy, jnp.full((n, 1), 0.25)], 1)
    T = jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), target(0.5, 0.5))
    med, p = medium(200), pose(1.0, 2.0, 1.0)
    f = jax.jit(jax.vmap(lambda q, t: LJ.capability(LJ.VLP16, p, LIGHTS, jnp.zeros(1), q, t, med)))
    f(tp, T).p_det.block_until_ready()
    t0 = time.perf_counter()
    for _ in range(5):
        f(tp, T).p_det.block_until_ready()
    rate = 5 * n / (time.perf_counter() - t0)
    print(f"\nlidar capability evals/s ({jax.devices()[0].platform}): {rate:.3e}")
    assert rate > 1e5


# ------------------------------------------------------------------------------------------------ W9: real-data fixes
def air_med(V):
    """the simulator's air medium (lumen/sense/medium_jax.py), as in lumen/checks/lidar_maritime.py"""
    from lumen.sense.medium_jax import air
    return air(jnp.asarray(1.0 / V, jnp.float32), 0, jnp.asarray(0.0, jnp.float32))


def test_defaults_from_real_data():
    """k_min 3 (W7 P5), height filter off. r_full_ovl 10 m and eta_ext 1.0 replace W7/W9's 3 m / 0.75
    (CHECK_lidar_fog_stf.md §1, §6): the 3 m overlap put the HDL64-S3D chamber fog halo too close and fired on every
    shot to V_K 1 km; 0.75 was the MOR/Koschmieder factor 3.0/3.912, not multiple scattering."""
    for s in (LJ.VLP16, LJ.OS1_64, LJ.vlp16(), LJ.os1(32)):
        assert float(s.k_min) == 3.0 and float(s.r_full_ovl) == 10.0
        assert float(s.eta_ext) == 1.0 and float(s.z_filt) == 0.0
    assert float(LJ.vlp16().rho_cal) == pytest.approx(0.8)


def test_eta_ext_jokela_vlp16_fog_plates():
    """With rho_cal 0.8, eta_ext 1.0 and the chamber's MOR visibility converted to lumen's Koschmieder convention the
    VLP-16 first sees a 0.5 m 90 % plate at 10.5 / 15.5 / 20.5 m at V_MOR = 15 / 25 / 40 m, as measured in the
    CEREMA chamber (Jokela et al. 2019 Figs 4-9). Reading V_MOR as Koschmieder needs eta 0.75 for the same answer
    (W7's fit): the identity 0.75 ~ 3.0 / 3.912. Unconverted V with eta 1 sees the plates too late."""
    from lumen.phys.medium import vis_koschmieder_from_mor
    vs_all = (10, 15, 20, 25, 30, 40, 50)

    def first_v(spec, rng, conv=True):
        for V in vs_all:
            if rng > 20 and V < 20:
                continue
            m = air_med(vis_koschmieder_from_mor(V) if conv else V)
            if float(LJ.r50(spec, 0.9, LJ.eff_ext(spec, m.c_nir), m.beta_pi_nir, 0.5)) >= rng:
                return V
        return None

    assert [first_v(LJ.vlp16(), r) for r in (10.5, 15.5, 20.5)] == [15, 25, 40]
    assert [first_v(LJ.vlp16(eta_ext=0.75), r, conv=False) for r in (10.5, 15.5, 20.5)] == [15, 25, 40]
    assert [first_v(LJ.vlp16(), r, conv=False) for r in (10.5, 15.5, 20.5)] != [15, 25, 40]
    wall = SurfacePhys(jnp.asarray(0.2), jnp.asarray(-20.0))
    m = air_med(50)
    assert float(LJ.max_map_range(LJ.vlp16(eta_ext=0.75), pose(1.0), m, wall)) > \
        float(LJ.max_map_range(LJ.vlp16(), pose(1.0), m, wall))


def _vol_points(spec, V, rg):
    lam = np.asarray(LJ.point_clutter(spec, pose(1.0), air_med(V), ctx(), rg)[0])
    return lam * 2 * math.pi * np.asarray(rg) * float(rg[1] - rg[0])


def test_fog_halo_location_and_clear_air():
    """W7 P2/P3: no medium points in clear air (real frames: Pohang ~89 %, SeePerSea 97.5 % of shots return nothing);
    in fog the halo sits within ~1.5-3 m (Bijelic 2018 Fig 8, last echo, V ~ 15 m) and one medium return per shot."""
    rg = jnp.linspace(0.3, 40.0, 3971, dtype=jnp.float32)
    nsh = float(LJ._shots_per_frame(LJ.VLP16))
    assert _vol_points(LJ.VLP16, 20000.0, rg).sum() < 1.0
    assert _vol_points(LJ.vlp16(r_full_ovl=0.0), 20000.0, rg).sum() > 0.5 * nsh     # the old clear-air halo
    for spec in (LJ.vlp16(), LJ.vlp16(return_mode=0)):                          # one fog-only pulse, both modes
        n = _vol_points(spec, 15.0, rg)
        cum = np.cumsum(n) / n.sum()
        r50, r90 = float(rg[np.searchsorted(cum, 0.5)]), float(rg[np.searchsorted(cum, 0.9)])
        assert n.sum() == pytest.approx(nsh, rel=0.02)
        assert 1.0 <= r50 <= 2.5 and r90 <= 3.0, (r50, r90)
        assert n[np.asarray(rg) < float(spec.r_blank)].sum() == 0.0
    # the halo extent follows the overlap distance
    r90 = []
    for rfo in (2.0, 5.0):
        n = _vol_points(LJ.vlp16(r_full_ovl=rfo), 100.0, rg)
        r90.append(float(rg[np.searchsorted(np.cumsum(n) / n.sum(), 0.9)]))
    assert r90[0] < r90[1]


def test_hull_wash_and_water_plane_filter():
    """W7 P6: boat wash near the hull scales with own speed (Pohang side lidars: 0.02-0.085 of beams reaching the
    water return within 2-14 m at 10 kn); a +-0.35 m water-plane height filter removes it (and calm-sea returns) but
    also the bottom 0.35 m of floating targets."""
    rg = jnp.linspace(0.5, 30.0, 296, dtype=jnp.float32)
    f = lambda x: jnp.asarray(x, jnp.float32)
    c5 = ClutterCtx(f(2.0), f(0.0), f(jnp.inf), f(-27.0), f(0.0))                     # 5 positional fields still work
    assert float(c5.speed_mps) == 0.0
    sea = lambda spec, v, ss=2.0: np.asarray(LJ.point_clutter(spec, pose(1.0), medium(), c5._replace(
        sea_state=f(ss), speed_mps=f(v)), rg)[1])
    s0, s1, s5 = sea(LJ.VLP16, 0.0), sea(LJ.VLP16, 1.0), sea(LJ.VLP16, LJ.WASH_V0)
    win = (np.asarray(rg) >= LJ.WASH_R[0]) & (np.asarray(rg) <= LJ.WASH_R[1])
    assert np.all(s5[~win] == s0[~win]) and np.all(s5[win] >= s1[win]) and np.all(s1[win] >= s0[win])
    ratio = (s5[win] - s0[win]).sum() / (s1[win] - s0[win]).sum()
    assert ratio == pytest.approx(LJ.WASH_V0 ** 1.5, rel=1e-3)                        # (v / v0)^wash_k
    # per beam reaching the water inside the wash sector ~ wash_p0 * P_foam (P_foam ~ 1 at these slants)
    h = 1.0
    sl = np.sqrt(np.asarray(rg) ** 2 + h * h)
    om = 2 * math.pi * 2 * math.sin(15 * D2R)
    dens = float(LJ._shots_per_frame(LJ.VLP16)) / om * h / sl ** 3
    covered = win & (np.arctan2(h, np.asarray(rg)) <= 15 * D2R)
    p_beam = (s5 - s0)[covered] / dens[covered] / LJ.WASH_AZ_FRAC
    assert 0.02 <= p_beam.mean() <= 0.085
    filt = LJ.vlp16(z_filt=0.35)
    assert sea(filt, LJ.WASH_V0).max() < 1e-4 * s5.max()                              # SS2: P(crest > 0.35 m) ~ 3e-6
    assert sea(filt, 0.0, ss=5.0).sum() > 0.1 * sea(LJ.VLP16, 0.0, ss=5.0).sum()        # crests above 0.35 m survive
    # targets: a 0.3 m float vanishes behind the filter, a 1 m marker keeps its upper part
    assert float(cap(filt, pose(1.0), 8.0, target(0.3, 0.3), medium()).p_det) == 0.0
    big = target(0.5, 1.0)
    n_f, n_0 = float(cap(filt, pose(1.0), 8.0, big, medium()).n_px), float(cap(LJ.VLP16, pose(1.0), 8.0, big, medium()).n_px)
    assert 0.0 < n_f < n_0


# ------------------------------------------------------------------------------------------------ STF / PAB fog fixes
# CHECK_lidar_fog_stf.md §0-§2, §5, §10: CEREMA chamber (DENSE Pixel-Accurate Benchmark, HDL64-S3D) and SeeingThroughFog
PAB_SURVIVAL = {20: 0.024, 30: 0.156, 40: 0.330, 50: 0.466, 60: 0.552, 80: 0.708, 100: 0.761}   # V_MOR: scene survival


def test_visibility_convention_mor_to_koschmieder():
    """Chamber papers quote MOR (c = -ln 0.05 / V = 3.0 / V); lumen's V is Koschmieder (3.912 / V)."""
    from lumen.phys import medium as M
    from lumen.sense.medium_jax import air
    assert M.MOR_TO_KOSCHMIEDER == pytest.approx(3.912 / -math.log(0.05), rel=1e-9)
    assert M.vis_koschmieder_from_mor(100.0) == pytest.approx(130.6, abs=0.05)
    for v_mor in (20.0, 50.0, 100.0):
        vk = M.vis_koschmieder_from_mor(v_mor)
        assert float(M.air(vk, "fog").c[1]) == pytest.approx(-math.log(0.05) / v_mor, rel=1e-5)   # fog: flat Angstrom
        assert float(air(jnp.asarray(1.0 / vk), 0, 0.0).c_nir) == pytest.approx(float(M.air(vk, "fog").c_nir), rel=1e-5)


def test_fog_survival_fits_pab_chamber():
    """Range-independent target-point survival s(c_nir) reproduces the PAB scene survival vs clear within 0.03 at
    V_MOR 20-100 m and is ~1 in clear air; capability thins near target points by exactly s (margin unchanged)."""
    from lumen.phys.medium import vis_koschmieder_from_mor
    for v_mor, s_meas in PAB_SURVIVAL.items():
        s = float(LJ.fog_survival(air_med(vis_koschmieder_from_mor(v_mor)).c_nir))
        assert s == pytest.approx(s_meas, abs=0.03), (v_mor, s, s_meas)
    assert float(LJ.fog_survival(air_med(20000.0).c_nir)) > 0.9999
    assert float(LJ.fog_survival(0.0)) == 1.0
    tgt = target(1.0, 1.5, 0.5)
    m50 = air_med(vis_koschmieder_from_mor(50.0))
    c_fog, c_clr = cap(LJ.vlp16(), pose(1.0), 8.0, tgt, m50), cap(LJ.vlp16(), pose(1.0), 8.0, tgt, medium())
    assert float(c_fog.n_px) / float(c_clr.n_px) == pytest.approx(float(LJ.fog_survival(m50.c_nir)), rel=0.02)
    assert float(c_fog.snr) < float(c_clr.snr)                   # Beer-Lambert margin still applies on top


def test_silhouette_fill_per_shape():
    """People thin to 0.35 of a solid cylinder's points (STF pedestrians); compact floats / boards keep 1 (SeePerSea,
    LIBRE). The table follows the catalog's shape order."""
    from lumen.world.catalog import PERSON, SHAPES
    assert len(LJ.SILHOUETTE_FILL) == len(SHAPES)
    assert LJ.SILHOUETTE_FILL[PERSON] == pytest.approx(0.35)
    assert all(f == 1.0 for i, f in enumerate(LJ.SILHOUETTE_FILL) if i != PERSON)
    f = lambda x: jnp.asarray(x, jnp.float32)
    i = lambda x: jnp.asarray(x, jnp.int32)
    mk = lambda shape: TargetPhys(f(0.6), f(1.7), jnp.full(3, 0.5), f(0.3), f(0.0), f(-15.0), f(0.0), i(shape), i(0),
                                  i(0))
    p = SensorPose(jnp.array([0.0, 0.0, 1.0], jnp.float32), rot())
    x = jnp.array([10.0, 0.0, 0.85], jnp.float32)
    n_ball = float(CAP(LJ.VLP16, p, LIGHTS, jnp.zeros(1), x, mk(0), medium()).n_px)
    n_person = float(CAP(LJ.VLP16, p, LIGHTS, jnp.zeros(1), x, mk(PERSON), medium()).n_px)
    assert n_person / n_ball == pytest.approx(0.35, rel=1e-3)
    n_over = float(LJ.capability(LJ.VLP16, p, LIGHTS, jnp.zeros(1), x, mk(PERSON), medium(), f_sil=1.0).n_px)
    assert n_over == pytest.approx(n_ball, rel=1e-4)


def test_percolation_cluster_table():
    """Finite 2-D Euclidean clusters per pi tol^2: g_1 -> x at low density (every point its own cluster), the
    >= 3-point count peaks below the percolation threshold and vanishes deep in the supercritical regime; a direct
    Monte Carlo of a Poisson field agrees with the table."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    g = lambda x, k: float(10.0 ** LJ.log10_finite_clusters(jnp.asarray(x, jnp.float32), k))
    assert g(0.01, 1) == pytest.approx(0.01, rel=0.05)
    xs = np.exp(np.linspace(np.log(0.1), np.log(30.0), 60))
    g3 = np.array([g(x, 3) for x in xs])
    assert 1.5 < xs[np.argmax(g3)] < 4.0 and g3.max() < 0.3
    assert g(10.0, 3) < 1e-3 and g(30.0, 3) < 1e-9
    rng = np.random.default_rng(0)
    L, x = 120.0, 2.0
    cnt3 = 0
    for _ in range(3):
        pts = rng.uniform(0, L, (rng.poisson(x / math.pi * L * L), 2))
        pr = cKDTree(pts, boxsize=L).query_pairs(1.0, output_type="ndarray")
        _, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])),
                                                 shape=(len(pts), len(pts))), directed=False)
        cnt3 += (np.bincount(lab) >= 3).sum()
    assert cnt3 / (3 * L * L / math.pi) == pytest.approx(g(x, 3), rel=0.1)


def test_dense_fog_halo_is_one_cluster_not_dozens():
    """A dense fog halo is one connected blob (CEREMA PAB scans: k >= 3 clusters in 3-6 m = 1.0-1.3 at every
    V_MOR 30-100 m, the largest cluster holds all fog points). The former disc rule P(>= k in pi tol^2) / pi tol^2
    counted 65-96 clusters per look beyond the 3 m crop on the ASV VLP-16 at V_K 30-44 m."""
    from jax.scipy.special import gammainc
    rg = jnp.linspace(0.3, 131.0, 13071, dtype=jnp.float32)
    ring = 2 * math.pi * np.asarray(rg) * float(rg[1] - rg[0])
    beyond = np.asarray(rg) >= 3.0
    spec = LJ.vlp16()
    for V in (30.0, 44.0):
        m = air_med(V)
        new = float((np.asarray(LJ.clutter_density(spec, pose(1.0), m, ctx(), rg)) * ring)[beyond].sum())
        lam = sum(LJ.point_clutter(spec, pose(1.0), m, ctx(), rg))
        a_c = math.pi * float(spec.clus_tol) ** 2
        old = float((np.asarray(gammainc(3.0, jnp.maximum(lam * a_c, 1e-30)) / a_c) * ring)[beyond].sum())
        assert old > 50.0 and 0.5 < new < 0.3 * old, (V, old, new)
    clear = (np.asarray(LJ.clutter_density(spec, pose(1.0), air_med(20000.0), ctx(), rg)) * ring)[beyond].sum()
    assert clear < 1e-3                                           # intrinsic false points only (Ouster/Livox 1e-4)


def test_pab_halo_moves_out_as_fog_thins():
    """r_full_ovl 10 m: the fog halo sits at r90 ~2.3 m in V_MOR 20 m fog and moves out to r90 ~9 m at V_MOR 100 m
    (PAB HDL64-S3D, lidar range >= 1.6 m); the former 3 m overlap kept r90 ~3.5 m at every visibility."""
    from lumen.phys.medium import vis_koschmieder_from_mor
    rg = jnp.linspace(0.3, 40.0, 3971, dtype=jnp.float32)
    vis = np.asarray(rg) >= 1.6

    def r90(spec, v_mor):
        n = _vol_points(spec, vis_koschmieder_from_mor(v_mor), rg)[vis]
        return float(np.asarray(rg)[vis][np.searchsorted(np.cumsum(n) / n.sum(), 0.9)])
    assert r90(LJ.vlp16(), 20.0) < 3.6 and r90(LJ.vlp16(), 100.0) > 7.0
    assert r90(LJ.vlp16(r_full_ovl=3.0), 100.0) < 4.0
