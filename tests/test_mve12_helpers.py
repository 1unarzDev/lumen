"""Helper logic of lumen.mve12 (MVE-1/MVE-2): geometry, feasibility rules, arm nesting, r50 search, T5 model,
greedy search bookkeeping."""
import math

import numpy as np
import pytest

from lumen.mve12 import common as C
from lumen.mve12 import mve1, mve2, t5
from lumen.photometry.calib import headlamp_range


def test_lambert_sphere_phase_endpoints():
    assert C.lambert_sphere_phase(0.0) == pytest.approx(1.0)
    assert C.lambert_sphere_phase(math.pi / 2) == pytest.approx(1 / math.pi)
    assert C.lambert_sphere_phase(math.pi) == pytest.approx(0.0, abs=1e-12)
    a = np.linspace(0, math.pi, 50)
    assert np.all(np.diff(C.lambert_sphere_phase(a)) <= 1e-12)


def test_light_camera_angle():
    assert C.light_camera_angle(5.0, 0.0, 0.0)[()] == pytest.approx(0.0, abs=1e-9)
    assert C.light_camera_angle(5.0, 5.0, 3.0)[()] == pytest.approx(math.pi / 2)
    assert C.light_camera_angle(5.0, 10.0, 0.0)[()] == pytest.approx(math.pi)


def test_feasibility_rules():
    ctx = C.make_ctx("water", "turbid", "dark")
    R = 4.0
    # patch: 10 deg beam from 1 m cannot cover a 0.5 m radius patch, 40 deg can (60 deg would glare)
    x, y = R - 1.0 * math.cos(1.0), 1.0 * math.sin(1.0)
    assert not C.feasible(ctx, "free", R, [x], [y], math.radians(10))[0]
    assert C.feasible(ctx, "free", R, [x], [y], math.radians(40))[0]
    # body on the line of sight
    assert not C.feasible(ctx, "free", R, [2.0], [0.1], math.radians(40))[0]
    # glare: light beyond the target shining back at the camera, inside its FOV
    assert not C.feasible(ctx, "free", R, [8.0], [0.5], math.radians(40))[0]
    # boom radius
    assert not C.feasible(ctx, "boom", R, [0.0], [ctx.s_max + 0.1], math.radians(10))[0]
    assert C.feasible(ctx, "boom", R, [0.0], [ctx.s_max], math.radians(10))[0]
    # free_far: no closer to the target than the camera (s0 point exempt)
    assert not C.feasible(ctx, "free_far", R, [R - 1.0], [1.0], math.radians(40))[0]
    assert C.feasible(ctx, "free_far", R, [0.0], [ctx.s0], math.radians(10))[0]


def test_arm_nesting_and_s0_matches_calib():
    """free >= free_far >= s0 and boom >= s0 (supersets); s0 with no patch rule and c_inc = 1 reproduces calib.headlamp_range (parallel aim allowed)."""
    ctx = C.make_ctx("water", "turbid", "dark")
    r = {a: C.r50(ctx, a)[0] for a in C.ARMS}
    assert r["boom"] >= r["s0"] - 1e-6
    assert r["free_far"] >= r["s0"] - 1e-6
    assert r["free"] >= max(r["boom"], r["free_far"]) - 1e-3
    c0 = C.make_ctx("water", "turbid", "dark", w=0.0)
    c0.cinc_one = True
    href = headlamp_range(C.get_domain("water"), "turbid", "dark")
    assert C.r50(c0, "s0")[0] == pytest.approx(href, rel=0.03)


def test_dark_band_pixel_limited():
    ctx = C.make_ctx("water", "dark", "dark")
    r0 = C.r50(ctx, "s0")[0]
    assert r0 == pytest.approx(ctx.r_pix, rel=0.02)
    assert C.r50(ctx, "free")[0] == pytest.approx(r0, rel=1e-3)


def test_t5_overlap_constant_and_lateral_J():
    assert t5.C_OVERLAP == pytest.approx(1.0645, rel=1e-3)
    # J ~ 1.064 theta / s for sigma -> 0, R -> inf
    J = t5._J(0.25, 0.2, 1e-9, 1e6)
    assert J == pytest.approx(1.0645 * 0.2 / 0.25, rel=0.02)
    # J halves when s doubles (contrast-limited range grows with s)
    assert t5._J(0.5, 0.2, 1e-9, 1e6) == pytest.approx(J / 2, rel=0.02)


def test_t5_power_invariance_of_contrast_limit():
    """In the contrast-limited regime the predicted lateral range does not depend on power (K11 in the model)."""
    a = t5.range_lateral(C.make_ctx("water", "murky", "dark", power_frac=1.0), 0.25)
    b = t5.range_lateral(C.make_ctx("water", "murky", "dark", power_frac=10.0), 0.25)
    assert a == pytest.approx(b, rel=0.02)


def test_crossings():
    s = np.array([0.01, 0.1, 1.0, 10.0])
    on, off = mve1._crossings(s, np.array([1.0, 1.4, 1.4, 1.0]), 1.2)
    assert 0.01 < on < 0.1 and 1.0 < off < 10.0
    on, off = mve1._crossings(s, np.array([1.0, 1.1, 1.1, 1.0]), 1.2)
    assert math.isnan(on) and math.isnan(off)


def test_place_kernel_and_prior():
    K = np.zeros((5, 5))
    K[2, 2] = 1.0
    K[0, 0] = 0.5
    g = mve2._place(K, (0, 0))
    assert g[0, 0] == 1.0 and g.sum() == pytest.approx(1.0)   # the off-grid corner is clipped
    g = mve2._place(K, (10, 10))
    assert g[10, 10] == 1.0 and g[8, 8] == 0.5
    p, H = mve2.prior_grid("uniform")
    assert p.sum() == pytest.approx(1.0) and H == pytest.approx(math.log(mve2.N ** 2))
    p2, H2 = mve2.prior_grid(1.0)
    assert H2 < H


def test_greedy_finds_point_target_with_perfect_kernel():
    """A perfect single-cell kernel on a point prior finds the target in one glimpse (free path)."""
    p = np.zeros((mve2.N, mve2.N))
    c = (mve2.N - 1) // 2
    p[c, c] = 1.0
    K = np.zeros((1, 3, 3))
    K[0, 1, 1] = 1.0
    disc = np.ones((1, 1))
    cur, tix, plan = mve2.greedy(p, K, K, False, 2, disc)
    assert cur[0] == pytest.approx(1.0)
