"""F0 photometry diagnostics and controls (f0_spec §8; hypotheses.md §3 K1, K2, K3, K4, K8, K9)."""
import math

import numpy as np
import pytest
from scipy import integrate
from scipy.special import ellipe

from lumen.params import load_domain
from lumen.photometry import f0 as ph
from lumen.photometry import camera_pd, camera_pd_ref, make_lights, medium_vec, target_params
from lumen.world import Grid, make_scene

DOM = load_domain("water")
CAM = DOM.modality("camera")
CAMP = ph.camera_params(CAM)
BEAMS = DOM.beam_half_rad()


def shot_camp(read=0.0, n50=0.0, snr_th=5.0, snr_s=1.0, fpx=None, ncap=64.0):
    c = dict(CAM, read_noise_e=read, n50_px=n50, snr_th=snr_th, snr_s=snr_s, n_cap=ncap)
    if fpx is not None:
        c["f_px"] = fpx
    return ph.camera_params(c)


# --------------------------------------------------------------------------------------------- flux conservation
@pytest.mark.parametrize("theta_deg", [5, 10, 20, 40, 60, 90])
def test_flux_conservation(theta_deg):
    th = math.radians(theta_deg)
    phi = 3000.0
    i0 = phi / ph.light_omega(th)
    val, _ = integrate.quad(lambda p: i0 * math.exp(-ph.LN2 * (p / th) ** 2) * math.sin(p) * 2 * math.pi, 0,
                            math.pi, limit=200)
    assert abs(val - phi) / phi < 1e-4


def test_narrow_beam_brighter_on_axis():
    i0 = [make_lights(0, 0, 0, t, 1000.0)[0, ph.LI0] for t in BEAMS]
    assert all(a > b for a, b in zip(i0, i0[1:]))


# ------------------------------------------------------------------------------------------- sigma = 0 free space
def test_sigma0_equals_free_space():
    rng = np.random.default_rng(0)
    cells = rng.uniform(1, 30, (200, 2))
    L = make_lights([0.0, 5.0], [0.3, -2.0], [0.4, 1.0], [BEAMS[1], BEAMS[2]], [3000.0, 1500.0])
    tgt = target_params(0.1, 0.0, math.radians(1), 1.0, 1.0)
    out = camera_pd((0, 0), cells, L, medium_vec(0.0, 0.9, 0.92), CAMP, tgt, pd_floor=0.0)
    assert np.all(out.b == 0.0)
    # closed-form free-space irradiance
    E = np.zeros(len(cells))
    for l in L:
        d = cells - l[:2]
        r = np.maximum(np.hypot(d[:, 0], d[:, 1]), 0.1)
        psi = np.abs((np.arctan2(d[:, 1], d[:, 0]) - l[ph.LAIM] + np.pi) % (2 * np.pi) - np.pi)
        E += l[ph.LI0] * np.exp(-ph.LN2 * (psi / l[ph.LTH]) ** 2) / r ** 2
    rc = np.hypot(cells[:, 0], cells[:, 1])
    npx = (1.0 * CAM["f_px"] / rc) ** 2
    nsig = CAM["k_cam"] * 0.1 * E / np.pi * np.minimum(npx, 1)
    np.testing.assert_allclose(out.n_sig, nsig, rtol=1e-12)
    # continuity sigma -> 0
    out2 = camera_pd((0, 0), cells, L, medium_vec(1e-9, 0.9, 0.92), CAMP, tgt, pd_floor=0.0)
    np.testing.assert_allclose(out2.pd, out.pd, atol=1e-6)


# ---------------------------------------------------------------------------------------------------------- K3
@pytest.mark.parametrize("sigma", [0.0, 0.4])
def test_K3_snr_monotone_in_flux(sigma):
    cells = np.array([[r, 0.0] for r in (2, 5, 10, 20)])
    tgt = target_params(0.1, 0, 0.02, 1.0, 1.0)
    snrs = []
    for phi in np.geomspace(10, 1e5, 12):
        L = make_lights(0, 0.25, 0, BEAMS[1], phi)
        snrs.append(camera_pd((0, 0), cells, L, medium_vec(sigma, 0.55, 0.92), shot_camp(read=0.0), tgt,
                              pd_floor=0).snr)
    snrs = np.array(snrs)
    assert np.all(np.diff(snrs, axis=0) > 0)
    if sigma == 0:  # pure shot noise: SNR ∝ sqrt(Phi)
        ratio = snrs[1:] / snrs[:-1]
        np.testing.assert_allclose(ratio, (np.geomspace(10, 1e5, 12)[1] / 10) ** 0.5, rtol=1e-9)


# ---------------------------------------------------------------------------------------------------------- K1
def cassini_exact(a):
    return 2.0 * ellipe(a ** 4)  # area of {r1 r2 <= 1}, foci at +-a (a < 1)


@pytest.mark.parametrize("a,expected", [(0.0, 3.14), (0.3, 3.14), (0.6, 3.04), (0.9, 2.53), (0.99, 2.10)])
def test_K1_cassini_area(a, expected):
    """Clear air, unresolved Lambertian target, isotropic light, shot-noise threshold: the detection region is the
    Cassini oval r_l r_c <= b^2; area/b^2 vs a/b (a = half the light-camera separation) matches hypotheses.md K1."""
    assert abs(cassini_exact(a) - expected) < 0.006
    dx = 0.004
    g = np.arange(-1.6, 1.6, dx) + dx / 2
    X, Y = np.meshgrid(g, g)
    cells = np.stack([X.ravel(), Y.ravel()], 1)
    L = make_lights(-a, 0.0, 0.0, 1e4, 1e4)               # effectively isotropic
    tgt = target_params(0.5, 0.0, 0.02, 1e-4, 1.0)         # unresolved everywhere (N_px << 1)
    camp = shot_camp(read=0.0, n50=0.0, fpx=1.0)
    # threshold N_sig at r_l = r_c = 1 (on the bisector) -> region r_l r_c <= 1
    yb = math.sqrt(1 - a * a)
    ref = camera_pd((a, 0.0), np.array([[0.0, yb]]), L, medium_vec(0.0), camp, tgt, pd_floor=0)
    camp[ph.CTH] = math.sqrt(ref.n_sig[0])
    camp[ph.CS] = 1e-6
    out = camera_pd((a, 0.0), cells, L, medium_vec(0.0), camp, tgt, pd_floor=0)
    area = (out.pd >= 0.5).sum() * dx * dx
    assert abs(area - cassini_exact(a)) < 0.02
    assert abs(area - expected) < 0.03


def test_K1_area_decreasing_in_separation():
    areas = []
    for a in [0.0, 0.3, 0.6, 0.9, 0.99]:
        areas.append(cassini_exact(a))
    assert all(x >= y for x, y in zip(areas, areas[1:]))


# ---------------------------------------------------------------------------------------------------------- K2
def _axial_r50(light_xy, sigma=0.0, theta=BEAMS[1], camp=None, tgt=None):
    camp = CAMP if camp is None else camp
    tgt = target_params(0.05, 0, 0.02, 1.0, 1.0) if tgt is None else tgt
    rs = np.geomspace(0.3, 400, 1500)
    pds = np.zeros_like(rs)
    for k, r in enumerate(rs):
        aim = math.atan2(-light_xy[1], r - light_xy[0])     # tuned: light aimed at the target point
        L = make_lights(light_xy[0], light_xy[1], aim, theta, 3000.0)
        pds[k] = camera_pd((0, 0), np.array([[r, 0.0]]), L, medium_vec(sigma, 0.9, 0.92), camp, tgt,
                           pd_floor=0).pd[0]
    ok = np.nonzero(pds >= 0.5)[0]
    return rs[ok[-1]] if ok.size else 0.0


def test_K2_off_robot_light_never_improves_range_sigma0():
    camp = shot_camp(read=1.0, n50=64.0, snr_th=4.0)
    tgt = target_params(0.05, 0, 0.02, 0.05, 1.0)  # small target so range is photon-limited, not pixel-limited
    base = _axial_r50((0.0, 0.25), camp=camp, tgt=tgt)
    assert base > 1.0
    for s in [0.5, 1.0, 2.0, 4.0, 8.0]:
        assert _axial_r50((0.0, s), camp=camp, tgt=tgt) <= base + 1e-9
        assert _axial_r50((-s, 0.25), camp=camp, tgt=tgt) <= base + 1e-9


def test_K2_area_colocated_is_max_sigma0():
    """Detection area (isotropic light, 360 deg camera, resolved target up to N_cap) is largest with the light on
    the camera robot; separations comparable to the range shrink it (lattice-count tolerance 0.2 %)."""
    dx = 0.25
    g = np.arange(-45, 45, dx) + dx / 2
    X, Y = np.meshgrid(g, g)
    cells = np.stack([X.ravel(), Y.ravel()], 1)
    for read in (0.0, 1.0, 5.0):
        camp = shot_camp(read=read, n50=0.0, snr_th=4.0)
        tgt = target_params(0.05, 0, 0.02, 0.05, 1.0)
        areas = []
        for s in [0.0, 5.0, 10.0, 20.0, 30.0]:
            L = make_lights(s, 0.0, 0.0, 1e4, 3000.0)
            areas.append((camera_pd((0, 0), cells, L, medium_vec(0.0), camp, tgt, pd_floor=0).pd >= 0.5).sum())
        assert all(a <= areas[0] * 1.002 for a in areas[1:]), areas
        assert areas[-1] < 0.97 * areas[0], areas


# ---------------------------------------------------------------------------------------------------------- K4
def test_K4_backscatter_falls_and_contrast_rises_with_separation():
    """Jaffe 1990 qualitative trend: in a scattering medium, moving the light away from the camera reduces the
    backscatter veil and raises target contrast."""
    med = medium_vec(0.4, 0.9, 0.92)
    tgt = target_params(0.1, 0, 0.02, 1.0, 1.0)
    r = 5.0
    ss = np.array([0.25, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0])
    B, C = [], []
    for s in ss:
        L = make_lights(0.0, s, math.atan2(-s, r), BEAMS[1], 3000.0)
        o = camera_pd((0, 0), np.array([[r, 0.0]]), L, med, CAMP, tgt, pd_floor=0, force_b=True)
        B.append(o.b[0])
        C.append(o.n_sig[0] / (o.n_sig[0] + o.b[0]))
    B, C = np.array(B), np.array(C)
    assert np.all(np.diff(B) < 0), B
    assert np.all(np.diff(C) > 0), C
    assert C[-1] > 2 * C[0]


def test_K4_no_separation_benefit_at_sigma0():
    tgt = target_params(0.1, 0, 0.02, 1.0, 1.0)
    snr = []
    for s in [0.25, 0.5, 1.0, 2.0]:
        L = make_lights(0.0, s, math.atan2(-s, 5.0), BEAMS[1], 3000.0)
        snr.append(camera_pd((0, 0), np.array([[5.0, 0.0]]), L, medium_vec(0.0), CAMP, tgt, pd_floor=0).snr[0])
    assert all(a >= b for a, b in zip(snr, snr[1:]))


# ---------------------------------------------------------------------------------------------------------- K8
def _snr_vs_sep(tgt, sigma, ss, r=4.0):
    out = []
    for s in ss:
        L = make_lights(0.0, s, math.atan2(-s, r), BEAMS[1], 3000.0)
        out.append(camera_pd((0, 0), np.array([[r, 0.0]]), L, medium_vec(sigma, 0.9, 0.92), CAMP, tgt,
                             pd_floor=0, force_b=True).snr[0])
    return np.array(out)


def test_K8_retro_flip():
    ss = np.array([0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0])
    lam = target_params(0.1, 0.0, math.radians(1.0), 1.0, 1.0)
    retro = target_params(0.1, 100.0, math.radians(1.0), 1.0, 1.0)
    s_lam = ss[np.argmax(_snr_vs_sep(lam, 0.4, ss))]
    s_ret = ss[np.argmax(_snr_vs_sep(retro, 0.4, ss))]
    assert s_lam > ss[0] + 0.2      # Lambertian in turbid water: separation helps
    assert s_ret == ss[0]           # retroreflector: co-location wins (sign flip)


# ---------------------------------------------------------------------------------------------------------- K9
def _bsc(s, n_quad, r=5.0, sigma=0.4, forward=False):
    L = make_lights(0.0, s, 0.0, BEAMS[2], 3000.0)
    tgt = target_params(0.1, 0, 0.02, 1.0, 1.0)
    return camera_pd((0, 0), np.array([[r, 0.0]]), L, medium_vec(sigma, 0.9, 0.92, forward=forward),
                     ph.camera_params(dict(CAM, contrast_th=0.0)), tgt, n_quad=n_quad, pd_floor=0,
                     force_b=True).b[0]


def _bsc_brute(s, r=5.0, sigma=0.4, omega=0.9, g=0.92, n=400001, forward=False):
    th = BEAMS[2]
    i0 = 3000.0 / ph.light_omega(th)
    t = np.linspace(0, r, n)[1:-1]
    dx, dy = t - 0.0, -s * np.ones_like(t)
    rl = np.hypot(dx, dy)
    psi = np.abs(np.arctan2(dy, dx))
    cosg = (dx / rl) * (-1.0)
    d = 1 + g * g - 2 * g * cosg
    p = (1 - g * g) / (4 * np.pi * d ** 1.5)
    if not forward:
        I = i0 * np.exp(-ph.LN2 * (psi / th) ** 2)
        f = sigma * omega * p * I * np.exp(-sigma * (rl + t)) / rl ** 2
        return CAM["k_cam"] * np.trapezoid(f, t)
    _, _, _, cq, phi2 = medium_vec(sigma, omega, g)
    T = ph._beam_T_np(psi, rl, th, sigma, cq, phi2)
    f = sigma * omega * p * i0 * T * np.exp(-cq * t) / rl ** 2
    tg = target_params(0.1, 0, 0.02, 1.0, 1.0)
    # glow of the target (part of the returned background)
    E = i0 * ph._beam_T_np(np.array([abs(math.atan2(-s, r))]), np.array([math.hypot(r, s)]), th, sigma, cq, phi2) \
        / (r * r + s * s)
    glow = CAM["k_cam"] * tg[0] * E / np.pi * ph._glow_frac_np(np.array([r]), 1.0, sigma, cq, phi2)
    return CAM["k_cam"] * np.trapezoid(f, t) + glow[0]


def test_K9_s0_removes_singular_backscatter():
    # co-location limit is singular: B ~ 1/s as s -> 0
    b = [_bsc(s, 32) for s in (0.1, 0.01, 0.001)]
    assert b[1] / b[0] > 5 and b[2] / b[1] > 5
    # with a realistic s0 the integral is finite and the 16-node quadrature is converged (single scatter, A1)
    s0 = DOM.modality("light")["s0_m"]
    ref = _bsc_brute(s0)
    assert abs(_bsc(s0, 16) - ref) / ref < 0.01
    assert abs(_bsc(s0, 64) - ref) / ref < 0.002
    for s in (0.05, 0.25, 1.0):
        assert np.isfinite(_bsc(s, 16))
        assert np.isfinite(_bsc(s, 16, forward=True))
    # same convergence with the forward-scatter (beam-spread + QSSA return) veil of CALIB-F0
    for sig in (0.4, 1.5):
        ref = _bsc_brute(s0, sigma=sig, forward=True)
        assert abs(_bsc(s0, 16, sigma=sig, forward=True) - ref) / ref < 0.01
        assert _bsc(s0, 32, sigma=sig, forward=True) > _bsc(s0, 32, sigma=sig)   # forward scatter only adds veil


# ---------------------------------------------------------------------------------------- numba vs reference
@pytest.mark.parametrize("retro", [0.0, 100.0])
@pytest.mark.parametrize("sigma", [0.0, 0.4, 1.5])
def test_numba_matches_reference(retro, sigma):
    sc = make_scene("wreck_field", 3, n_wrecks=8)
    gr = sc.grid
    rng = np.random.default_rng(1)
    free = np.flatnonzero(~sc.occ.ravel())
    cam_c = free[rng.integers(free.size)]
    ci, cj = divmod(cam_c, gr.nx)
    cam_xy = ((cj + 0.5), (ci + 0.5))
    vis = free[gr.los_row(cam_c)[free]]
    cells_idx = vis[:300]
    cells_xy = np.stack([(cells_idx % gr.nx) + 0.5, (cells_idx // gr.nx) + 0.5], 1)
    lc = free[rng.integers(free.size, size=3)]
    lx = (lc % gr.nx) + 0.5 + rng.uniform(-0.3, 0.3, 3)
    ly = (lc // gr.nx) + 0.5 + rng.uniform(-0.3, 0.3, 3)
    L = make_lights(np.r_[cam_xy[0] + 0.2, lx], np.r_[cam_xy[1], ly], rng.uniform(-3, 3, 4),
                    BEAMS[rng.integers(0, 4, 4)], [3000, 1000, 2000, 500], np.r_[cam_c, lc])
    tgt = target_params(0.1, retro, math.radians(1.0), 1.0, 1.0)
    med = medium_vec(sigma, 0.6, 0.92)
    for camp in (CAMP, shot_camp(read=1.0, n50=0.0)):
        a = camera_pd(cam_xy, cells_xy, L, med, camp, tgt, grid=gr, cells_idx=cells_idx)
        b = camera_pd_ref(cam_xy, cells_xy, L, med, camp, tgt, grid=gr, cells_idx=cells_idx)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12)
    assert np.any(a.pd > 0)


def test_contrast_gate_numba_matches_reference():
    cam = dict(CAM, contrast_th=0.2, contrast_s=0.05)
    camp = ph.camera_params(cam)
    cells = np.stack([np.linspace(0.5, 15, 60), np.zeros(60)], 1)
    L = make_lights(0, 0.25, 0, BEAMS[1], 3000)
    tgt = target_params(0.05, 0, 0.02, 1.0, 1.0)
    a = camera_pd((0, 0), cells, L, medium_vec(0.4, 0.55, 0.92), camp, tgt)
    b = camera_pd_ref((0, 0), cells, L, medium_vec(0.4, 0.55, 0.92), camp, tgt)
    np.testing.assert_allclose(a.pd, b.pd, rtol=1e-9, atol=1e-12)
    a0 = camera_pd((0, 0), cells, L, medium_vec(0.0), camp, tgt)  # gate inactive without a veil
    a1 = camera_pd((0, 0), cells, L, medium_vec(0.0), CAMP, tgt)
    np.testing.assert_allclose(a0.pd, a1.pd)


# ----------------------------------------------------------------------------------- no light through occluders
def test_no_light_through_walls():
    occ = np.zeros((20, 20), bool)
    occ[:, 10] = True
    gr = Grid(occ, 1.0)
    cam = (15.5, 10.5)
    cam_c = 10 * 20 + 15
    cells_idx = np.array([10 * 20 + 18, 12 * 20 + 17, 8 * 20 + 19])
    cells_xy = np.stack([(cells_idx % 20) + 0.5, (cells_idx // 20) + 0.5], 1)
    L = make_lights(5.5, 10.5, 0.0, BEAMS[3], 1e5, cells=[10 * 20 + 5])     # behind the wall, aimed at it
    tgt = target_params(0.5, 100.0, math.radians(1), 1.0, 1.0)
    for sigma in (0.0, 0.4):
        o = camera_pd(cam, cells_xy, L, medium_vec(sigma, 0.9, 0.92), CAMP, tgt, grid=gr, cells_idx=cells_idx,
                      force_b=True)
        assert np.all(o.n_sig == 0) and np.all(o.b == 0) and np.all(o.pd == 0)
    # the same light with a door in the wall does reach
    occ2 = occ.copy()
    occ2[8:13, 10] = False
    gr2 = Grid(occ2, 1.0)
    o = camera_pd(cam, cells_xy, L, medium_vec(0.0), CAMP, tgt, grid=gr2, cells_idx=cells_idx)
    assert np.any(o.n_sig > 0)


def test_unlit_cells_zero_pd_darkness():
    """sigma = 0, no ambient: cells no light can see have P_d exactly 0; lights off -> P_d = 0 everywhere."""
    cells = np.random.default_rng(2).uniform(0.5, 30, (500, 2))
    tgt = target_params(0.5, 100.0, math.radians(1), 1.0, 1.0)
    o = camera_pd((0, 0), cells, np.zeros((0, ph.NLCOL)), medium_vec(0.0), CAMP, tgt, pd_floor=0)
    assert np.all(o.pd == 0.0) and np.all(o.snr == 0.0)
    o = camera_pd_ref((0, 0), cells, np.zeros((0, ph.NLCOL)), medium_vec(0.0), CAMP, tgt, pd_floor=0)
    assert np.all(o.pd == 0.0)


# ------------------------------------------------------------------------- forward scatter (CALIB-F0 additions)
@pytest.mark.parametrize("theta_deg", [10, 40])
@pytest.mark.parametrize("r", [0.5, 3.0, 10.0])
def test_beam_spread_conserves_quasi_single_scatter_flux(theta_deg, r):
    """The broadened beam carries exactly Phi e^{-c_q r}: direct Phi e^{-c r} plus the forward-scattered power."""
    th = math.radians(theta_deg)
    sigma, omega, g = 0.8, 0.72, 0.92
    _, _, _, cq, phi2 = medium_vec(sigma, omega, g)
    psi = np.linspace(0, math.pi, 200001)
    T = ph._beam_T_np(psi, np.full_like(psi, r), th, sigma, cq, phi2)
    i0 = 1000.0 / ph.light_omega(th)
    flux = 2 * math.pi * np.trapezoid(i0 * T * np.sin(psi), psi)
    assert abs(flux / (1000.0 * math.exp(-cq * r)) - 1.0) < 2e-3


def test_forward_off_and_sigma0_reduce_to_single_scatter():
    tgt = target_params(0.1, 0, 0.02, 1.0, 1.0)
    L = make_lights(0.0, 0.25, 0.0, BEAMS[1], 3000.0)
    cells = np.array([[r, 0.0] for r in (1.0, 3.0, 8.0)])
    a = camera_pd((0, 0), cells, L, medium_vec(0.0, 0.9, 0.92), CAMP, tgt, pd_floor=0)
    b = camera_pd((0, 0), cells, L, medium_vec(0.0, 0.9, 0.92, forward=False), CAMP, tgt, pd_floor=0)
    np.testing.assert_allclose(a.n_sig, b.n_sig, rtol=1e-12)
    c = camera_pd((0, 0), cells, L, np.array([0.4, 0.9, 0.92]), CAMP, tgt, pd_floor=0)   # 3-vector accepted
    d = camera_pd((0, 0), cells, L, medium_vec(0.4, 0.9, 0.92), CAMP, tgt, pd_floor=0)
    np.testing.assert_allclose(c.b, d.b, rtol=1e-12)


@pytest.mark.parametrize("V,lo,hi", [(150.0, 0.10, 0.30), (10.0, 0.55, 0.90)])
def test_multiple_scatter_veil_share_matches_monte_carlo(V, lo, hi):
    """External check of the parameter-free forward-scatter veil: Dumont et al. (headlamp Monte Carlo in fog) report
    the multiple-scattering share of the backscattered veil rising from > 15 % at V_met = 150 m to ~80 % in very
    dense fog. Headlamp-like geometry: 0.65 m camera-light offset, 20-40 deg beams, fog omega 0.999, g 0.85."""
    camp = ph.camera_params(dict(CAM, contrast_th=0.0))
    tgt = target_params(0.07, 0, 0.02, 1.0, 1.0)
    s = 3.912 / V
    for th in (20, 40):
        L = make_lights(0.0, 0.65, 0.0, math.radians(th), 1000.0)
        r = min(3 * V, 300.0)
        b = [camera_pd((0, 0), np.array([[r, 0.0]]), L, medium_vec(s, 0.999, 0.85, forward=f), camp, tgt,
                       pd_floor=0, force_b=True, n_quad=32).b[0] for f in (False, True)]
        share = 1 - b[0] / b[1]
        assert lo <= share <= hi, (V, th, share)


# ------------------------------------------------------------------- AIRCAL-F0: Mie checks and fog glory back lobe
def test_mie_limits():
    """BHMIE: extinction paradox (Q_ext -> 2) and the Rayleigh limit Q_sca = 8/3 x^4 |(m^2-1)/(m^2+2)|^2."""
    from lumen.photometry import mie
    assert abs(mie.bhmie(1000.0, 1.333 + 0j, np.array([1.0]))[0] - 2.0) < 0.03
    x, m = 0.01, 1.5 + 0j
    qs = mie.bhmie(x, m, np.array([1.0]))[1]
    assert abs(qs / (8 / 3 * x ** 4 * abs((m * m - 1) / (m * m + 2)) ** 2) - 1) < 1e-3


def test_mie_fog_lidar_ratio_and_lwir_ratio():
    """Fog droplets (gamma, r_eff 6 um): lidar ratio S = 1/(omega p(180)) ~ 18-20 sr for liquid-water cloud
    (O'Connor et al. 2004 use 18.8 sr) and LWIR(10 um)/visible extinction ~0.4-0.7 for radiation fog."""
    from lumen.photometry import mie
    r, w = mie.gamma_radii(4.0, 6.0)
    _, om, g, th, p = mie.poly_optics(r, w, 0.55, mie.WATER_M[0.55])
    assert 15.0 < 1.0 / (om * p[-1]) < 30.0
    assert 0.83 < g < 0.88
    ratio, _, _, back = mie.fog_ratios(4.0, 6.0, 10.0)
    assert 0.4 < ratio < 0.8
    assert back > 3.0          # HG(g) under-predicts 170-180 deg fog backscatter several-fold (glory)


def test_back_lobe_default_unchanged_and_numba_matches_reference():
    med5 = medium_vec(0.3, 0.999, 0.85)
    assert med5.size == 5                                   # default vector (env, tests) unchanged
    med7 = medium_vec(0.3, 0.999, 0.85, back_lobe=(0.014, 0.68))
    assert med7.size == 7 and med7[3] > med5[3]             # more back-hemisphere scattering -> larger c_q
    cells = np.stack([np.linspace(0.5, 15, 40), np.zeros(40)], 1)
    L = make_lights(0, 0.15, 0, BEAMS[0], 3000)
    tgt = target_params(0.07, 0, 0.02, 0.6, 1.0)
    a5 = camera_pd((0, 0), cells, L, med5, CAMP, tgt, pd_floor=0)
    a0 = camera_pd((0, 0), cells, L, np.r_[med5, 0.0, 0.0], CAMP, tgt, pd_floor=0)
    np.testing.assert_array_equal(a5.b, a0.b)
    a = camera_pd((0, 0), cells, L, med7, CAMP, tgt, pd_floor=0)
    b = camera_pd_ref((0, 0), cells, L, med7, CAMP, tgt, pd_floor=0)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12)
    assert np.all(a.b[3:] > 2.5 * a5.b[3:])                 # glory raises the co-located veil several-fold
