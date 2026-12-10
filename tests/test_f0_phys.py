"""PHYS-F0: incidence model, common random numbers, persistent sonar clutter, correlated glimpses, cell size.

Review 2026-12-02 items 8-11, 13 (docs/reviews/2026-12-02_MVE0_review.md).
"""
import math

import numpy as np
import pytest

from lumen.params import load_domain
from lumen.photometry import f0 as ph
from lumen.photometry import camera_pd, camera_pd_ref, make_lights, medium_vec, target_params
from lumen.sim import Env, TeamSpec
from lumen.sim.env import S_CAM_T, crn_uniforms
from lumen.world import make_scene

W = load_domain("water")
CAM = W.modality("camera")
CAMP = ph.camera_params(CAM)
BEAMS = W.beam_half_rad()


def shot_camp(read=0.0, n50=0.0, snr_th=5.0):
    return ph.camera_params(dict(CAM, read_noise_e=read, n50_px=n50, snr_th=snr_th, n_cap=64.0))


# ------------------------------------------------------------------------------------------------ incidence model
def test_target_params_legacy_vector_unchanged():
    t = target_params(0.1, 0.0, 0.02, 1.0, 1.0)
    assert t.shape == (5,)
    assert target_params(0.1, 0.0, 0.02, 1.0, 1.0, incidence="sphere").shape == (7,)


def test_lambert_sphere_phase_law():
    a = np.linspace(0, math.pi, 50)
    ref = (np.sin(a) + (np.pi - a) * np.cos(a)) / np.pi
    np.testing.assert_allclose(ph.lambert_sphere_phase_np(np.cos(a)), ref, atol=1e-12)
    np.testing.assert_allclose([ph.lambert_sphere_phase(math.cos(x)) for x in a], ref, atol=1e-12)
    assert ph.lambert_sphere_phase(1.0) == 1.0 and ph.lambert_sphere_phase(-1.0) == 0.0


def _single(light_xy, aim, tgt, r=5.0, sigma=0.0, forward=True):
    L = make_lights(light_xy[0], light_xy[1], aim, BEAMS[2], 3000.0)
    return camera_pd((0, 0), np.array([[r, 0.0]]), L, medium_vec(sigma, 0.9, 0.92, forward=forward), shot_camp(1.0), tgt,
                     pd_floor=0.0, force_b=True)


def test_sphere_light_behind_target_gives_no_signal():
    """Camera at origin, target at (5, 0). A light behind the target (relative to the camera) lights only the far
    face: c_inc = 1 credits it fully, the sphere model gives zero signal; 90 deg phase gives 1/pi."""
    const = target_params(0.1, 0.0, 0.02, 1.0, 1.0)
    sph = target_params(0.1, 0.0, 0.02, 1.0, 1.0, incidence="sphere")
    behind = ((10.0, 0.0), math.pi)
    assert _single(*behind, const).n_sig[0] > 0
    assert _single(*behind, sph).n_sig[0] == pytest.approx(0.0, abs=1e-12)
    assert _single(*behind, sph).pd[0] == 0.0
    side = ((5.0, 5.0), -math.pi / 2)
    np.testing.assert_allclose(_single(*side, sph).n_sig[0] / _single(*side, const).n_sig[0], 1 / math.pi, rtol=1e-9)
    near = ((0.0, 0.01), 0.0)
    np.testing.assert_allclose(_single(*near, sph).n_sig[0] / _single(*near, const).n_sig[0], 1.0, rtol=1e-4)
    # the single-scatter veil does not depend on the target model (the forward-scatter glow does: it is target light)
    assert _single(*side, sph, sigma=0.4, forward=False).b[0] == pytest.approx(
        _single(*side, const, sigma=0.4, forward=False).b[0], rel=1e-12)


def test_panel_cosine_law_and_back_face():
    """Panel facing the camera (normal pi): co-located light ~ facing panel; light at 60 deg incidence -> cos 60;
    camera behind the panel -> nothing; oblique view shrinks pixels on target by cos(view)."""
    const = target_params(0.1, 0.0, 0.02, 1.0, 1.0)
    face = target_params(0.1, 0.0, 0.02, 1.0, 1.0, incidence="panel", normal=math.pi)
    back = target_params(0.1, 0.0, 0.02, 1.0, 1.0, incidence="panel", normal=0.0)
    near = ((0.0, 0.01), 0.0)
    np.testing.assert_allclose(_single(*near, face).n_sig[0] / _single(*near, const).n_sig[0], 1.0, rtol=1e-4)
    lx, ly = 5.0 - 4.0 * math.cos(math.radians(60)), 4.0 * math.sin(math.radians(60))
    sixty = ((lx, ly), math.atan2(-ly, 5.0 - lx))
    np.testing.assert_allclose(_single(*sixty, face).n_sig[0] / _single(*sixty, const).n_sig[0], 0.5, rtol=1e-9)
    out = _single(*near, back, sigma=0.4)
    assert out.pd[0] == 0.0 and out.n_sig[0] == 0.0


@pytest.mark.parametrize("incidence,normal", [("sphere", 0.0), ("panel", 2.0), ("panel", -0.7)])
@pytest.mark.parametrize("retro", [0.0, 100.0])
@pytest.mark.parametrize("sigma,lobe", [(0.0, None), (0.4, None), (1.5, None), (0.3, (0.014, 0.68))])
def test_numba_matches_reference_incidence(incidence, normal, retro, sigma, lobe):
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
    tgt = target_params(0.1, retro, math.radians(1.0), 1.0, 1.0, incidence=incidence, normal=normal)
    med = medium_vec(sigma, 0.6, 0.92, back_lobe=lobe)
    for camp in (CAMP, shot_camp(read=1.0)):
        a = camera_pd(cam_xy, cells_xy, L, med, camp, tgt, grid=gr, cells_idx=cells_idx)
        b = camera_pd_ref(cam_xy, cells_xy, L, med, camp, tgt, grid=gr, cells_idx=cells_idx)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12)
    assert np.any(a.pd > 0)


def test_objects_pd_matches_camera_pd():
    sc = make_scene("open", 0)
    gr = sc.grid
    tgt = target_params(0.1, 0.0, 0.02, 0.5, 1.0, incidence="panel")
    L = make_lights(10.2, 10.5, 0.0, BEAMS[2], 3000.0, gr.nx * 10 + 10)
    cells = np.array([10 * gr.nx + 15, 12 * gr.nx + 16, 9 * gr.nx + 14], dtype=np.int64)
    normals = np.array([math.pi, 2.5, 0.3])
    qu, qw = ph.gauss_legendre_01(16)
    med = medium_vec(0.2, 0.8, 0.9)
    got = ph.objects_pd(10.5, 10.5, cells, normals, L, gr.los, gr.h, gr.nx, gr.ny, med, CAMP, tgt, qu, qw, 1e-7)
    for f, n_, g in zip(cells, normals, got):
        t = tgt.copy()
        t[ph.TNORM] = n_
        xy = np.array([[(f % gr.nx) + 0.5, (f // gr.nx) + 0.5]])
        assert g == pytest.approx(camera_pd((10.5, 10.5), xy, L, med, CAMP, t, grid=gr, cells_idx=[f]).pd[0],
                                  rel=1e-12, abs=1e-15)
    assert got[0] > 0 and got[2] == 0.0      # facing vs back face


def _axial_r50(light, tgt, camp, rs=np.geomspace(0.3, 120, 400)):
    L = make_lights(light[0], light[1], 0.0, 1e4, 3000.0)
    pds = camera_pd((0, 0), np.stack([rs, np.zeros_like(rs)], 1), L, medium_vec(0.0), camp, tgt, pd_floor=0).pd
    ok = np.nonzero(pds >= 0.5)[0]
    return rs[ok[-1]] if ok.size else 0.0


def test_K2_sphere_off_robot_light_never_improves_range():
    camp = shot_camp(read=1.0, n50=64.0, snr_th=4.0)
    tgt = target_params(0.05, 0, 0.02, 0.05, 1.0, incidence="sphere")
    base = _axial_r50((0.0, 0.25), tgt, camp)
    assert base > 1.0
    for s in [0.5, 1.0, 2.0, 4.0, 8.0]:
        assert _axial_r50((0.0, s), tgt, camp) <= base + 1e-9
        assert _axial_r50((-s, 0.25), tgt, camp) <= base + 1e-9


def test_K4_K8_sphere():
    """K4 (veil falls, contrast rises with separation) and the K8 retro flip still hold with the sphere model."""
    med = medium_vec(0.4, 0.9, 0.92)
    lam = target_params(0.1, 0.0, math.radians(1.0), 1.0, 1.0, incidence="sphere")
    ret = target_params(0.1, 100.0, math.radians(1.0), 1.0, 1.0, incidence="sphere")
    ss = np.array([0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0])
    B, C, snr_l, snr_r = [], [], [], []
    for s in ss:
        L = make_lights(0.0, s, math.atan2(-s, 4.0), BEAMS[1], 3000.0)
        o = camera_pd((0, 0), np.array([[4.0, 0.0]]), L, med, CAMP, lam, pd_floor=0, force_b=True)
        B.append(o.b[0])
        C.append(o.n_sig[0] / (o.n_sig[0] + o.b[0]))
        snr_l.append(o.snr[0])
        snr_r.append(camera_pd((0, 0), np.array([[4.0, 0.0]]), L, med, CAMP, ret, pd_floor=0, force_b=True).snr[0])
    assert np.all(np.diff(B[3:]) < 0) and np.all(np.diff(C[3:]) > 0)
    assert ss[int(np.argmax(snr_l))] > ss[0] + 0.2
    assert ss[int(np.argmax(snr_r))] == ss[0]


def test_retro_lobe_kept_under_sphere():
    """The retroreflective lobe term is the same under 'const' and 'sphere' (only the diffuse term changes)."""
    L = make_lights(0.0, 0.5, math.atan2(-0.5, 4.0), BEAMS[1], 3000.0)
    out = {}
    for inc in ("const", "sphere"):
        for rg in (0.0, 100.0):
            t = target_params(0.1, rg, math.radians(10.0), 1.0, 1.0, incidence=inc)
            out[inc, rg] = camera_pd((0, 0), np.array([[4.0, 0.0]]), L, medium_vec(0.0), CAMP, t, pd_floor=0).n_sig[0]
    np.testing.assert_allclose(out["const", 100.0] - out["const", 0.0], out["sphere", 100.0] - out["sphere", 0.0],
                               rtol=1e-12)
    assert out["sphere", 0.0] < out["const", 0.0]


# ------------------------------------------------------------------------------------------------ env options
def _scene(**kw):
    kw.setdefault("n_targets", 3)
    kw.setdefault("clutter_density", 3.0)
    return make_scene(kw.pop("gen", "open"), kw.pop("seed", 0), **kw)


def _acts(env, rng):
    a = env.headlamp_actions()
    a[:, 0] = rng.integers(0, 9, env.N)
    return a


def test_env_defaults_and_config():
    env = Env(_scene(), TeamSpec.from_codes(["LC", "S"], W), W, band="clear", seed=0)
    assert env.incidence == "sphere" and env.crn and env.persistent_clutter and not env.correlated_glimpses
    assert env.tgt.shape == (7,) and int(env.tgt[ph.TMODE]) == ph.INC_SPHERE
    e2 = Env(_scene(), TeamSpec.from_codes(["LC", "S"], W), W, band="clear", seed=0, incidence="const", crn=False,
             persistent_clutter=False)
    assert e2.tgt.shape == (5,) and e2.config_hash != env.config_hash
    with pytest.raises(ValueError):
        Env(_scene(), TeamSpec.from_codes(["LC"], W), W, incidence="bogus")


def test_crn_uniforms_pure_and_uniform():
    objs = np.arange(200000)
    u = crn_uniforms(7, 1, 3, 2, objs)
    assert np.array_equal(u, crn_uniforms(7, 1, 3, 2, objs))
    assert u[17] == crn_uniforms(7, 1, 3, 2, np.array([17]))[0]
    assert abs(u.mean() - 0.5) < 0.003 and abs(u.var() - 1 / 12) < 0.002 and u.min() >= 0 and u.max() < 1
    h, _ = np.histogram(u, 20, (0, 1))
    assert h.min() > 0.95 * len(u) / 20
    for other in (crn_uniforms(8, 1, 3, 2, objs), crn_uniforms(7, 2, 3, 2, objs), crn_uniforms(7, 1, 4, 2, objs),
                  crn_uniforms(7, 1, 3, 3, objs)):
        assert abs(np.corrcoef(u, other)[0, 1]) < 0.01


def _run_log(env, acts_fn, steps=200):
    log = []
    for t in range(steps):
        if env.done:
            break
        _, info = env.step(acts_fn(env, t))
        log.append(([d for d in info.detections if d[0] == 0], [c["pos"] for c in info.cues if c["robot"] == 0]))
    return log


@pytest.mark.parametrize("band", ["clear", "turbid"])
def test_crn_identical_actions_identical_outcomes(band):
    sc = _scene(gen="wreck_field", n_wrecks=6)
    team = TeamSpec.from_codes(["LC", "S", "C", "L"], W)
    rng = np.random.default_rng(5)
    acts = [_acts(Env(sc, team, W, band=band), rng) for _ in range(200)]
    e1, e2 = Env(sc, team, W, band=band, seed=3), Env(sc, team, W, band=band, seed=3)
    l1 = _run_log(e1, lambda e, t: acts[t])
    l2 = _run_log(e2, lambda e, t: acts[t])
    assert l1 == l2 and np.array_equal(e1.b, e2.b) and e1.cues == e2.cues
    assert np.array_equal(e1.confirmed, e2.confirmed) and np.array_equal(e1.rejected, e2.rejected)


def test_crn_other_robot_actions_do_not_shift_draws():
    """Robot 0 (LC) confirms/rejects identically whether the sonar teammate (robot 1) wanders or stays; with the
    legacy single sequential RNG the teammate's draws shift robot 0's outcomes."""
    sc = _scene(n_targets=4, clutter_density=6.0, seed=2)
    team = TeamSpec.from_codes(["LC", "S"], W)
    rng = np.random.default_rng(0)
    m0 = rng.integers(0, 9, 300)
    m1 = rng.integers(0, 9, 300)

    def acts(stay):
        def f(env, t):
            a = env.headlamp_actions()
            a[0, 0] = m0[t]
            a[1, 0] = 0 if stay else m1[t]
            a[1, 1] = 0
            return a
        return f

    def cam_log(env, fn):
        log = []
        for t in range(300):
            if env.done:
                break
            _, info = env.step(fn(env, t))
            log.append([d for d in info.detections if d[0] == 0])
        return log, len(env.cues)

    outs = {}
    for crn in (True, False):
        a, na = cam_log(Env(sc, team, W, band="clear", seed=1, crn=crn), acts(True))
        b, nb = cam_log(Env(sc, team, W, band="clear", seed=1, crn=crn), acts(False))
        assert na != nb                                 # the teammate really did something different
        assert sum(map(len, a)) >= 3                    # robot 0 had real camera events
        outs[crn] = a == b
    assert outs[True]
    assert not outs[False]


def test_clone_preserves_crn_and_glimpse_state():
    sc = _scene()
    env = Env(sc, TeamSpec.from_codes(["LC", "S"], W), W, band="clear", seed=4, correlated_glimpses=True)
    rng = np.random.default_rng(1)
    for _ in range(30):
        env.step(_acts(env, rng))
    c = env.clone()
    acts = [_acts(env, rng) for _ in range(60)]
    for a in acts:
        if not env.done:
            env.step(a)
        if not c.done:
            c.step(a)
    assert np.array_equal(env.b, c.b) and env.cues == c.cues and np.array_equal(env._gl_z, c._gl_z)


def test_legacy_mode_uses_sequential_rng():
    sc = _scene()
    team = TeamSpec.from_codes(["LC", "S"], W)
    env = Env(sc, team, W, band="clear", seed=0, incidence="const", crn=False, persistent_clutter=False)
    s0 = env.rng.bit_generator.state
    rng = np.random.default_rng(0)
    for _ in range(20):
        env.step(_acts(env, rng))
    assert env.rng.bit_generator.state != s0
    env2 = Env(sc, team, W, band="clear", seed=0)
    for _ in range(20):
        env2.step(_acts(env2, rng))
    assert env2.rng.bit_generator.state == np.random.default_rng(0).bit_generator.state   # CRN never touches rng


# ------------------------------------------------------------------------------------------ persistent clutter
def _sonar_rates(persistent, steps=150, seed=0):
    sc = _scene(n_targets=1, clutter_density=8.0, seed=1)
    env = Env(sc, TeamSpec.from_codes(["S"], W), W, band="clear", seed=seed, persistent_clutter=persistent)
    env.t_max = None
    a = env.noop_actions()
    vis = np.zeros(env.grid.ncell, bool)
    vis[env.visible_cells(0, "sonar")] = True
    pd = env.pd_map(who=0, modality="sonar").ravel()
    in_fov = np.flatnonzero(vis[env.c_flat] & (pd[env.c_flat] > 0.5))
    counts = np.zeros(len(env.clutter))
    for _ in range(steps):
        _, info = env.step(a)
        for d in info.detections:
            if d[2] == "clutter":
                counts[[c for c in range(len(env.clutter)) if tuple(env.clutter[c]) == d[3]][0]] += 1
    return env, in_fov, counts / steps


def test_persistent_mine_like_clutter():
    env, fov, rate = _sonar_rates(True)
    p_ml = W.modality("sonar")["p_fa_per_clutter"]
    assert len(fov) >= 20
    ml = env.mine_like[fov]
    assert ml.any() and (~ml).any()
    assert abs(env.mine_like.mean() - p_ml) < 0.15
    # mine-like objects answer on most scans (sonar P_d > 0.5 here); others only rarely
    assert rate[fov][ml].min() > 0.4
    assert rate[fov][~ml].mean() < 0.05
    # same seed -> same flags; flags differ across seeds
    assert np.array_equal(env.mine_like, Env(env.scene, env.team, W, band="clear", seed=0).mine_like)
    env_b, _, _ = _sonar_rates(True, steps=1, seed=9)
    assert not np.array_equal(env.mine_like, env_b.mine_like)


def test_legacy_iid_clutter():
    env, fov, rate = _sonar_rates(False)
    p = W.modality("sonar")["p_fa_per_clutter"]
    assert abs(rate[fov].mean() - p) < 0.05
    assert rate[fov].min() > 0.1              # every clutter object eventually cues (free rejection by rescans)


# ------------------------------------------------------------------------------------------ correlated glimpses
def _glimpse_env(**kw):
    sc = _scene(n_targets=1, clutter_density=40.0)
    return Env(sc, TeamSpec.from_codes(["LC"], W), W, band="clear", seed=0, correlated_glimpses=True, **kw)


def _stare(env, p=0.2, steps=10, move=None):
    """Fraction of clutter objects with at least one u < p over `steps` repeated looks at fixed geometry."""
    M = len(env.clutter)
    objs = len(env.targets) + np.arange(M)
    hit = np.zeros(M, bool)
    ij = env.clutter.copy()
    for t in range(steps):
        if move is not None and t == move:
            ij = ij + np.array([0, 30])          # change the viewing geometry a lot
        u = env._glimpse_u(0, np.arange(M), objs, np.full(M, p), 0.5, 0.5, ij, t, 2)
        hit |= u < p
        env.t += 1.0
    return hit.mean()


def test_correlated_glimpses_staring_does_not_accumulate():
    env = _glimpse_env()
    assert len(env.clutter) > 400
    assert abs(_stare(env) - 0.2) < 0.06                     # frozen latent: ~P_d, not 1 - 0.8^10 = 0.89
    env = _glimpse_env()
    assert _stare(env, move=5) > 0.3                          # a new geometry redraws the latent
    env = _glimpse_env(glimpse_params={"tau_s": 2.0})
    assert abs(_stare(env) - (1 - 0.8 ** 5)) < 0.06          # tau 2 s: 5 independent draws in 10 s
    env = _glimpse_env(glimpse_params={"rho": 0.0})
    assert abs(_stare(env) - (1 - 0.8 ** 10)) < 0.06          # rho = 0 recovers i.i.d.
    env = Env(_scene(n_targets=1, clutter_density=40.0), TeamSpec.from_codes(["LC"], W), W, band="clear", seed=0)
    M = len(env.clutter)
    hit = np.zeros(M, bool)
    for t in range(10):
        hit |= env._glimpse_u(0, np.arange(M), 1 + np.arange(M), np.full(M, 0.2), 0.5, 0.5, env.clutter, t, 2) < 0.2
    assert abs(hit.mean() - (1 - 0.8 ** 10)) < 0.06           # default (off) is i.i.d.


def test_correlated_glimpses_env_runs_and_finds():
    sc = make_scene("open", 4, n_targets=1, clutter_density=0.0)
    env = Env(sc, TeamSpec.from_codes(["LC"], W), W, band="dark", seed=0, correlated_glimpses=True)
    ti, tj = sc.targets[0]
    env.cells[0] = [ti, max(1, tj - 4)]
    a = env.headlamp_actions()
    a[0, 5] = 0.0
    a[0, 2] = 0.0
    for _ in range(20):
        env.step(a)
        if env.done:
            break
    assert env.done


# --------------------------------------------------------------------------------------------- panel in env
def test_panel_env_known_normals():
    """Known normals: a target facing away from the camera is never confirmed; facing it is confirmed fast."""
    sc = make_scene("open", 4, n_targets=1, clutter_density=0.0)
    ti, tj = sc.targets[0]
    res = {}
    for name, nrm in (("face", math.pi), ("away", 0.0)):
        env = Env(sc, TeamSpec.from_codes(["LC"], W), W, band="clear", seed=0, incidence="panel",
                  panel_normals=[nrm])
        env.cells[0] = [ti, max(1, tj - 3)]
        a = env.headlamp_actions()
        a[0, 2] = a[0, 5] = 0.0
        for _ in range(30):
            env.step(a)
            if env.done:
                break
        res[name] = env.done
    assert res["face"] and not res["away"]


def test_panel_env_random_normals_runs():
    env = Env(_scene(clutter_density=5.0), TeamSpec.from_codes(["LC", "LC"], W), W, band="clear", seed=0,
              incidence="panel")
    assert env.t_normal.shape == (3,) and np.ptp(env.c_normal) > 0
    rng = np.random.default_rng(0)
    for _ in range(100):
        if env.done:
            break
        env.step(_acts(env, rng))


# ------------------------------------------------------------------------------------------------ cell size
def test_half_metre_cells_and_large_sonar_map():
    sc = make_scene("wreck_field", 0, size_m=40.0, h=0.5, n_targets=2, clutter_density=0.5)
    assert sc.occ.shape == (80, 80)
    env = Env(sc, TeamSpec.from_codes(["LC", "L", "S", "C"], W), W, band="murky", seed=0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        env.step(_acts(env, rng))
    assert env.pd_map(who=0).max() >= 0.0
