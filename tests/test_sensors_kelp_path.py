"""GEN-SENSORS (orchestrator request): ray-integrated transmission in Env 2-D vis mode (vis_path) and acoustic
transmission for sonar (sonar_vis='path', acoustic_tau_scale). Default off and bit-identical when off."""
import math

import numpy as np
import pytest

from lumen.params import load_domain
from lumen.photometry import f0 as ph
from lumen.sim import Env, TeamSpec
from lumen.sim.env import ACOUSTIC_TAU_SCALE_DEFAULT, path_tau
from lumen.world import make_scene
from lumen.world.water_extra import _vis, make_water_scene


@pytest.fixture(scope="module")
def kelp():
    return make_water_scene("kelp_forest", 1, size_m=30.0, h=1.0)


def _env(sc, codes=("LC", "S", "C", "L"), band="turbid", seed=1, t_max=40.0, **kw):
    W = load_domain("water")
    return Env(sc, TeamSpec.from_codes(list(codes), W), W, band=band, seed=seed, t_max=t_max, **kw)


def _fp(env, arm="headlamp_frontier", seed=1):
    from lumen.planners import make_policy
    pol = make_policy(arm, {}, seed)
    pol.reset(env)
    acts = []
    while not env.done:
        a = pol.act(env)
        acts.append(np.nan_to_num(np.asarray(a, float)).copy())
        env.step(a)
    return (env.config_hash, env.confirmed.tolist(), np.array(acts).tobytes(), env.b.tobytes(),
            repr([(c["pos"], c["t"]) for c in env.cues]), env.energy.tobytes())


def _path_tau_np(od2, i0, j0, i1, j1):
    di, dj = i1 - i0, j1 - j0
    L = math.hypot(di, dj)
    if L == 0:
        return 1.0
    ns = int(4 * max(abs(di), abs(dj))) + 1
    t = np.arange(ns + 1) / ns
    ii = np.floor(i0 + 0.5 + t * di).astype(int)
    jj = np.floor(j0 + 0.5 + t * dj).astype(int)
    w = np.ones(ns + 1)
    w[0] = w[-1] = 0.5
    return math.exp(-float((w * od2[ii, jj]).sum()) / ns * L)


def test_flags_off_bit_identical(kelp):
    a = _fp(_env(kelp))
    b = _fp(_env(kelp, vis_path=False, sonar_vis="target"))
    assert a == b
    open_sc = make_scene("open", 2, size_m=30.0, n_targets=2, clutter_density=0.5, domain=load_domain("water"))
    c = _fp(_env(open_sc))
    d = _fp(_env(open_sc, vis_path=True, sonar_vis="path"))     # no partial transmission -> flags inert
    assert c == d


def test_flags_enter_hash_only_when_active(kelp):
    e0 = _env(kelp)
    e1 = _env(kelp, vis_path=True, sonar_vis="path")
    assert "sensors" not in e0.config
    assert e1.config["sensors"] == {"vis_path": True, "sonar_vis": "path",
                                    "acoustic_tau_scale": ACOUSTIC_TAU_SCALE_DEFAULT}
    assert e0.config_hash != e1.config_hash
    with pytest.raises(ValueError):
        _env(kelp, sonar_vis="ray")


def test_path_tau_numba_equals_numpy_and_reference(kelp):
    tau = np.clip(np.asarray(kelp.transmission, float), 1e-9, 1.0)
    od2 = -np.log(tau)
    od = np.ascontiguousarray(od2.ravel())
    occ = np.ascontiguousarray(kelp.occ, dtype=np.bool_)
    rng = np.random.default_rng(0)
    free = np.argwhere(~kelp.occ)
    n_ref = 0
    for _ in range(400):
        (i0, j0), (i1, j1) = free[rng.integers(len(free), size=2)]
        got = path_tau(od, kelp.occ.shape[1], int(i0), int(j0), int(i1), int(j1))
        assert got == pytest.approx(_path_tau_np(od2, i0, j0, i1, j1), rel=1e-12, abs=1e-15)
        ref = _vis(occ, np.ascontiguousarray(od2), int(i0), int(j0), int(i1), int(j1), 1.0, 1)
        if ref > 0:                                    # reference also applies binary LOS (0 when blocked)
            assert got == pytest.approx(ref, rel=1e-12)
            n_ref += 1
    assert n_ref > 50


def test_camera_path_equals_vis_kernel_with_ray_vis(kelp):
    """Co-located light: path kernel == f0.camera_fov_pd_vis fed the per-target ray transmission from the camera."""
    env = _env(kelp, codes=("LC",), vis_path=True)
    lights = env.lights()
    r = 0
    n = env._cam_fov(r, env.cells, env.heading, env.cam_aim, lights)
    idx, pd = env._idx[:n].copy(), env._pd[:n].copy()
    assert n > 0
    i, j = env.cells[r]
    vis = np.ones(env.nx * env.ny)
    for f in idx:
        vis[f] = path_tau(env._od, env.nx, int(i), int(j), int(f // env.nx), int(f % env.nx))
    Kc = env._Kcam
    out_i, out_p = np.zeros_like(env._idx), np.zeros_like(env._pd)
    m = ph.camera_fov_pd_vis(int(i), int(j), (j + .5) * env.h, (i + .5) * env.h, float(env.heading[r]),
                             env.cam_half_fov, env.offsets[:Kc], env.off_ang[:Kc], lights, env.los, env.occ_flat,
                             env.h, env.nx, env.ny, env.medium, env.camp, env.tgt, env.qu, env.qw, env.pd_floor,
                             vis, np.zeros(4), out_i, out_p)
    assert m == n and np.array_equal(out_i[:m], idx)
    assert np.allclose(out_p[:m], pd, rtol=1e-12, atol=1e-15)
    # ray model sees less than the legacy target-cell model on average (kelp between camera and target)
    leg = _env(kelp, codes=("LC",))
    n2 = leg._cam_fov(r, leg.cells, leg.heading, leg.cam_aim, leg.lights())
    assert n2 == n and pd.sum() <= leg._pd[:n2].sum() + 1e-12


def test_separated_light_uses_its_own_path(kelp):
    env = _env(kelp, codes=("C", "L"), vis_path=True)
    acts = env.noop_actions()
    lights_on = np.array(acts, float)
    ls = env.light_state.copy()
    ls[1, 0] = 1.0
    ls[1, 1] = env.heading[1]
    ls[1, 3] = 1.0
    L = env.lights_from(env.cells, env.heading, ls)
    n = env._cam_fov(0, env.cells, env.heading, env.cam_aim, L)
    pd_path = env._pd[:n].copy()
    od_saved = env._od
    env._od = np.zeros_like(od_saved)                     # no kelp anywhere -> legacy no-vis camera
    n0 = env._cam_fov(0, env.cells, env.heading, env.cam_aim, L)
    pd_clear = env._pd[:n0].copy()
    env._od = od_saved
    nov = _env(kelp, codes=("C", "L"), vis_frac="off")
    n1 = nov._cam_fov(0, nov.cells, nov.heading, nov.cam_aim, L)
    assert n0 == n1 == n
    assert np.allclose(pd_clear, nov._pd[:n1], rtol=1e-12, atol=1e-15)
    assert np.all(pd_path <= pd_clear + 1e-12)


def test_sonar_acoustic_path(kelp):
    base = _env(kelp, codes=("S",), vis_frac="off")
    n0 = base._sonar_fov(0, base.cells, base.heading)
    p0, i0 = base._pd[:n0].copy(), base._idx[:n0].copy()
    for scale in (0.0, 0.3, 1.0):
        env = _env(kelp, codes=("S",), sonar_vis="path", acoustic_tau_scale=scale)
        n = env._sonar_fov(0, env.cells, env.heading)
        assert n == n0 and np.array_equal(env._idx[:n], i0)
        i, j = env.cells[0]
        t = np.array([path_tau(env._od * scale, env.nx, int(i), int(j), int(f // env.nx), int(f % env.nx))
                      for f in i0])
        assert np.allclose(env._pd[:n], p0 * t, rtol=1e-12, atol=1e-15)
        if scale == 0.0:
            assert np.array_equal(env._pd[:n], p0)
    # modality key is read when no kwarg is given
    W = load_domain("water", overrides={"modalities": {"sonar": {"acoustic_tau_scale": 0.1}}})
    e = Env(kelp, TeamSpec.from_codes(["S"], W), W, band="turbid", seed=1, t_max=5.0, sonar_vis="path")
    assert e.acoustic_tau_scale == 0.1
