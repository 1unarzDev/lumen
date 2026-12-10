"""AIRFIX changes 5 + 6 (Env / planner level): canopy partial occlusion in 2-D and the drone altitude mode."""
import math

import numpy as np
import pytest

from lumen.params import load_domain
from lumen.photometry import f0 as ph
from lumen.planners import make_policy
from lumen.sim import Env, TeamSpec
from lumen.world.air import make_air_scene

DR = load_domain("drone")
SW = load_domain("swarm")


@pytest.fixture(scope="module")
def canopy():
    return make_air_scene("canopy_forest", 1, canopy_cover=0.6, size_m=60.0, tau_occ=0.03)


def _pose(env, r, i, j, hd=0.0):
    env.cells[r] = (i, j)
    env.heading[r] = hd


def _center_free(sc):
    free = np.argwhere(~sc.occ)
    c = np.array(sc.occ.shape) // 2
    return tuple(free[np.argmin(((free - c) ** 2).sum(1))])


def test_vis_auto_on_canopy_off_elsewhere(canopy):
    env = Env(canopy, TeamSpec.from_codes(["LC"], DR), DR, band="dark", seed=0)
    assert env.vis_mode == 1
    sw = make_air_scene("rubble", 0, size_m=30.0, h=1.0)
    assert Env(sw, TeamSpec.from_codes(["LC"], SW), SW, band="smoke", seed=0).vis_mode == 0
    assert Env(canopy, TeamSpec.from_codes(["LC"], DR), DR, band="dark", seed=0, vis_frac="off").vis_mode == 0


@pytest.mark.parametrize("band", ["dark", "fog"])
def test_vis_reduces_pd_and_ones_is_identity(canopy, band):
    codes = ["LC", "T", "L"]
    i, j = _center_free(canopy)
    out = {}
    for vf in ("auto", "off", "ones"):
        arr = {"ones": np.ones(canopy.occ.shape), "auto": np.full(canopy.occ.shape, 0.3)}.get(vf, "off")
        env = Env(canopy, TeamSpec.from_codes(codes, DR), DR, band=band, seed=0, vis_frac=arr)
        for r in range(3):
            _pose(env, r, i, j, 0.0)
        a = env.headlamp_actions()
        out[vf] = (env.pd_map(actions=a), env.pd_map(modality="thermal", actions=a))
    for k in range(2):
        assert np.array_equal(out["ones"][k], out["off"][k])
        assert np.all(out["auto"][k] <= out["off"][k] + 1e-15)
        assert (out["auto"][k] < out["off"][k] - 1e-6).any() or k == 0   # camera: N_px >> N_cap close up (no effect)


def test_vis_env_kernel_matches_numpy_reference(canopy):
    env = Env(canopy, TeamSpec.from_codes(["LC", "L"], DR), DR, band="fog", seed=0)
    i, j = _center_free(canopy)
    _pose(env, 0, i, j, 0.0)
    _pose(env, 1, i + 3, j + 1, 0.3)
    a = env.headlamp_actions()
    a[1, 2] = -0.4
    env._apply_light_actions(env.light_state, env.cam_aim, a)
    lights = env.lights()
    idx, pd = env.camera_glimpse(0, env.cells, env.heading, env.cam_aim, lights)
    assert len(idx) > 20
    xy = np.stack([(idx % env.nx + 0.5) * env.h, (idx // env.nx + 0.5) * env.h], 1)
    v = env.vis_tau[idx]
    vl = np.stack([np.where(lights[l, ph.LCELL] == i * env.nx + j, 1.0, v) for l in range(len(lights))], 1)
    ref = ph.camera_pd_ref(((j + 0.5) * env.h, (i + 0.5) * env.h), xy, lights, env.medium, env.camp, env.tgt,
                           grid=env.grid, cells_idx=idx, pd_floor=env.pd_floor, vis_cam=v, vis_light=vl)
    np.testing.assert_allclose(pd, ref.pd, rtol=1e-8, atol=1e-10)


def test_belief_update_uses_visible_fraction(canopy):
    i, j = _center_free(canopy)
    bs = {}
    for vf in ("auto", "off"):
        env = Env(canopy, TeamSpec.from_codes(["LC", "T"], DR), DR, band="dark", seed=0, vis_frac=vf, t_max=10)
        _pose(env, 0, i, j)
        _pose(env, 1, i, j)
        env.step(env.headlamp_actions())
        bs[vf] = env.b.copy()
    assert np.all(bs["auto"] >= bs["off"] - 1e-15) and (bs["auto"] > bs["off"] + 1e-9).any()


# ---------------------------------------------------------------------------------------------------- altitude
def test_altitude_state_climb_energy_and_fly_grid(canopy):
    env = Env(canopy, TeamSpec.from_codes(["LC", "T"], DR), DR, band="dark", seed=0, altitude=30.0, t_max=50)
    assert env.altitude_mode and env.vis_mode == 2 and env.alt_min == 25.0 and env.alt_levels == (25.0, 30.0, 50.0)
    assert env.n_action_cols == 8 and not env.grid.occ[1:-1, 1:-1].any()
    assert env.scene_grid is canopy.grid
    a = env.noop_actions()
    a[:, 6] = 50.0
    _, i0 = env.step(env.noop_actions())
    _, i1 = env.step(a)
    assert np.allclose(env.alt, 33.0)
    assert np.all(i1.energy - i0.energy > env.mass_kg * 9.81 * 3.0 / 0.6 - 1e-6)
    for _ in range(8):
        env.step(env.noop_actions())
    assert np.allclose(env.alt, 50.0)
    a[:, 6] = 5.0                                    # below the canopy clearance: clamped to alt_min
    for _ in range(12):
        env.step(a)
    assert np.allclose(env.alt, 25.0)
    occ_cells = np.argwhere(canopy.occ[1:-1, 1:-1]) + 1     # drones can hover over scene occluders
    assert len(occ_cells)
    env.cells[0] = occ_cells[0]
    env.step(env.noop_actions())
    assert tuple(env.cells[0]) == tuple(occ_cells[0])


def test_altitude_footprint_and_3d_model(canopy):
    i, j = _center_free(canopy)
    for H in (30.0, 50.0):
        env = Env(canopy, TeamSpec.from_codes(["LC", "T"], DR), DR, band="dark", seed=0, altitude=H,
                  vis_frac="off")
        _pose(env, 0, i, j)
        _pose(env, 1, i, j)
        a = env.headlamp_actions()
        m = env.pd_map(who=0, actions=a).ravel()
        ii, jj = np.divmod(np.flatnonzero(m > 0), env.nx)
        d = np.hypot(ii - i, jj - j) * env.h
        assert d.max() <= H * math.tan(math.radians(30.0)) + 1e-9
        assert d.max() > 0.8 * H * math.tan(math.radians(30.0))
        env._apply_light_actions(env.light_state, env.cam_aim, a)
        lights = env.lights()
        assert lights.shape == (1, ph.NL3COL) and lights[0, ph.L3Z] == H and lights[0, ph.L3AZ] == -1.0
        cells = np.flatnonzero(m > 0)[:40]
        xy = np.stack([(cells % env.nx + 0.5) * env.h, (cells // env.nx + 0.5) * env.h], 1)
        ref = ph.camera_pd_3d(((j + 0.5) * env.h, (i + 0.5) * env.h, H), xy, lights, env.medium, env.camp, env.tgt,
                              pd_floor=env.pd_floor).pd
        np.testing.assert_allclose(m[cells], ref, rtol=1e-12)
        t = env.pd_map(modality="thermal", actions=a).ravel()
        tt = np.flatnonzero(t > 0)
        dt_ = np.hypot(*(np.divmod(tt, env.nx) - np.array([[i], [j]]))) * env.h
        assert dt_.max() <= H * math.tan(math.radians(28.5)) + 1e-9


def test_altitude_slant_canopy_reduces_pd(canopy):
    i, j = _center_free(canopy)
    res = {}
    for vf in ("auto", "off"):
        env = Env(canopy, TeamSpec.from_codes(["LC", "T"], DR), DR, band="dark", seed=0, altitude=30.0, vis_frac=vf)
        _pose(env, 0, i, j)
        _pose(env, 1, i, j)
        a = env.headlamp_actions()
        res[vf] = (env.pd_map(who=0, actions=a), env.pd_map(modality="thermal", actions=a))
    for k in range(2):
        assert np.all(res["auto"][k] <= res["off"][k] + 1e-15) and (res["auto"][k] < res["off"][k] - 1e-6).any()


def test_altitude_planners_default_fixed_free_alt_moves():
    sc = make_air_scene("canopy_forest", 2, canopy_cover=0.3, size_m=80.0)
    def run(arm, band="light_fog"):
        env = Env(sc, TeamSpec.from_codes(["T", "LC", "L"], DR), DR, band=band, seed=2, altitude=30.0, t_max=60)
        pol = make_policy(arm, {"alt_m": 30.0}, 2)
        pol.reset(env)
        alts, acts = [], []
        while not env.done:
            a = pol.act(env)
            assert a.shape == (3, 8)
            acts.append(np.nan_to_num(a, nan=-9))
            env.step(a)
            alts.append(env.alt.copy())
        return np.array(alts), np.array(acts), pol
    al, ac, _ = run("headlamp_frontier")
    assert np.all(al == 30.0)
    al2, ac2, _ = run("headlamp_frontier")
    assert np.array_equal(ac, ac2)
    for arm in ("free_alt", "cue_index", "joint_rh"):
        run(arm)
    alf, _, pol = run("free_alt", band="dark")
    assert pol.n_opp.get("alt", 0) > 0
