"""F0 environment: darkness, coupling via pd_map, clone, seeds/config hash, K14, energy, motion (f0_spec §3-§8)."""
import math

import numpy as np
import pytest

from lumen.params import load_domain
from lumen.photometry import f0 as ph
from lumen.sim import Env, TeamSpec
from lumen.world import make_scene

W = load_domain("water")


def _env(codes, band="dark", gen="wreck_field", seed=0, **kw):
    sc = make_scene(gen, seed, n_targets=2, clutter_density=1.0, **kw)
    return Env(sc, TeamSpec.from_codes(codes, W), W, band=band, seed=seed)


def _random_actions(env, rng, light=True):
    a = env.headlamp_actions() if light else env.noop_actions()
    a[:, 0] = rng.integers(0, 9, env.N)
    return a


@pytest.mark.parametrize("band", ["dark", "turbid"])
def test_no_detection_lights_off(band):
    """No ambient light and lights off: P_d = 0 everywhere and no camera confirm/reject ever happens."""
    env = _env(["LC", "C", "C"], band=band)
    assert np.all(env.pd_map() == 0.0)
    rng = np.random.default_rng(0)
    for _ in range(300):
        _, info = env.step(_random_actions(env, rng, light=False))
        assert not info.confirms and not info.rejects
    assert np.allclose(env.belief.ravel(), np.clip(env.scene.prior.ravel() * 2, 0, 0.999))


def test_unlit_cells_have_zero_pd_in_env():
    env = _env(["LC", "C"], band="dark", gen="rooms", room_m=8.0)
    a = env.headlamp_actions()
    env.step(a)
    pd = env.pd_map().ravel()
    L = env.lights()
    lit = np.zeros(env.grid.ncell, bool)
    for l in L:
        lit |= env.grid.los_row(int(l[ph.LCELL]))
    assert np.all(pd[~lit] == 0.0)
    assert pd[lit].max() > 0


def test_pd_map_hypothetical_enabling_move():
    """A light robot's hypothetical action changes the camera robot's P_d map; env is not mutated; the hypothetical
    map equals the map after actually executing the action."""
    sc = make_scene("open", 0, n_targets=1)
    team = TeamSpec.from_codes(["C", "L"], W)
    env = Env(sc, team, W, band="turbid", seed=0)
    env.cells[:] = [[20, 15], [20, 14]]
    env.heading[:] = 0.0
    base = env.pd_map(who=0)
    assert np.all(base == 0)
    hyp = env.noop_actions()
    hyp[1, 0] = 1                   # light robot moves east
    hyp[1, 1:5] = [1, 0.0, 1, 1.0]  # light on, aimed east, beam 1, full power
    snap = (env.cells.copy(), env.heading.copy(), env.b.copy(), env.rng.bit_generator.state, env.t)
    m = env.pd_map(who=0, actions=hyp)
    assert m.max() > 0.1
    assert np.array_equal(snap[0], env.cells) and np.array_equal(snap[2], env.b)
    assert snap[3] == env.rng.bit_generator.state and snap[4] == env.t
    assert np.all(env.pd_map(who=0) == 0)
    # the light robot alone (no camera) contributes nothing to its own camera map
    assert np.all(env.pd_map(who=1, actions=hyp) == 0)
    env.step(hyp)
    np.testing.assert_allclose(env.pd_map(who=0), m)
    # explicit hypothetical poses: moving the light far away removes the coupling
    far = env.cells.copy()
    far[1] = [3, 3]
    assert env.pd_map(who=0, cells=far)[20, 18:].max() < m[20, 18:].max()


def test_team_pd_map_combines():
    env = _env(["LC", "LC"], band="dark", gen="open")
    env.cells[:] = [[10, 10], [30, 30]]
    env.step(env.headlamp_actions())
    p0, p1, pt = env.pd_map(who=0), env.pd_map(who=1), env.pd_map()
    np.testing.assert_allclose(pt, 1 - (1 - p0) * (1 - p1))


def test_clone_is_independent_and_reproducible():
    env = _env(["LC", "L", "S", "C"], band="turbid")
    rng = np.random.default_rng(3)
    for _ in range(20):
        env.step(_random_actions(env, rng))
    c = env.clone()
    acts = [_random_actions(env, rng) for _ in range(40)]
    snap = (env.cells.copy(), env.b.copy(), env.energy.copy(), env.t, len(env.cues))
    for a in acts:
        if not c.done:
            c.step(a)
    assert np.array_equal(snap[0], env.cells) and np.array_equal(snap[1], env.b) and snap[3] == env.t
    assert len(env.cues) == snap[4]
    c2 = env.clone()
    for a in acts:
        if not env.done:
            env.step(a)
        if not c2.done:
            c2.step(a)
    assert np.array_equal(env.cells, c2.cells) and np.array_equal(env.b, c2.b) and len(env.cues) == len(c2.cues)


def test_seed_reproducibility_and_config_hash():
    def run(seed, band="turbid"):
        env = _env(["LC", "S", "L"], band=band, seed=0)
        env.seed = seed
        env.reset()
        rng = np.random.default_rng(11)
        log = []
        for _ in range(150):
            if env.done:
                break
            _, info = env.step(_random_actions(env, rng))
            log.append((tuple(info.confirms), len(info.cues)))
        return log, env.b.copy(), env.config_hash
    a, ba, ha = run(1)
    b, bb, hb = run(1)
    assert a == b and np.array_equal(ba, bb) and ha == hb
    c, _, _ = run(2)
    assert c != a
    _, _, hd = run(1, band="dark")
    assert hd != ha and len(ha) == 12


def test_K14_sonar_independent_of_turbidity_camera_falls():
    from lumen.photometry import headlamp_range
    maps = []
    for band in ["dark", "turbid", "harbour"]:
        env = _env(["S", "LC"], band=band, gen="wreck_field")
        maps.append(env.pd_map(who=0, modality="sonar"))
    assert maps[0].max() > 0.5
    assert np.array_equal(maps[0], maps[1]) and np.array_equal(maps[0], maps[2])
    bands = sorted([b for b in W.data["medium_bands"]], key=lambda b: W.medium(b)["sigma"])
    r = [headlamp_range(W, b, "dark") for b in bands]
    assert all(x > y for x, y in zip(r, r[1:])), list(zip(bands, r))


def test_sonar_acoustic_shadow_and_cues():
    env = _env(["S"], band="harbour", gen="wreck_field", n_wrecks=12)
    vis = set(env.visible_cells(0, "sonar"))
    m = env.pd_map(who=0, modality="sonar").ravel()
    assert all(m[f] == 0 for f in range(env.grid.ncell) if f not in vis)
    i, j = env.cells[0]
    row = env.grid.los_row(i * env.nx + j)
    assert np.all(m[~row] == 0)
    rng = np.random.default_rng(0)
    for _ in range(300):
        _, info = env.step(_random_actions(env, rng))
        for c in info.cues:
            assert c["source"] == "sonar" and c["cov"] > 0
    assert len(env.cues) > 0 and not env.confirmed.any()  # sonar cues never confirm


def test_camera_confirms_and_episode_terminates():
    sc = make_scene("open", 4, n_targets=1, clutter_density=0.0)
    env = Env(sc, TeamSpec.from_codes(["LC"], W), W, band="dark", seed=0)
    ti, tj = sc.targets[0]
    env.cells[0] = [ti, max(1, tj - 4)]
    a = env.headlamp_actions()
    a[0, 5] = 0.0  # camera east (toward target)
    a[0, 2] = 0.0
    for _ in range(20):
        _, info = env.step(a)
        if env.done:
            break
    assert env.done and math.isfinite(env.ttf) and env.belief[ti, tj] == 0.0


def test_energy_accounting():
    env = _env(["LC", "B"], band="dark", gen="open")
    a = env.headlamp_actions(power_frac=0.5)
    a[:, 0] = 0
    _, info = env.step(a)
    li = W.modality("light")
    p = W.platform
    cam_pw = W.modality("camera")["power_w"] + p.get("nav_sensing", {}).get("power_w", 0)
    exp0 = p["hotel_w"] + cam_pw + li["flux_lm_max"] * 0.5 / li["eta_lm_per_w"]
    exp1 = p["hotel_w"] + p.get("nav_sensing", {}).get("power_w", 0)
    np.testing.assert_allclose(info.energy, [exp0, exp1])
    assert TeamSpec.from_codes(["LC"], W).cost_usd > TeamSpec.from_codes(["B"], W).cost_usd


def test_motion_walls_and_speed():
    occ_env = _env(["B"], band="dark", gen="open")
    env = occ_env
    sp = env.speed[0]
    env.cells[0] = [20, 20]
    a = env.noop_actions()
    a[0, 0] = 1  # east
    n = 12
    for _ in range(n):
        env.step(a)
    assert env.cells[0, 1] - 20 == int(math.floor(sp * n / env.h + 1e-9))
    env.cells[0] = [20, 38]  # next to the east border wall
    for _ in range(5):
        env.step(a)
    assert env.cells[0, 1] == 38
    # no corner cutting
    env2 = _env(["B"], band="dark", gen="open")
    env2.grid.occ[10, 11] = True  # temporary obstacle
    env2.cells[0] = [10, 10]
    b = env2.noop_actions()
    b[0, 0] = 2  # NE in (i, j): di=+1, dj=+1, blocked by occ[10, 11]
    for _ in range(4):
        env2.step(b)
    env2.grid.occ[10, 11] = False
    assert tuple(env2.cells[0]) == (10, 10)


def test_thermal_cues_drone_domain():
    D = load_domain("drone")
    sc = make_scene("cave", 0, size_m=40, h=1.0, n_targets=2, clutter_density=2.0)
    env = Env(sc, TeamSpec.from_codes(["T", "LC"], D), D, band="smoke", seed=0)
    m = env.pd_map(who=0, modality="thermal")
    assert m.max() > 0.5
    env2 = Env(sc, TeamSpec.from_codes(["T", "LC"], D), D, band="thick_fog" if "thick_fog" in D.data["medium_bands"]
               else "fog", seed=0)
    assert env2.pd_map(who=0, modality="thermal").sum() <= m.sum()
