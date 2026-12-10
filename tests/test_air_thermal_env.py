"""AIRFIX changes 3 + 4: warm-only persistent thermal clutter (CRN-keyed) and the thermal range default."""
import numpy as np
import pytest

from lumen.params import load_domain
from lumen.sim import Env, TeamSpec
from lumen.world import make_scene
from lumen.world.air import make_air_scene

SW = load_domain("swarm")


def _scene(seed=0):
    return make_air_scene("rubble", seed, size_m=30.0, h=1.0, rubble_frac=0.0, clutter_density=3.0,
                          warm_density=3.0, n_targets=1)


def _spin(env, steps=40):
    """Robot 0 turns in place-ish (alternating moves) so the thermal FOV sweeps; returns thermal clutter hits."""
    hits = []
    for t in range(steps):
        a = env.noop_actions()
        a[:, 0] = 1 + (t % 8)
        _, info = env.step(a)
        hits += [d for d in info.detections if d[1] == "thermal" and d[2] == "clutter"]
        if env.done:
            break
    return hits


def test_warm_mode_default_for_air_scenes_and_legacy_otherwise():
    sc = _scene()
    env = Env(sc, TeamSpec.from_codes(["T"], SW), SW, band="smoke", seed=1, t_max=100)
    assert env.thermal_clutter == "warm" and env.clutter_warm.sum() == sc.clutter_warm.sum()
    water_like = make_scene("cave", 0, size_m=30, h=1.0, n_targets=1, clutter_density=2.0)
    env2 = Env(water_like, TeamSpec.from_codes(["T"], SW), SW, band="smoke", seed=1, t_max=100)
    assert env2.thermal_clutter == "legacy" and not env2.hot_like.any()
    assert "air" in env.config and env.config_hash != Env(sc, TeamSpec.from_codes(["T"], SW), SW, band="smoke",
                                                          seed=1, thermal_clutter="legacy").config_hash


def test_only_warm_clutter_gives_thermal_cues():
    sc = _scene()
    env = Env(sc, TeamSpec.from_codes(["T"], SW), SW, band="smoke", seed=2, t_max=200)
    env.hot_like[:] = env.clutter_warm                     # every warm object person-like: many cues
    hits = _spin(env, 80)
    assert len(hits) > 5
    cl = {tuple(c): k for k, c in enumerate(sc.clutter)}
    assert all(sc.clutter_warm[cl[d[3]]] for d in hits)


def test_person_like_flags_persistent_and_crn_keyed():
    sc = _scene()
    a = Env(sc, TeamSpec.from_codes(["T"], SW), SW, band="smoke", seed=5)
    b = Env(sc, TeamSpec.from_codes(["T", "LC"], SW), SW, band="smoke", seed=5)
    assert np.array_equal(a.hot_like, b.hot_like)          # keyed by (seed, object), not by team / draw order
    assert not (a.hot_like & ~a.clutter_warm).any()
    a.reset()
    assert np.array_equal(a.hot_like, b.hot_like)
    c = Env(sc, TeamSpec.from_codes(["T"], SW), SW, band="smoke", seed=6)
    frac = np.mean([Env(sc, TeamSpec.from_codes(["T"], SW), SW, band="smoke", seed=s).hot_like[sc.clutter_warm].mean()
                    for s in range(30)])
    assert abs(frac - SW.modality("thermal")["p_fa_per_clutter"]) < 0.1
    assert c.hot_like.shape == a.hot_like.shape


def test_person_like_object_answers_every_look_others_rarely():
    sc = _scene(1)
    env = Env(sc, TeamSpec.from_codes(["T"], SW), SW, band="smoke", seed=3, t_max=400)
    env.hot_like[:] = False
    k = int(np.flatnonzero(env.clutter_warm)[0])
    env.hot_like[k] = True
    hits = _spin(env, 200)
    obj = [tuple(d[3]) for d in hits]
    n_k = obj.count(tuple(sc.clutter[k]))
    n_other = len(obj) - n_k
    looks_k = 0
    env2 = Env(sc, TeamSpec.from_codes(["T"], SW), SW, band="smoke", seed=3, t_max=400)
    for t in range(200):
        m = env2.pd_map(who=0, modality="thermal").ravel()
        looks_k += m[sc.clutter[k][0] * env2.nx + sc.clutter[k][1]] > 0.5
        a = env2.noop_actions()
        a[:, 0] = 1 + (t % 8)
        env2.step(a)
        if env2.done:
            break
    if looks_k >= 5:
        assert n_k >= 0.5 * looks_k
    assert n_other <= 0.05 * 200 * max(env.clutter_warm.sum() - 1, 1)


def test_thermal_range_default_is_pd_floor_range():
    sc = make_air_scene("rubble", 0, size_m=60.0, h=1.0, rubble_frac=0.0)
    over = {"sim": {"r_cam_max_m": 8.0}}
    d = load_domain("swarm", overrides=over)
    env = Env(sc, TeamSpec.from_codes(["T", "LC"], d), d, band="smoke", seed=0)
    assert env.r_cam == 8.0 and env.r_th > 8.0                    # camera cap no longer truncates thermal
    pd_in = env._thermal_pd_r([env.r_th - 0.5])[0]
    pd_out = env._thermal_pd_r([env.r_th + 0.5])[0]
    diag = np.hypot(env.nx, env.ny) * env.h
    assert pd_in >= env.pd_floor and (pd_out < env.pd_floor or env.r_th >= diag - 1e-9)
    d2 = load_domain("swarm", overrides={"modalities": {"thermal": {"r_max_m": 12.0}}})
    assert Env(sc, TeamSpec.from_codes(["T"], d2), d2, band="smoke", seed=0).r_th == 12.0
