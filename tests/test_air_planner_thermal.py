"""AIRFIX change 1: planner thermal support (kind T search, thermal profile, multi-source contact tracker)."""
import math

import numpy as np
import pytest

from lumen.params import load_domain
from lumen.planners import ARMS, make_policy
from lumen.planners.base import ContactTracker, MultiCueTracker
from lumen.sim import Env, TeamSpec
from lumen.world import make_scene
from lumen.world.air import make_air_scene

SW = load_domain("swarm")
W = load_domain("water")


def _swarm_env(codes, seed=0, t_max=80, band="smoke"):
    sc = make_air_scene("rubble", seed, size_m=30.0, h=1.0, rubble_frac=0.1, n_targets=2, warm_density=1.0)
    return Env(sc, TeamSpec.from_codes(codes, SW), SW, band=band, seed=seed, t_max=t_max)


def test_thermal_robot_searches_and_cues_reach_tracker():
    env = _swarm_env(["T", "LC"], seed=1, t_max=120)
    pol = make_policy("headlamp_frontier", {}, 1)
    pol.reset(env)
    assert pol.kind == ["T", "LC"] and pol.mode[0] == "search"
    assert isinstance(pol.tracker, MultiCueTracker) and pol.tkern is not None
    moved = 0
    while not env.done:
        prev = env.cells[0].copy()
        env.step(pol.act(env))
        moved += int(np.any(env.cells[0] != prev))
    assert moved > 0.3 * env.t
    th = [c for c in env.cues if c["source"] == "thermal"]
    assert th and pol.tracker.n_made >= 1


def test_multicue_reduces_to_contacttracker_for_sonar_only():
    sc = make_scene("wreck_field", 3, n_targets=2, clutter_density=0.5, domain=W)
    env = Env(sc, TeamSpec.from_codes(["LC", "S"], W), W, band="turbid", seed=3, t_max=60)
    a, b = ContactTracker(env), MultiCueTracker(env)
    pol = make_policy("headlamp_frontier", {}, 3)
    pol.reset(env)
    while not env.done:
        env.step(pol.act(env))
        son = env.pd_map(modality="sonar").ravel()
        cam = env.pd_map().ravel()
        a.update(env, cam, son)
        b.update(env, cam, son, None)
    assert len(a.contacts) == len(b.contacts) and len(a.contacts) > 0
    for ca, cb in zip(a.contacts, b.contacts):
        assert a.p_target(env, ca) == pytest.approx(b.p_target(env, cb), rel=1e-9, abs=1e-12)
        assert ca["sllr"] == pytest.approx(cb["sllr"], rel=1e-9, abs=1e-9)
        assert ca["state"] == cb["state"]


def test_person_like_contact_saturates_without_camera():
    env = _swarm_env(["T"], seed=2)
    tr = MultiCueTracker(env)
    c = tr._new_contact(env, 5.0, 5.0)
    tr.contacts.append(c)
    th = np.zeros(env.ny * env.nx)
    th[tr.cell(c)] = 0.9
    for t in range(40):                     # hit by thermal on every look
        env.cues.append({"pos": (5.0, 5.0), "cov": 0.01, "source": "thermal", "t": t, "robot": 0})
        tr.update(env, None, None, th)
    d = tr.src["thermal"]
    bound = tr.K / (tr.K + d["q"] * d["n"])
    assert tr.p_target(env, tr.contacts[0]) <= bound + 1e-6
    assert tr.p_target(env, tr.contacts[0]) > 0.5 * bound
    cam = np.zeros_like(th)
    cam[tr.cell(c)] = 0.9
    p0 = tr.p_target(env, tr.contacts[0])
    for _ in range(3):                      # failed camera looks: the contact is probably clutter
        tr.update(env, cam, None, th)
    assert tr.p_target(env, tr.contacts[0]) < p0


@pytest.mark.parametrize("arm", ["headlamp_frontier", "cue_index", "mcm_two_phase", "joint_rh", "free_roles",
                                 "oracle"])
def test_arms_run_deterministic_with_thermal_team(arm):
    def run():
        env = _swarm_env(["T", "TC", "L"], seed=4, t_max=30)
        pol = make_policy(arm, {}, 4)
        pol.reset(env)
        acts = []
        while not env.done:
            a = pol.act(env)
            acts.append(a.copy())
            env.step(a)
        return env, np.nan_to_num(np.array(acts), nan=-9)
    e1, a1 = run()
    e2, a2 = run()
    assert np.array_equal(a1, a2) and e1.t == e2.t
