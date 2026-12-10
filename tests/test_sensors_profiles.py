"""GEN-SENSORS: sensor profiles (lumen.sensors.profiles), the flag-gated side-scan kernel (Env sonar_geometry), the
thermal_range per-band dT fix and the cue_route thermal-team crash fix."""
import math

import numpy as np
import pytest

from lumen.params import load_domain
from lumen.photometry.calib import thermal_range
from lumen.sensors.profiles import PROFILES, SOURCES, apply_profile, profile_env_kw, profile_overrides
from lumen.sim import Env, TeamSpec
from lumen.world import make_scene


def _water_env(codes, domain=None, seed=3, band="turbid", t_max=60.0, size=30.0, **kw):
    W = domain or load_domain("water")
    sc = make_scene("wreck_field", seed, size_m=size, n_targets=2, clutter_density=0.5, domain=load_domain("water"))
    return Env(sc, TeamSpec.from_codes(codes, W), W, band=band, seed=seed, t_max=t_max, **kw)


def _fingerprint(env, arm="headlamp_frontier", seed=3):
    from lumen.planners import make_policy
    pol = make_policy(arm, {}, seed)
    pol.reset(env)
    acts = []
    while not env.done:
        a = pol.act(env)
        acts.append(np.asarray(a, float).copy())
        env.step(a)
    cues = [(c["pos"][0], c["pos"][1], c["cov"], c["t"], c["robot"]) for c in env.cues]
    return (env.config_hash, float(env.t), env.confirmed.tolist(), np.nan_to_num(np.array(acts)).tobytes(),
            env.b.tobytes(), repr(cues), env.energy.tobytes())


# ---- profiles as data ----------------------------------------------------------------------------------------
def test_every_profile_is_sourced():
    for n, pr in PROFILES.items():
        keys = [k for k in SOURCES if k == n or k.startswith(n + ".") or k.startswith(pr["kind"] + ".")]
        assert keys, n
        assert all(SOURCES[k].strip() for k in keys)


def test_default_profiles_are_identity():
    W, S = load_domain("water"), load_domain("swarm")
    assert profile_overrides("fls_oculus_lf", W) == {}
    assert apply_profile(W, "fls_oculus_lf").config_hash() == W.config_hash()
    assert apply_profile(S, "thermal_lepton35").config_hash() == S.config_hash()
    assert apply_profile(W, None) is W


def test_profile_domain_and_slot_checks():
    with pytest.raises(ValueError):
        apply_profile(load_domain("water"), "thermal_boson640")      # no thermal underwater
    with pytest.raises(ValueError):
        apply_profile(load_domain("water"), ["scan_r10", "fls_gemini720"])   # one sonar slot
    with pytest.raises(KeyError):
        apply_profile(load_domain("water"), "nope")


def test_scan_profile_matches_mve0_scan_lo_conversion():
    """scan_r20 = the SONARSWEEP nominal Ping360 (mve0.cell_domain, S_lo, fa_per_rev): same Env-read numbers."""
    from lumen.experiments import mve0
    cell = dict(domain="water", panel="1 S_lo + 2 LC", band="murky", fa_per_rev=True, contrast_th=0.36)
    ref = mve0.cell_domain(cell).modality("sonar")
    got = apply_profile(load_domain("water"), "scan_r20").modality("sonar")
    for k in ("fov_deg", "r_max_m", "pd_max", "pd_r50_m", "pd_slope", "p_fa_per_clutter",
              "p_fa_background_per_100m2_scan", "pos_err_frac", "clutter_fa_rare_per_step", "power_w"):
        assert got[k] == pytest.approx(ref[k], rel=1e-12, abs=1e-15), k
    r10 = apply_profile(load_domain("water"), "scan_r10").modality("sonar")
    assert r10["pd_r50_m"] == 10.0 and r10["pd_slope"] == 2.5


def test_radar_profile_low_resolution():
    so = apply_profile(load_domain("swarm"), "radar_iwr6843aop").modality("sonar")
    assert so["pos_err_frac"] == pytest.approx(2 * math.tan(math.radians(14.5)) / math.sqrt(12), abs=2e-3)
    assert so["fov_deg"] == 120.0


# ---- Env flag: default off, bit-identical ------------------------------------------------------------------
@pytest.mark.parametrize("codes", [["LC", "S", "C"], ["LC", "LC"]])
def test_sonar_geometry_auto_is_identity_for_non_sidescan(codes):
    a = _fingerprint(_water_env(codes))
    b = _fingerprint(_water_env(codes, sonar_geometry="sector"))
    c = _fingerprint(_water_env(codes, sonar_geometry="auto"))
    assert a == b == c


def test_sonar_geometry_rejects_bad_value():
    with pytest.raises(ValueError):
        _water_env(["S"], sonar_geometry="fan")


def test_sidescan_profile_without_flag_is_legacy_sector():
    d = apply_profile(load_domain("water"), "sidescan_omniscan")
    env = _water_env(["S"], domain=d)
    assert not env._sidescan and "sensors" not in env.config


# ---- side-scan kernel --------------------------------------------------------------------------------------
def test_sidescan_kernel_geometry():
    d = apply_profile(load_domain("water"), "sidescan_omniscan")
    env = _water_env(["S"], domain=d, size=60.0, **profile_env_kw("sidescan_omniscan"))
    assert env._sidescan and env.config["sensors"]["sonar_geometry"] == "sidescan"
    gap = env._ss_gap
    assert gap == pytest.approx(3.0)
    r = 0
    hd = env.heading.copy()
    for ang in (0.0, math.pi / 2, math.pi / 4, 2.0):
        hd[r] = ang
        n = env._sonar_fov(r, env.cells, hd)
        assert n > 0
        i0, j0 = env.cells[r]
        idx = env._idx[:n]
        di = (idx // env.nx - i0) * env.h
        dj = (idx % env.nx - j0) * env.h
        along = dj * math.cos(ang) + di * math.sin(ang)
        cross = -dj * math.sin(ang) + di * math.cos(ang)
        assert np.all(np.abs(along) <= 0.5 * env.h * (abs(math.cos(ang)) + abs(math.sin(ang))) + 1e-9)
        assert np.all(np.abs(cross) >= gap - 1e-9)
        assert (cross > 0).any() or (cross < 0).any()
        rr = np.hypot(di, dj)
        assert np.allclose(env._pd[:n], 0.771126 / (1 + np.exp((rr - 35.0) / 8.0)), atol=1e-5)
    assert env._sonar_fov(r, env.cells, hd, moving=False) == 0


def test_sidescan_needs_motion_in_step():
    d = apply_profile(load_domain("water"), "sidescan_omniscan")
    env = _water_env(["S"], domain=d, size=40.0, **profile_env_kw("sidescan_omniscan"))
    b0 = env.b.copy()
    env.step(env.noop_actions())               # no motion -> no side-scan look, belief untouched
    assert np.array_equal(env.b, b0) and not env.cues


# ---- thermal_range per-band dT -----------------------------------------------------------------------------
def test_thermal_range_uses_band_contrast_like_env():
    from lumen.world.air import make_air_scene
    S = load_domain("swarm")
    sc = make_air_scene("building_floor", 0, size_m=20.0, h=0.5, room_m=19.0)
    for band in ("smoke", "dense_smoke", "very_dense_smoke"):
        env = Env(sc, TeamSpec.from_codes(["T"], S), S, band=band, seed=0, t_max=5.0)
        r50 = thermal_range(S, band, r_hi=100.0, n=20000)
        assert float(env._thermal_pd_r(np.array([r50 - 0.05]))[0]) >= 0.5 - 1e-6
        assert float(env._thermal_pd_r(np.array([r50 + 0.05]))[0]) < 0.5
    th = S.modality("thermal")
    assert th["dT_K_by_band"]["very_dense_smoke"] != th["dT_K"]
    assert thermal_range(S, "very_dense_smoke") < 30.0          # dT 3 K (was computed with 10 K -> 33.2 m)


# ---- cue_route with a thermal team (AIRWAVE crash) ---------------------------------------------------------
def _air_episode(arm_cls_or_name, seed, t_max=150.0):
    from lumen.experiments import wave3air as w
    from lumen.planners import make_policy
    from lumen.world.air import make_air_scene
    S = load_domain("swarm")
    sc = make_air_scene("building_floor", seed, size_m=20.0, h=0.5, room_m=8.0)
    env = Env(sc, TeamSpec.from_codes(["T", "LC"], S), S, band="smoke", seed=seed, t_max=t_max)
    p = w.arm_params("cue_route")
    pol = make_policy(arm_cls_or_name, p, seed) if isinstance(arm_cls_or_name, str) else arm_cls_or_name(p, seed)
    pol.reset(env)
    acts = []
    while not env.done:
        a = pol.act(env)
        acts.append(np.nan_to_num(np.asarray(a, float)).copy())
        env.step(a)
    return pol, (float(env.t), env.confirmed.tolist(), np.array(acts).tobytes(), len(env.cues))


def test_cue_route_runs_with_thermal_team_and_matches_workaround():
    from lumen.experiments.wave3air import _cue_route_mc
    from lumen.planners.base import MultiCueTracker
    pol, a = _air_episode("cue_route", 1)
    assert isinstance(pol.tracker, MultiCueTracker)
    _, b = _air_episode(_cue_route_mc(), 1)
    assert a == b


def test_multicuetracker_p_eff_is_point_pd():
    from lumen.planners.base import MultiCueTracker
    pol, _ = _air_episode("cue_route", 1, t_max=40.0)
    tr = pol.tracker
    c = {"x": 1.3, "y": 2.2}
    pdm = np.arange(400 * 400, dtype=float) / (400 * 400)
    assert MultiCueTracker.p_eff(tr, None, c, pdm) == pdm[tr.cell(c)]
