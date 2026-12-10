"""S-VOI graded identity-evidence model (lumen/sim/obs_identity.py) and its env hook (OP-76 / D0141)."""
import hashlib
import json
import math

import numpy as np
import pytest

from lumen.sim import obs_identity as oi

# ---- pure functions -------------------------------------------------------------------------------------------


def test_cycles_and_ttpf_reference_points():
    assert oi.johnson_cycles(1.0, 100.0, 200.0) == pytest.approx(1.0)
    # at N = N50 and V = V50 the transfer functions give exactly 0.5
    assert oi.ttpf_johnson(6.4, 6.4) == pytest.approx(0.5)
    assert oi.ttp_prob(13.0, 13.0) == pytest.approx(0.5)
    # beta = 1.51 + 0.24 x at x = 2
    x = 2.0
    b = 1.51 + 0.24 * x
    assert oi.ttp_prob(26.0, 13.0) == pytest.approx(x ** b / (1 + x ** b))
    assert oi.ttp_prob(0.0, 13.0) == 0.0


def test_monotone_in_range_contrast_dwell():
    r = [10, 20, 40, 80, 160]
    d = [oi.camera_dprime(x, 1.0, 2.0) for x in r]
    assert all(a > b for a, b in zip(d, d[1:]))
    c = [oi.camera_dprime(40, x, 2.0) for x in (0.05, 0.2, 1.0)]
    assert c[0] < c[1] < c[2]
    t = [oi.camera_dprime(40, 1.0, x) for x in (0.25, 1.0, 4.0)]
    assert t[0] < t[1] < t[2]
    assert oi.camera_dprime(40, 1.0, 0.0) == 0.0


def test_dprime_conversions():
    assert oi.dprime_from_pid(0.0) == pytest.approx(0.0, abs=1e-9)
    # P_corr = 0.9 -> P_meas 0.95 -> d' = 2 * 1.6449
    assert oi.dprime_from_pid(0.9) == pytest.approx(2 * 1.6448536, rel=1e-5)
    assert oi.dprime_from_auc(0.5) == pytest.approx(0.0, abs=1e-9)
    assert oi.dprime_from_auc(0.984) == pytest.approx(math.sqrt(2) * 2.1444, rel=1e-3)


def test_thermal_smoke_and_netd():
    clear = oi.thermal_dprime(60, 2.0)
    thick = oi.thermal_dprime(60, 2.0, sigma_lwir_per_m=0.1)  # 8 K * e^-6 / 50 mK = 0.40 -> contrast-limited
    assert thick < clear
    assert oi.thermal_contrast(60, sigma_lwir_per_m=0.0) == 1.0


def test_sonar_band_and_scale():
    assert oi.sonar_dprime(20.0) == 0.0 and oi.sonar_dprime(150.0) == 0.0
    assert oi.sonar_dprime(90.0) == pytest.approx(oi.dprime_from_auc(0.984))
    assert oi.sonar_dprime(130.0, seabed="sand_ripples", range_scale="pd_ratio") < oi.sonar_dprime(
        50.0, seabed="sand_ripples", range_scale="pd_ratio")
    assert oi.sonar_dprime(20.0, sas_band=False) > 0


def test_score_llr_is_calibrated():
    """Empirical log-odds of target given the score bin matches the model LLR (prior 1/2)."""
    rng = np.random.default_rng(0)
    d = 1.5
    n = 200_000
    truth = rng.random(n) < 0.5
    s = oi.sample_score(d, truth, rng, n)
    lam = oi.llr(s, d)
    bins = np.linspace(-3, 3, 13)
    idx = np.digitize(lam, bins)
    for b in range(2, 12):
        m = idx == b
        if m.sum() < 2000:
            continue
        p = truth[m].mean()
        assert math.log(p / (1 - p)) == pytest.approx(lam[m].mean(), abs=0.15)


def test_multiview_rho_limits():
    s = np.array([0.7, 0.7, 0.7])
    assert oi.combine_views_llr(s, 2.0, rho=1.0) == pytest.approx(2.0 * 0.7)
    assert oi.combine_views_llr(s, 2.0, rho=0.0) == pytest.approx(2.0 * 2.1)
    z = oi.correlated_view(np.array([1.0]), 1.0, np.array([5.0]))
    assert z[0] == pytest.approx(1.0)


def test_look_dispatch_and_posterior():
    rng = np.random.default_rng(1)
    s, l, d = oi.look("thermal", True, 30.0, rng, t_dwell=2.0)
    assert l == pytest.approx(d * s) and d > 0
    with pytest.raises(ValueError):
        oi.look("radar", True, 30.0, rng)
    assert oi.posterior(0.5, 0.0) == pytest.approx(0.5)


# ---- env hook ---------------------------------------------------------------------------------------------------

# sha256 of the scenario below, computed with env.py at the parent commit (before the hook existed). If an unrelated
# env change legitimately moves it, recompute with identity_model=None on the parent and on the new code together.
GOLDEN = "ebc2b9d14dcad0d99ca333be98c14ba016ff126de5601cb4a2098af0ca4d090b"


def _run(**kw):
    from lumen.params import load_domain
    from lumen.sim import Env, TeamSpec
    from lumen.world import make_scene

    W = load_domain("water")
    sc = make_scene("wreck_field", 3, n_targets=2, clutter_density=1.0, n_wrecks=12)
    env = Env(sc, TeamSpec.from_codes(["S", "LC"], W), W, band="harbour", seed=3, **kw)
    rng = np.random.default_rng(7)
    h = hashlib.sha256()
    for _ in range(80):
        a = env.headlamp_actions()
        a[:, 0] = rng.integers(0, 9, env.N)
        env.step(a)
        h.update(np.ascontiguousarray(env.cells).tobytes())
        h.update(env.belief.tobytes())
        h.update(env.confirmed.tobytes())
        h.update(np.float64(env.t).tobytes())
    base = [{k: v for k, v in c.items() if not k.startswith("id_")} for c in env.cues]
    h.update(json.dumps(base, sort_keys=True).encode())
    return h.hexdigest(), env


def test_default_path_byte_identical():
    dig, env = _run()
    assert dig == GOLDEN
    assert len(env.cues) > 0
    assert not any(k.startswith("id_") for c in env.cues for k in c)
    assert _run(identity_model=None)[0] == GOLDEN


def test_hook_on_adds_scores_without_changing_trajectory():
    dig, env = _run(identity_model={"sonar": {"sas_band": False}})
    assert dig == GOLDEN
    assert all("id_llr" in c and c["id_llr"] == pytest.approx(c["id_dprime"] * c["id_score"]) for c in env.cues)
