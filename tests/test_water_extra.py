"""GEN-WATERENV: held-out water families (lumen.world.water_extra). Small maps, dev seeds >= 20000."""

import numpy as np
import pytest

from lumen.theory.t11_occlusion import local_hiddenness_index
from lumen.theory.t12b import los_prob
from lumen.world.scene import Scene
from lumen.world.water_extra import (WATER_EXTRA_FAMILIES, WATER_LEVELS_KW, fit_los_law, los_curve,
                                     make_water_scene, sensor_occlusion_index)

SEED = 20000


@pytest.mark.parametrize("gen", WATER_EXTRA_FAMILIES)
def test_seeded_valid_scene(gen):
    a = make_water_scene(gen, SEED, size_m=30.0, level="L2")
    b = make_water_scene(gen, SEED, size_m=30.0, level="L2")
    c = make_water_scene(gen, SEED + 1, size_m=30.0, level="L2")
    assert isinstance(a, Scene)
    assert np.array_equal(a.occ, b.occ) and np.array_equal(a.targets, b.targets)
    assert np.array_equal(a.clutter, b.clutter) and a.occlusion_index == b.occlusion_index
    assert not np.array_equal(a.occ, c.occ)
    assert abs(a.prior.sum() - 1) < 1e-12 and np.all(a.prior[a.occ] == 0)
    for arr in (a.targets, a.clutter, a.start):
        assert not a.occ[arr[:, 0], arr[:, 1]].any()
    assert len(a.clutter_kind) == len(a.clutter) > 0
    assert a.transmission.shape == a.occ.shape and np.all(a.transmission[a.occ] == 0)
    assert np.all((a.transmission >= 0) & (a.transmission <= 1))
    assert a.kept_frac > 0.8
    assert a.region.shape == a.occ.shape


@pytest.mark.parametrize("gen", WATER_EXTRA_FAMILIES)
def test_levels_and_scale(gen):
    for L in WATER_LEVELS_KW[gen]:
        sc = make_water_scene(gen, SEED, size_m=40.0, level=L)
        assert sc.kept_frac > 0.75, (gen, L, sc.kept_frac)
    s80 = make_water_scene(gen, SEED, size_m=80.0, level="L2")
    assert s80.occ.shape == (80, 80) and s80.kept_frac > 0.75


def test_kelp_partial_only():
    k0 = make_water_scene("kelp_forest", SEED, size_m=30.0, level="L0")
    k3 = make_water_scene("kelp_forest", SEED, size_m=30.0, level="L3")
    assert np.all(k0.transmission[~k0.occ] == 1.0)
    t = k3.transmission[~k3.occ]
    assert (t < 1).mean() > 0.3 and t.min() > 0.2
    assert k3.canopy_tau is k3.transmission


def test_binary_index_matches_t11():
    sc = make_water_scene("flooded_structure", SEED, size_m=24.0, level="L3")
    a = sensor_occlusion_index(sc, 6.0, "binary", n_src=0)
    b = local_hiddenness_index(sc.occ, sc.prior, 6.0, sc.h)
    assert abs(a - b) < 0.03
    # for a scene without partial transmission all modes agree
    assert abs(sensor_occlusion_index(sc, 6.0, "path", n_src=0) - a) < 1e-12


def test_kelp_path_index_exceeds_binary():
    sc = make_water_scene("kelp_forest", SEED, size_m=30.0, level="L3")
    b = sensor_occlusion_index(sc, 8.0, "binary", n_src=200)
    p = sensor_occlusion_index(sc, 8.0, "path", n_src=200)
    e = sensor_occlusion_index(sc, 8.0, "env", n_src=200)
    assert p > b + 0.05 and e > b


def test_los_fit_recovers_law():
    rs = np.linspace(1, 25, 25)
    P = los_prob(rs, 0.09, 0.4)
    f = fit_los_law(rs, P, np.full(rs.size, 100))
    assert abs(f["mu"] - 0.09) < 1e-3 and abs(f["c"] - 0.4) < 1e-2
    sc = make_water_scene("harbour_berths", SEED, size_m=30.0, level="L3")
    r, P, n = los_curve(sc, r_max=20.0, n_pairs=6000)
    assert np.all(np.diff(P[:3]) <= 0.05) and P[0] > P[-1]
    f = fit_los_law(r, P, n)
    assert f["mu"] > 0 and np.isfinite(f["rms_logP"])


def test_env_runs_and_honours_kelp():
    from lumen.params import load_domain
    from lumen.sim.env import Env, TeamSpec
    d = load_domain("water")
    sc = make_water_scene("kelp_forest", SEED, size_m=24.0, level="L3")
    env = Env(sc, TeamSpec.from_codes(["LC", "S"], d), d, band="turbid", seed=SEED, t_max=20)
    assert env.vis_mode == 1
    env.reset()
    for _ in range(5):
        env.step(env.headlamp_actions())
    sc2 = make_water_scene("rock_cave", SEED, size_m=24.0, level="L2")
    env2 = Env(sc2, TeamSpec.from_codes(["LC"], d), d, band="turbid", seed=SEED, t_max=20)
    assert env2.vis_mode == 0
