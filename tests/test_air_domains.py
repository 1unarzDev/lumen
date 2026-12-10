"""AIRDOM: air-domain generators, indices, panels (small maps; Env/planner run is in lumen.world.air_smoke)."""

import math

import numpy as np
import pytest

from lumen.world.air import (AIR_GENERATORS, AIR_LEVELS, air_indices, canopy_index, make_air_scene,
                             slant_transmission)
from lumen.world.air_panels import (PANELS, enumerate_panels, env_codes_caps, nav_surcharge, panel_row, team_cost,
                                    type_row, valid)
from lumen.world.scene import Scene

SMALL = {"canopy_forest": dict(size_m=60.0), "burn_area": dict(size_m=60.0),
         "building_floor": dict(size_m=30.0, h=1.0), "rubble": dict(size_m=30.0, h=1.0)}


@pytest.mark.parametrize("gen", list(AIR_GENERATORS))
def test_air_generator_seeded_and_valid(gen):
    a = make_air_scene(gen, 3, n_targets=2, **SMALL[gen])
    b = make_air_scene(gen, 3, n_targets=2, **SMALL[gen])
    c = make_air_scene(gen, 4, n_targets=2, **SMALL[gen])
    assert isinstance(a, Scene)
    assert np.array_equal(a.occ, b.occ) and np.array_equal(a.targets, b.targets)
    assert np.array_equal(a.clutter, b.clutter) and a.occlusion_index == b.occlusion_index
    assert not np.array_equal(a.occ, c.occ) or not np.array_equal(a.targets, c.targets)
    assert abs(a.prior.sum() - 1) < 1e-12 and np.all(a.prior[a.occ] == 0)
    for arr in (a.targets, a.clutter, a.start):
        assert not a.occ[arr[:, 0], arr[:, 1]].any()
    assert len(a.clutter_warm) == len(a.clutter) and a.clutter_warm.any()
    assert a.transmission.shape == a.occ.shape and np.all((a.transmission >= 0) & (a.transmission <= 1))
    assert np.all(a.transmission[a.occ] == 0)
    assert 0.0 <= a.occlusion_index <= 1.0


def test_occlusion_knobs_monotone():
    for gen, levels in AIR_LEVELS.items():
        lo, hi = levels[0][1], levels[-2][1]
        kw = SMALL[gen]
        oi = [np.mean([air_indices(make_air_scene(gen, s, **kw, **lv))["oi_comb"] for s in (0, 1)])
              for lv in (lo, hi)]
        assert oi[1] > oi[0], (gen, oi)


def test_canopy_index_and_binary_proxy():
    a = make_air_scene("canopy_forest", 0, canopy_cover=0.6, tau_occ=0.0, size_m=60.0)
    assert canopy_index(a) > 0.3 and a.occ[1:-1, 1:-1].sum() == 0      # no binary proxy: only transmission
    b = make_air_scene("canopy_forest", 0, canopy_cover=0.6, size_m=60.0)
    assert b.occ[1:-1, 1:-1].sum() > 0


def test_slant_transmission():
    tau = np.full((20, 20), 0.5)
    assert slant_transmission(tau, 2.0, (5, 5), (5, 5)) == pytest.approx(0.5)
    far = slant_transmission(tau, 2.0, (5, 19), (5, 0))          # oblique: longer path through canopy
    assert far < 0.5
    d = 19 * 2.0
    assert far == pytest.approx(0.5 ** (math.hypot(d, 30.0) / 30.0), rel=1e-6)
    tau2 = np.ones((20, 20))
    tau2[:, 15:] = 0.01                                           # dense crowns next to the SENSOR, not the target
    assert slant_transmission(tau2, 2.0, (5, 19), (5, 0)) == pytest.approx(1.0)


def test_panels_costs():
    for dom in ("drone", "swarm"):
        assert team_cost(dom, "4 LC") == 4 * type_row(dom, "LC")["cost_usd"]
        for which, lo, hi in (("equal", 0.9, 1.1), ("sub", 0.45, 0.8)):
            for p in PANELS[dom][which]:
                r = panel_row(dom, p)
                assert r["valid"], p
                assert lo - 1e-9 <= r["frac_budget"] <= hi + 1e-9, (dom, p, r["frac_budget"])
                assert 0.0 <= r["sensing_share"] < 1.0
        assert len(enumerate_panels(dom)) > 10
    assert not valid(["C", "C", "R"]) and not valid(["T", "T"]) and valid(["T", "LC"])
    assert nav_surcharge("swarm", "dense_smoke") == 130.0 and nav_surcharge("swarm", "smoke") == 0.0
    codes, caps = env_codes_caps("2 L + 1 TC + 1 R")
    assert caps == {"R": {"sonar"}} and codes.count("L") == 2
