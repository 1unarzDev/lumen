"""F0 world: LOS table, generators, occlusion index (f0_spec §2, §5)."""

import numpy as np
import pytest

from lumen.world import GENERATORS, OCCLUSION_KNOB, Grid, make_scene


def _sampled_blocked(occ, a, b, n=4000):
    (i0, j0), (i1, j1) = a, b
    t = np.linspace(0, 1, n)
    y = i0 + 0.5 + t * (i1 - i0)
    x = j0 + 0.5 + t * (j1 - j0)
    return bool(occ[np.floor(y).astype(int), np.floor(x).astype(int)].any())


def test_los_symmetric_and_conservative():
    sc = make_scene("wreck_field", 5, n_wrecks=10)
    g = sc.grid
    free = np.flatnonzero(~sc.occ.ravel())
    rng = np.random.default_rng(0)
    for _ in range(3000):
        a, b = rng.choice(free, 2)
        ia, ib = divmod(a, g.nx), divmod(b, g.nx)
        v = g.visible(ia, ib)
        assert v == g.visible(ib, ia)
        if _sampled_blocked(sc.occ, ia, ib):
            assert not v  # any occupied cell on the segment blocks
    row = g.los_row(free[0])
    assert row[free[0]] and not row[sc.occ.ravel()].any()


def test_los_wall_and_diagonal_gap():
    occ = np.zeros((10, 10), bool)
    occ[:, 5] = True
    g = Grid(occ)
    assert not g.visible((2, 2), (2, 8))
    assert g.visible((2, 2), (7, 3))
    occ2 = np.zeros((5, 5), bool)
    occ2[1, 2] = occ2[2, 1] = True      # diagonal gap between (1,1) and (2,2)
    g2 = Grid(occ2)
    assert not g2.visible((1, 1), (2, 2)) and not g2.visible((0, 0), (3, 3))


@pytest.mark.parametrize("gen", list(GENERATORS))
def test_generator_seeded_and_valid(gen):
    a = make_scene(gen, 7, n_targets=3, clutter_density=1.0)
    b = make_scene(gen, 7, n_targets=3, clutter_density=1.0)
    c = make_scene(gen, 8, n_targets=3, clutter_density=1.0)
    assert np.array_equal(a.occ, b.occ) and np.array_equal(a.targets, b.targets)
    assert np.array_equal(a.clutter, b.clutter) and a.occlusion_index == b.occlusion_index
    if gen != "open":
        assert not np.array_equal(a.occ, c.occ)
    assert abs(a.prior.sum() - 1) < 1e-12 and np.all(a.prior[a.occ] == 0)
    for arr in (a.targets, a.clutter, a.start):
        assert not a.occ[arr[:, 0], arr[:, 1]].any()
    assert len(a.targets) == 3 and len(a.clutter) > 0
    assert 0.0 <= a.occlusion_index <= 1.0


LEVELS = {"wreck_field": [2, 6, 14], "harbour": [0, 4, 10], "rooms": [16.0, 10.0, 6.0], "cave": [0.38, 0.44, 0.5]}


def test_occlusion_index_open_is_zero():
    assert make_scene("open", 0).occlusion_index == 0.0


@pytest.mark.parametrize("gen", list(LEVELS))
def test_occlusion_spans_low_to_high(gen):
    means = []
    for v in LEVELS[gen]:
        means.append(np.mean([make_scene(gen, s, **{OCCLUSION_KNOB[gen]: v}).occlusion_index for s in range(4)]))
    assert means[0] < means[1] < means[2], means


def test_occlusion_overall_span():
    lo = min(np.mean([make_scene(g, s, **{OCCLUSION_KNOB[g]: LEVELS[g][0]}).occlusion_index for s in range(3)])
             for g in LEVELS)
    hi = max(np.mean([make_scene(g, s, **{OCCLUSION_KNOB[g]: LEVELS[g][-1]}).occlusion_index for s in range(3)])
             for g in LEVELS)
    assert lo < 0.15 and hi > 0.5


def test_structure_prior_weights_near_occluders():
    sc = make_scene("wreck_field", 1, prior="structure")
    from scipy import ndimage
    adj = ndimage.binary_dilation(sc.occ, structure=np.ones((3, 3))) & ~sc.occ
    assert sc.prior[adj].mean() > 2.5 * sc.prior[~sc.occ & ~adj].mean()


def test_domain_world_hint_sizing():
    sc = make_scene("open", 0, domain="drone")
    from lumen.params import load_domain
    wh = load_domain("drone").data.get("world_hint") or {"map_m": 40.0, "cell_m": 1.0}
    assert sc.h == wh["cell_m"] and sc.occ.shape[0] == int(round(wh["map_m"] / wh["cell_m"]))
