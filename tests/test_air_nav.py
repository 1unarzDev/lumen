"""AIRFIX change 2: on-demand Dijkstra Nav == former all-pairs Nav (distances and moves); bounded memory."""
import math
import tracemalloc

import numpy as np
import pytest
from scipy.sparse.csgraph import shortest_path

from lumen.planners.base import Nav
from lumen.sim.env import MOVES
from lumen.world import make_scene
from lumen.world.air import make_air_scene


def _old_D(nav):
    return shortest_path(nav.A, method="D", directed=False).astype(np.float32)


def _old_next_move(nav, D, i, j, goal_flat, last_move=0, keep_tol=0.3):
    """Verbatim former Nav.next_move (reads D[neighbour, goal])."""
    a = i * nav.nx + j
    if a == goal_flat or goal_flat < 0:
        return 0
    gk = nav.fidx[goal_flat]
    best, bm, lm_cost = np.inf, 0, np.inf
    occ = nav.occ
    for mv in range(1, 9):
        di, dj = MOVES[mv]
        ni, nj = i + di, j + dj
        if ni < 0 or nj < 0 or ni >= nav.ny or nj >= nav.nx or occ[ni, nj]:
            continue
        if di and dj and (occ[i + di, j] or occ[i, j + dj]):
            continue
        c = nav.h * (math.sqrt(2.0) if di and dj else 1.0) + float(D[nav.fidx[ni * nav.nx + nj], gk])
        if c < best:
            best, bm = c, mv
        if mv == last_move:
            lm_cost = c
    if last_move and lm_cost <= best + keep_tol:
        return int(last_move)
    return int(bm)


@pytest.mark.parametrize("gen,seed", [("wreck_field", 3), ("rooms", 2), ("cave", 1), ("harbour", 4)])
def test_nav_identical_to_all_pairs(gen, seed):
    sc = make_scene(gen, seed, size_m=30.0)
    nav = Nav(sc.grid)
    D = _old_D(nav)
    n = nav.free.size
    for k in range(n):                                   # every row bit-identical
        assert np.array_equal(nav.D[k], D[k])
    assert np.array_equal(D, D.T)                        # symmetric => goal row == neighbour rows
    rng = np.random.default_rng(seed)
    goals = rng.choice(nav.free, size=min(25, n), replace=False)
    for g in goals:
        for f in nav.free:
            i, j = divmod(int(f), nav.nx)
            for lm in (0, 1, 4):
                assert nav.next_move(i, j, int(g), lm) == _old_next_move(nav, D, i, j, int(g), lm)
    a = int(nav.free[0])
    assert nav.D[nav.fidx[a], nav.fidx[goals]].tolist() == D[nav.fidx[a], nav.fidx[goals]].tolist()
    assert nav.dist(a, int(goals[0])) == float(D[nav.fidx[a], nav.fidx[goals[0]]])


@pytest.mark.parametrize("gen,kw", [("canopy_forest", dict(canopy_cover=0.6)),               # 200 m x 2 m
                                    ("rubble", dict(rubble_frac=0.2, size_m=60.0, h=0.5))])  # 60 m x 0.5 m
def test_nav_memory_bounded(gen, kw):
    sc = make_air_scene(gen, 0, **kw)
    tracemalloc.start()
    nav = Nav(sc.grid)
    for f in nav.free[:: max(1, nav.free.size // 400)]:
        nav.row(int(nav.fidx[f]))
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    n = nav.free.size
    assert n > 8000
    assert peak < 200e6, peak / 1e6                      # all-pairs float32 alone would be 4 n^2 bytes
    assert 4 * n * n > 250e6
    assert len(nav._rows) <= nav.cache_rows
