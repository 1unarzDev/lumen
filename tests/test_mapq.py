import numpy as np

from lumen.metrics.mapq import map_quality


def test_perfect_and_empty_maps():
    occ = np.zeros((20, 20), bool)
    occ[:, 10] = True                       # a wall; home on the left, the right side is unreachable
    lo_perfect = np.where(occ, 5.0, -5.0)
    q = map_quality(lo_perfect, occ, (2.5, 2.5), 1.0)
    assert q["map_cov"] == 1.0 and q["map_f1"] == 1.0
    q0 = map_quality(np.zeros((20, 20)), occ, (2.5, 2.5), 1.0)   # unknown everywhere
    assert q0["map_cov"] == 0.0 and q0["map_f1"] == 0.0
    half = lo_perfect.copy()
    half[10:, :10] = 0.0                    # lower half of the reachable side unexplored
    qh = map_quality(half, occ, (2.5, 2.5), 1.0)
    assert 0.4 < qh["map_cov"] < 0.6
