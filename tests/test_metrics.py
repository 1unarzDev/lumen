import numpy as np

from lumen.metrics.hota import Hota, gospa, idf1, snapshot


def _cls(*pairs):
    return np.array(pairs, int).reshape(-1, 2)


def test_snapshot_perfect_and_empty():
    gp = np.array([[0, 0, 0], [10, 0, 0]], float)
    gc = _cls((0, 1), (2, 3))
    s, loca, n = snapshot(gp, gc, gp, gc, d0=2.0)
    assert s == 1.0 and loca == 1.0 and n == 2
    assert snapshot(gp, gc, np.zeros((0, 3)), _cls(), 2.0)[0] == 0.0
    assert snapshot(np.zeros((0, 3)), _cls(), np.zeros((0, 3)), _cls(), 2.0)[0] == 1.0


def test_snapshot_wrong_class_is_miss_plus_fp():
    gp = np.array([[0, 0, 0]], float)
    s, _, _ = snapshot(gp, _cls((0, 1)), gp, _cls((0, 2)), d0=2.0)
    assert s == 0.0
    s2, _, _ = snapshot(gp, _cls((0, 1)), gp, _cls((0, 2)), d0=2.0, class_aware=False)
    assert s2 == 1.0


def test_snapshot_localization_grades():
    gp = np.array([[0, 0, 0]], float)
    s, loca, _ = snapshot(gp, _cls((0, 0)), gp + [1.0, 0, 0], _cls((0, 0)), d0=2.0)
    # S = 0.5 -> TP for alphas <= 0.5 (10 of 19)
    assert abs(s - 10 / 19) < 1e-9 and abs(loca - 0.5) < 1e-9


def test_hota_id_switch_lowers_assa():
    h1, h2 = Hota(2.0), Hota(2.0)
    gp = np.array([[0, 0, 0]], float)
    c = _cls((0, 0))
    for t in range(10):
        h1.add([0], gp, c, [7], gp, c)
        h2.add([0], gp, c, [7 if t < 5 else 8], gp, c)
    r1, r2 = h1.result(), h2.result()
    assert abs(r1["HOTA"] - 1.0) < 1e-9
    assert r2["DetA"] == 1.0 and r2["AssA"] < 0.6


def test_idf1_and_gospa():
    gp = np.array([[0, 0, 0]], float)
    c = _cls((0, 0))
    frames = [([0], gp, c, [7 if t < 5 else 8], gp, c) for t in range(10)]
    assert abs(idf1(frames, 2.0) - 0.5) < 1e-9
    assert gospa(gp, gp) == 0.0
    assert abs(gospa(gp, np.zeros((0, 3)), c=2.0) - np.sqrt(2.0)) < 1e-9
