"""batch.score's GOSPA columns: GOSPA = time-mean of the snapshot GOSPA on auc's snapshots; gospa_ms = its mean square
(the Hernandez planner's objective); gospa_end = the last snapshot."""
from types import SimpleNamespace

import numpy as np

from lumen.metrics.hota import gospa
from lumen.run import batch as B


def _trace(T=4, d=1.0):
    gt_pos = np.zeros((T, 2, 3))
    gt_pos[:, 1, 0] = 10.0
    pr_pos = gt_pos.copy()
    pr_pos[:, :, 1] = d
    pr_rep = np.zeros((T, 2), bool)
    pr_rep[1:, 0] = True              # one track from frame 1
    pr_rep[3:, 1] = True              # the second only at the end
    return SimpleNamespace(t=np.arange(1, T + 1, dtype=float), gt_alive=np.ones((T, 2), bool), pr_rep=pr_rep,
                           gt_pos=gt_pos, gt_cls=np.zeros((T, 2, 2), int), gt_id=np.tile([0, 1], (T, 1)),
                           pr_pos=pr_pos, pr_cls=np.zeros((T, 2, 2), int), pr_id=np.tile([5, 6], (T, 1)),
                           energy=np.linspace(0.1, 1.0, T), n_fa=np.zeros(T))


def test_gospa_columns_match_snapshots():
    tr = _trace()
    sc = B.score(tr, 3.0, "asv")
    g = np.array([gospa(tr.gt_pos[k][tr.gt_alive[k]], tr.pr_pos[k][tr.pr_rep[k]], c=3.0) for k in range(4)])
    np.testing.assert_allclose(sc["GOSPA"], g.mean())
    np.testing.assert_allclose(sc["gospa_ms"], (g ** 2).mean())
    np.testing.assert_allclose(sc["gospa_end"], g[-1])
    np.testing.assert_allclose(g[-1], np.sqrt(2.0))       # both found, 1 m off each
    assert g[0] > g[1] > g[-1]


def test_class_blind_picture_counts_unreported_tracks():
    tr = _trace()
    tr.pr_r = np.where(tr.pr_rep, 0.9, 0.0)
    tr.pr_r[:, 1] = 0.6                      # track 2 exists (r >= 0.5) from frame 0 but is never class-reported
    tr.pr_cls = tr.pr_cls.copy()
    tr.pr_cls[:, 1] = [3, 3]                 # wrong class: irrelevant to the class-blind picture
    sc = B.score(tr, 3.0, "asv")
    gb = np.array([gospa(tr.gt_pos[k], tr.pr_pos[k][tr.pr_r[k] >= 0.5], c=3.0) for k in range(4)])
    np.testing.assert_allclose(sc["gospa_blind"], gb.mean())
    np.testing.assert_allclose(sc["gospa_ms_blind"], (gb ** 2).mean())
    assert sc["gospa_blind"] < sc["GOSPA"]
    assert sc["auc_any_blind"] >= sc["auc_any"]
    np.testing.assert_allclose(sc["gospa_end"], np.sqrt(2.0))
    sc0 = B.score(_trace(), 3.0, "asv")      # no pr_r (team fusion namespace): blind columns are NaN, others unchanged
    assert np.isnan(sc0["gospa_blind"]) and np.isfinite(sc0["GOSPA"])
