"""Reporting as a decision (belief/report.py): the reported set maximises expected class-aware DetA."""
import itertools

import jax.numpy as jnp
import numpy as np

from lumen.belief import model as M
from lumen.belief import pmb
from lumen.belief import report as RP
from lumen.world import gen


def _F(p, n, S):
    P = sum(p[i] for i in S)
    return P / (n + len(S) - P) if S else 0.0


def test_best_set_is_the_expected_deta_optimum():
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = rng.uniform(0, 1, 7) * (rng.uniform(size=7) > 0.2)
        n = float(rng.uniform(1, 20))
        best = max((S for k in range(8) for S in itertools.combinations(range(7), k)), key=lambda S: _F(p, n, S))
        m = np.asarray(RP.best_set(jnp.asarray(p, jnp.float32), n))
        assert abs(_F(p, n, tuple(np.where(m)[0])) - _F(p, n, best)) < 1e-5
        np.testing.assert_array_equal(RP.best_set_np(p, n), m)


def test_bar_rises_with_picture_quality():
    """A half-identified track (p = 0.15) is worth reporting while the picture is poor (many expected targets
    unfound) and not once the other targets are reported with confidence."""
    p_poor = np.array([0.9, 0.15])
    assert RP.best_set_np(p_poor, 12.0).tolist() == [True, True]
    p_good = np.array([0.95, 0.95, 0.95, 0.95, 0.15])
    assert RP.best_set_np(p_good, 5.0)[-1] == False


def test_q_loc_falls_with_position_variance():
    ps = jnp.ones((2, 1))
    ql = RP.q_loc(ps, jnp.array([[0.01], [4.0]]), 3.0)
    assert float(ql[0]) > 0.9 and float(ql[1]) < 0.3


def test_picture_report_mode_runs():
    cfg = gen.ASV_CFG
    bc = pmb.BeliefCfg(report_mode=1, rep_d0=3.0)
    b = pmb.init(cfg, bc, M.MediumEst(c530=jnp.asarray(0.3), inv_vis=jnp.asarray(1e-3), ambient_lux=jnp.asarray(1e-3)))
    ps = b.tr.ps.at[0].set(jnp.eye(b.tr.ps.shape[1])[0])
    pc = b.tr.pc.at[0].set(jnp.eye(b.tr.pc.shape[1])[0])
    b = b._replace(tr=b.tr._replace(r=b.tr.r.at[0].set(0.95).at[1].set(0.95), ps=ps, pc=pc))
    rep, *_ = pmb.picture(b, bc, True)
    assert bool(rep[0]) and not bool(rep[1])     # identified track reported, a class-unknown one not
