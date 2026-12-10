"""Cue-and-identify candidate poses (scheduler.view_poses / SchedParams.view_cands)."""
import jax.numpy as jnp
import numpy as np

from lumen.plan import scheduler as SC
from lumen.plan import tables as TB


def _tab_shape_dep(r_max=20.0):
    """Shape 0 identifies out to ~10 m, shape 3 only within ~3 m (pD falls off at those ranges)."""
    NS, NA, NLV = 7, TB.NA, TB.LEVELS.shape[0]
    r = TB.r_grid_for(r_max)
    reach = jnp.full(NS, 10.0).at[3].set(3.0)
    pd = jnp.clip(1.0 - r[None, :] / reach[:, None], 0.02, 0.9)                     # [NS, R]
    pd = jnp.broadcast_to(pd[:, :, None, None], (NS, r.shape[0], NA, NLV))
    full = lambda v: jnp.full((NS, r.shape[0], NA, NLV), v)
    return TB.CapTable(r_grid=r, a_grid=jnp.linspace(0.0, jnp.pi, NA), pd=pd, p_shape=full(0.7), p_colour=full(0.6),
                       p_warm=full(0.0), sig_xr=full(0.3), sig_r=full(0.3), sig_z=full(0.3))


def _pb(shapes, tl=0.0):
    NB = len(shapes)
    Np = 3
    z = jnp.zeros(Np)
    return SC.PlanBelief(cen=jnp.zeros((Np, 2)), lam=z, nd=z, ld_s=z, ld_c=z,
                         tx=jnp.array([[20.0, 0.0]] * NB), tr=jnp.full(NB, 0.9), tm=jnp.ones(NB), tdet=jnp.zeros(NB),
                         tl_s=jnp.full(NB, tl), tl_c=jnp.full(NB, tl), ts2=jnp.ones((NB, SC.KS)),
                         tshape=jnp.asarray(shapes, jnp.int32), tvv=jnp.zeros((NB, SC.KS)),
                         tps=jnp.full((NB, SC.KS), 1.0 / SC.KS), tz=jnp.zeros(NB))


def test_standoff_follows_the_tracks_own_shape():
    tab = _tab_shape_dep()
    sp = SC.SchedParams(view_cands=True, k_view=2)
    pb = _pb([0, 3])
    g_std, g_pass, r = SC.view_poses(tab, pb, jnp.arange(2), jnp.zeros(2), jnp.array([20.0, 10.0]), sp, 1.0, 0.5)
    assert float(r[1]) < float(r[0])                       # the short-range shape gets a closer standoff
    assert float(r[1]) <= 3.0
    np.testing.assert_allclose(np.linalg.norm(np.asarray(g_std) - np.array([20.0, 0.0]), axis=1), np.asarray(r), rtol=1e-4)


def test_half_identified_track_needs_less_and_can_be_looked_at_from_farther():
    tab = _tab_shape_dep()
    sp = SC.SchedParams(view_cands=True)
    r_new = SC.view_poses(tab, _pb([0], tl=SC._logit(1.0 / 7)), jnp.arange(1), jnp.zeros(2), jnp.ones(2), sp, 1.0, 0.5)[2]
    r_half = SC.view_poses(tab, _pb([0], tl=1.5), jnp.arange(1), jnp.zeros(2), jnp.ones(2), sp, 1.0, 0.5)[2]
    assert float(r_half[0]) >= float(r_new[0])


def test_pass_by_pose_is_lateral_on_the_frontier_side():
    tab = _tab_shape_dep()
    sp = SC.SchedParams(view_cands=True, k_view=1)
    _, g_pass, r = SC.view_poses(tab, _pb([0]), jnp.arange(1), jnp.zeros(2), jnp.array([20.0, 30.0]), sp, 1.0, 0.5)
    gp = np.asarray(g_pass[0])
    np.testing.assert_allclose(gp[0], 20.0, atol=1e-4)     # perpendicular to the robot -> track line (the x axis)
    assert gp[1] > 0                                        # on the side of the frontier sample (y = +30)
    np.testing.assert_allclose(abs(gp[1]), float(r[0]), rtol=1e-4)


def test_candidate_layout_flags():
    """Flags off: the old candidate set. view_cands / transit_look insert k_view candidates each before the hold and
    previous-goal slots (which stay last); transit_look is ignored on the ASV (fixed camera follows the hull)."""
    import jax
    from lumen.belief import model as M
    from lumen.belief import pmb
    from lumen.world import gen
    tab = _tab_shape_dep()
    out = {}
    for dom in ("asv", "rov"):
        cfg = gen.ASV_CFG if dom == "asv" else gen.ROV_CFG
        bc = pmb.BeliefCfg()
        b = pmb.init(cfg, bc, M.MediumEst(c530=jnp.asarray(0.3), inv_vis=jnp.asarray(1e-3), ambient_lux=jnp.asarray(1e-3)))
        b = b._replace(tr=b.tr._replace(r=b.tr.r.at[:3].set(0.8)))
        for vc, tl in ((False, False), (True, False), (False, True), (True, True)):
            sp = SC.SchedParams(view_cands=vc, pass_by=True, transit_look=tl, k_view=4)
            pb = SC.plan_belief(b, bc, cfg, sp)
            me = jnp.array([20.0, 20.0])
            g, i, h, v, it = SC.candidates(b, bc, cfg, pb, me, tab, sp, me, jax.random.PRNGKey(0))
            assert bool(h[-2]) and int(h.sum()) == 1
            assert g.shape[0] == i.shape[0] == v.shape[0] == it.shape[0]
            out[(dom, vc, tl)] = g.shape[0]
    base = SC.SchedParams()
    k0 = base.k_front + base.k_lam + base.k_trk + 2
    assert out[("asv", False, False)] == k0 and out[("asv", True, False)] == k0 + 4
    assert out[("asv", False, True)] == k0                      # ignored on the ASV
    assert out[("rov", False, True)] == k0 + 4 and out[("rov", True, True)] == k0 + 8


def test_altitude_by_objective_is_opt_in():
    """EpisodeCfg.alt_mode 1 chooses the ROV altitude by the best plan's score per altitude option (policy.plan_value);
    the default (0) keeps the coverage score."""
    from lumen.run.episode import EpisodeCfg
    assert EpisodeCfg().alt_mode == 0
    pol = SC.make_policy((), None, None, 0.0, 1.0)
    assert callable(getattr(pol, "plan_value", None))


def test_revisit_need_counts_localisation_loss_of_identified_tracks():
    """revisit: an identified track (high class evidence) whose position variance has grown (moving target) gets a
    need from its expected q_loc loss at arrival; a well-localised one does not. Off: need ignores localisation."""
    pb = _pb([0, 0], tl=6.0)
    pb = pb._replace(tr=jnp.ones(2), ts2=jnp.stack([jnp.full(SC.KS, 0.05), jnp.full(SC.KS, 25.0)]))
    dist = jnp.array([10.0, 10.0])
    off = SC.track_need(pb, SC.SchedParams(), dist, 1.0)
    on = SC.track_need(pb, SC.SchedParams(revisit=True), dist, 1.0)
    np.testing.assert_allclose(np.asarray(off[0]), np.asarray(off[1]), atol=1e-6)    # off: blind to localisation
    assert float(on[1]) > float(on[0]) + 0.3                                           # drifting track needs a re-look
    assert float(on[0]) - float(off[0]) < 0.05                                         # well-localised: ~unchanged
    # velocity variance grows the arrival variance: a far track that moves needs more than a near one
    pbv = pb._replace(ts2=jnp.full((2, SC.KS), 0.05), tvv=jnp.full((2, SC.KS), 0.01))
    nv = SC.track_need(pbv, SC.SchedParams(revisit=True), jnp.array([2.0, 60.0]), 1.0)
    assert float(nv[1]) > float(nv[0])
