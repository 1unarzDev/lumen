"""Blur-aware robot model (2026-12-07): camera tables with a rotation-rate axis, the belief reads them at the camera's
own rotation rate, the rollout scores a look at the rate its executed motion implies (SchedParams.blur_roll)."""
import jax.numpy as jnp
import numpy as np

from lumen.plan import scheduler as SC
from lumen.plan import tables as TB


def _wtab(pd0=0.8, pd_hi=0.2):
    """Synthetic table with a rate axis: pD pd0 at rate 0, falling linearly to pd_hi at W_GRID[-1]."""
    NS, NA, NLV = 7, TB.NA, TB.LEVELS.shape[0]
    r = TB.r_grid_for(20.0)
    full = lambda v: jnp.full((NS, r.shape[0], NA, NLV), v)
    W = TB.W_GRID
    mk = lambda pd: TB.CapTable(r_grid=r, a_grid=jnp.linspace(0.0, jnp.pi, NA), pd=full(pd), p_shape=full(0.6),
                                p_colour=full(0.5), p_warm=full(0.0), sig_xr=full(0.5), sig_r=full(0.5),
                                sig_z=full(0.5))
    tabs = [mk(pd0 + (pd_hi - pd0) * w / W[-1]) for w in W]
    import jax
    return tabs[0]._replace(wv=jax.tree.map(lambda *xs: jnp.stack(xs), *tabs))


def test_rate_view_interpolates_and_rate_mix_mixes():
    t = _wtab()
    np.testing.assert_allclose(float(TB.rate_view(t, 0.0).pd[0, 0, 0, 0]), 0.8, rtol=1e-6)
    np.testing.assert_allclose(float(TB.rate_view(t, 1.0).pd[0, 0, 0, 0]), 0.2, rtol=1e-6)
    np.testing.assert_allclose(float(TB.rate_view(t, 0.65).pd[0, 0, 0, 0]), 0.8 - 0.6 * 0.65, rtol=1e-5)
    np.testing.assert_allclose(float(TB.rate_view(t, 5.0).pd[0, 0, 0, 0]), 0.2, rtol=1e-6)      # clamped
    m = TB.rate_mix(t, 1.0, 0.25)
    np.testing.assert_allclose(float(m.pd[0, 0, 0, 0]), 0.75 * 0.8 + 0.25 * 0.2, rtol=1e-6)
    plain = t._replace(wv=None)
    assert TB.rate_view(plain, 1.0) is plain and TB.rate_mix(plain, 1.0, 0.5) is plain


def test_extra_rate_removes_the_wave_part():
    from lumen.platform import robot as R
    from lumen.run import suites
    robot = suites.real_robot("asv")
    rs = R.init_state(robot.hull, jnp.zeros(3))
    assert float(TB.extra_rate(robot, rs)) == 0.0
    w2 = float(TB.wave_rate2(robot))
    rs = rs._replace(cam_w=jnp.array([0.0, 0.0, 0.5]))
    np.testing.assert_allclose(float(TB.extra_rate(robot, rs)), np.sqrt(0.25 - w2), rtol=1e-5)


def _pb():
    Np, NB, KS = 5, 3, SC.KS
    cen = jnp.stack([jnp.linspace(2.0, 10.0, Np), jnp.zeros(Np)], 1)
    z = jnp.zeros(Np)
    return SC.PlanBelief(cen=cen, lam=jnp.full(Np, 0.2), nd=z, ld_s=z + SC._logit(1.0 / KS), ld_c=z + SC._logit(1.0 / SC.KC),
                         tx=jnp.array([[4.0, 0.5], [6.0, -0.5], [8.0, 0.0]]), tr=jnp.full(NB, 0.6), tm=jnp.ones(NB),
                         tdet=jnp.zeros(NB), tl_s=jnp.zeros(NB), tl_c=jnp.zeros(NB), ts2=jnp.full((NB, KS), 2.0),
                         tshape=jnp.zeros(NB, jnp.int32), tvv=jnp.zeros((NB, KS)), tps=jnp.full((NB, KS), 1.0 / KS),
                         tz=jnp.zeros(NB), p0=jnp.zeros(2))


def test_blur_roll_turning_segment_sees_less_straight_segment_unchanged():
    """blur_roll: a segment along the current heading scores exactly as without it; a segment that first turns the
    hull 180 deg (ASV, fixed camera) loses expected detections while turning."""
    g = SC.RollGeo(psi0=jnp.asarray(0.0), v0=jnp.asarray(0.0), yaw_rate=jnp.asarray(0.5), a_max=jnp.asarray(0.3),
                   is_rov=jnp.asarray(0.0), r_look=jnp.asarray(5.0), z_look=jnp.asarray(0.3), z_cell=jnp.asarray(0.3),
                   sweep_w=jnp.asarray(0.0), slots={"cam": (0.0, 0.0, 0.0, 0.0, 0.0, 0.35)})
    tabs = {"cam": (_wtab(), False, -1.0, 1.0, 1.0)}
    out = {}
    for br in (False, True):
        sp = SC.SchedParams(exec_gaze=True, exec_motion=True, blur_roll=br, seg_max_s=20.0)
        for name, goal in (("straight", jnp.array([12.0, 0.0])), ("turn", jnp.array([-12.0, 0.0]))):
            pbe = SC._segment_x(_pb(), jnp.zeros(2), goal, goal, 0.3, 0, 0, tabs, sp, 1.0, False, (1.0, 1.0),
                                (1.0, 1.0), 0.5, g, 0.0, 0.0)[0]
            out[(br, name)] = float(jnp.sum(pbe.nd) + jnp.sum(pbe.tdet))
    np.testing.assert_allclose(out[(True, "straight")], out[(False, "straight")], rtol=1e-6)
    assert out[(True, "turn")] < out[(False, "turn")] - 1e-3


def test_built_camera_table_has_rate_axis_and_blur_lowers_pd():
    """The camera's table carries the rate axis (slice 0 = the table itself); more rotation never raises pD or the
    shape probability; LUMEN_MODEL_OLD=blurw (blur_aware False) builds no axis."""
    from lumen.belief import model as M
    from lumen.platform import robot as R
    from lumen.run import suites
    robot = suites.real_robot("asv")
    slot = [s for s in suites.real_suite("asv") if s.name == "cam"][0]
    if not TB.blur_aware(slot):
        return
    rs = R.init_state(robot.hull, jnp.zeros(3))
    med = M.MediumEst(jnp.asarray(0.5), jnp.asarray(0.0), jnp.asarray(0.01))
    t = TB.build(slot, robot, rs, med, 0.0, True, 40.0, jnp.minimum(slot.module.fov(slot.spec)[0], jnp.pi))
    assert t.wv is not None and t.wv.pd.shape[0] == TB.W_GRID.shape[0]
    np.testing.assert_array_equal(np.asarray(t.wv.pd[0]), np.asarray(t.pd))
    pd = np.asarray(t.wv.pd)
    assert np.all(pd[2] <= pd[0] + 1e-6) and pd[2].sum() < pd[0].sum()
    ps = np.asarray(t.wv.p_shape)
    assert np.all(ps[2] <= ps[0] + 1e-6)
