"""Scheduler rollout must stay consistent with the filter it plans for (SYSTEM D2)."""
import jax.numpy as jnp
import numpy as np

from lumen.plan import scheduler as SC
from lumen.plan import tables as TB


def _tab(pd=0.3, sig=0.5, r_max=20.0):
    NS, NA, NLV = 7, TB.NA, TB.LEVELS.shape[0]
    r = TB.r_grid_for(r_max)
    full = lambda v: jnp.full((NS, r.shape[0], NA, NLV), v)
    return TB.CapTable(r_grid=r, a_grid=jnp.linspace(0.0, jnp.pi, NA), pd=full(pd), p_shape=full(0.6),
                       p_colour=full(0.5), p_warm=full(0.0), sig_xr=full(sig), sig_r=full(sig), sig_z=full(sig))


def _pb():
    Np, NB, KS = 5, 3, SC.KS
    cen = jnp.stack([jnp.linspace(1.0, 5.0, Np), jnp.zeros(Np)], 1)
    z = jnp.zeros(Np)
    return SC.PlanBelief(cen=cen, lam=jnp.full(Np, 0.2), nd=z, ld_s=z + SC._logit(1.0 / KS), ld_c=z + SC._logit(1.0 / SC.KC),
                         tx=jnp.array([[2.0, 0.5], [3.0, -0.5], [4.0, 0.0]]), tr=jnp.full(NB, 0.6), tm=jnp.ones(NB),
                         tdet=jnp.zeros(NB), tl_s=jnp.zeros(NB), tl_c=jnp.zeros(NB), ts2=jnp.full((NB, KS), 2.0),
                         tshape=jnp.zeros(NB, jnp.int32), tvv=jnp.zeros((NB, KS)), tps=jnp.full((NB, KS), 1.0 / KS),
                         tz=jnp.zeros(NB))


def test_point_standing_for_m_looks_equals_m_single_looks():
    """lam and track misses after one point with m = 3 equal three m = 1 looks from the same pose; track position
    information adds (variance 1 / (1/s2 + 3 pD / R)), and expected detections are m pD. Before 2026-12-06 every
    rollout point counted as one look whatever its duration, so an 8 s hold and a 90 s transit both got 8 looks."""
    tabs = {"cam": (_tab(), False, -1.0, 1.0, 0.0)}
    sp = SC.SchedParams()
    p, bore, lev = jnp.zeros(2), 0.0, 0
    one = SC._look(_pb(), p, bore, lev, tabs, sp, 0.5, m=3.0)
    three = _pb()
    for _ in range(3):
        three = SC._look(three, p, bore, lev, tabs, sp, 0.5, m=1.0)
    np.testing.assert_allclose(one.lam, three.lam, rtol=1e-5)
    np.testing.assert_allclose(one.nd, three.nd, rtol=1e-5)
    np.testing.assert_allclose(one.tm, three.tm, rtol=1e-5)
    np.testing.assert_allclose(one.tdet, three.tdet, rtol=1e-5)
    np.testing.assert_allclose(one.ts2, three.ts2, rtol=1e-4)
    np.testing.assert_allclose(one.lam, 0.2 * 0.7 ** 3, rtol=1e-5)


def test_hold_and_transit_get_looks_in_proportion_to_time():
    """A 90 s segment must collect ~90/8 times the looks of an 8 s hold (expected detections of a track kept in view)."""
    tabs = {"cam": (_tab(pd=0.05, r_max=100.0), True, -1.0, 1.0, 0.0)}   # omni, long range: track in view throughout
    sp = SC.SchedParams(seg_max_s=90.0)
    pb = _pb()._replace(tx=jnp.zeros((3, 2)) + jnp.array([0.0, 3.0]))
    v = 0.4
    _, _, Th, _ = SC._segment(pb, jnp.zeros(2), jnp.zeros(2), jnp.zeros(2), 0, 0, tabs, sp, v, True)
    pbh, _, _, _ = SC._segment(pb, jnp.zeros(2), jnp.zeros(2), jnp.zeros(2), 0, 0, tabs, sp, v, True)
    pbt, _, Tt, _ = SC._segment(pb, jnp.zeros(2), jnp.array([1.0, 0.0]) * v * 90.0, jnp.zeros(2), 0, 0, tabs, sp, v,
                                False)
    ratio = float(pbt.tdet[0] / pbh.tdet[0])
    np.testing.assert_allclose(ratio, float(Tt / Th), rtol=0.05)


def test_planner_reports_by_the_pictures_rule():
    """report_match: Q-hat's reported mass of a track (TP + FP, existence settled, q_loc ~ 1) is the picture's own
    decision (pmb.picture: r >= report_r and r * q_class >= report_rq). Before, the planner used r * q * q_loc >= 0.35
    while the picture used 0.2, so it counted reported tracks as missed."""
    from types import SimpleNamespace
    from lumen.belief import pmb
    bc = pmb.BeliefCfg()
    KS, KC = SC.KS, SC.KC
    sp = SC.SchedParams(report_match=True, pic_r=bc.report_r, pic_rq=bc.report_rq)
    old = SC.SchedParams()
    n_diff = 0
    for r in (0.3, 0.55, 0.8, 1.0):
        for qs, qc in ((0.3, 0.9), (0.5, 0.6), (0.9, 0.9), (0.35, 0.7)):
            ps = jnp.full((1, KS), (1 - qs) / (KS - 1)).at[0, 0].set(qs)
            pc = jnp.full((1, KC), (1 - qc) / (KC - 1)).at[0, 0].set(qc)
            tr = SimpleNamespace(r=jnp.array([r]), ps=ps, pc=pc, x=jnp.zeros((1, 4)), z=jnp.zeros(1), label=jnp.zeros(1))
            rep_pic = bool(pmb.picture(SimpleNamespace(tr=tr), bc, True)[0][0])
            pb = SC.PlanBelief(cen=jnp.zeros((1, 2)), lam=jnp.zeros(1), nd=jnp.zeros(1), ld_s=jnp.zeros(1) - 9.0,
                               ld_c=jnp.zeros(1) - 9.0, tx=jnp.zeros((1, 2)), tr=jnp.array([r]), tm=jnp.ones(1),
                               tdet=jnp.zeros(1), tl_s=SC._logit(jnp.array([qs])), tl_c=SC._logit(jnp.array([qc])),
                               ts2=jnp.full((1, KS), 1e-4), tshape=jnp.zeros(1, jnp.int32), tvv=jnp.zeros((1, KS)),
                               tps=ps, tz=jnp.zeros(1))
            TP, FP, _ = SC.qhat_terms(pb, sp)
            assert abs(float(TP + FP) - float(rep_pic)) < 1e-4, (r, qs, qc)
            TPo, FPo, _ = SC.qhat_terms(pb, old)
            n_diff += int(abs(float(TPo + FPo) - float(rep_pic)) > 1e-4)
    assert n_diff > 0          # the old rule disagreed with the picture on some of these tracks


def _areas(order, jobs, t_max, e_ref, p_idle):
    """auc + auc_e (batch.score's definitions: mean of Q over [0, t_max]; mean of Q over the energy axis [0, e_ref]
    with the final picture held) for jobs (gain, T, P) done in `order`, each gain counted when its job completes."""
    t = np.linspace(0, t_max, 3001)
    q, E = np.zeros_like(t), np.zeros_like(t)
    t0, e0, q0 = 0.0, 0.0, 0.0
    for k in order:
        g, T, P = jobs[k]
        m = (t >= t0) & (t < t0 + T)
        q[m], E[m] = q0, e0 + P * (t[m] - t0) / 3600.0
        t0, e0, q0 = t0 + T, e0 + P * T / 3600.0, q0 + g
    m = t >= t0
    q[m], E[m] = q0, e0 + p_idle * (t[m] - t0) / 3600.0
    eb = np.linspace(0, e_ref, 2001)
    return q.mean() + np.interp(eb, np.maximum.accumulate(E), q, left=0.0, right=q[-1]).mean()


def test_anytime_index_orders_jobs_like_the_headline():
    """score_form 1: ranking sequences by gain / seq_cost (time as a fraction of the mission + energy as a fraction of
    the headline's energy axis) is the order that maximises auc + auc_e (exchange argument; Smith 1956, WSPT), here a
    slow frugal job against a fast power-hungry one, where ranking by time alone picks the worse order."""
    t_max, e_ref = 300.0, 20.0
    jobs = [(0.10, 40.0, 450.0), (0.09, 60.0, 60.0)]        # (gain, duration s, power W)
    idx = []
    for g, T, P in jobs:
        cost, e = SC.seq_cost(T, T, 1.0, 0.0, P, 0.0, 0.0, t_max, e_ref, 1.0)
        idx.append(g / float(cost))
    best = [0, 1] if idx[0] > idx[1] else [1, 0]
    assert _areas(best, jobs, t_max, e_ref, 50.0) > _areas(best[::-1], jobs, t_max, e_ref, 50.0)
    t_only = [g / T for g, T, _ in jobs]
    assert (t_only[0] > t_only[1]) != (idx[0] > idx[1])


def test_standoff_minimises_time_to_identify():
    """standoff_time: with the ASV night camera's shape curve (identification falls from 1.0 at 1.5 m to ~0.4 at 10 m,
    plan/tables.py), the single-look peak is the nearest bin, but a few looks from 3-6 m identify sooner than driving
    in to 1.5 m. The chosen range is the argmin of looks-needed time minus travel saved."""
    tab = _tab(pd=0.79, r_max=150.0)
    r = tab.r_grid
    ps = jnp.clip(0.25 + 0.75 / (1 + jnp.exp((r - 6.5) / 1.6)), 0.0, 1.0)
    pc = jnp.clip(0.17 + 0.83 / (1 + jnp.exp((r - 25.0) / 6.0)), 0.0, 1.0)
    tab = tab._replace(p_shape=jnp.broadcast_to(ps[None, :, None, None], tab.pd.shape),
                       p_colour=jnp.broadcast_to(pc[None, :, None, None], tab.pd.shape),
                       pd=tab.pd.at[:, 0].set(0.0))
    peak = float(SC.standoff_range(tab, SC.SchedParams(), 2.0, 0.5))
    sp = SC.SchedParams(standoff_time=True, id_q=0.9)
    rs = float(SC.standoff_range(tab, sp, 2.0, 0.5))
    assert peak < 2.0 and 2.5 < rs < 8.0, (peak, rs)
    need = lambda K: float(SC._logit(0.9) - SC._logit(1.0 / K))
    rate = lambda p, K: 0.79 * np.asarray(SC._kl(p, K)) / 0.5
    t = np.maximum(need(SC.KS) / rate(ps, SC.KS), need(SC.KC) / rate(pc, SC.KC)) - np.asarray(r) / 2.0
    assert abs(rs - float(r[1:][np.argmin(t[1:])])) < 1e-4


def test_seq_cost_energy_model_and_interior_speed():
    """A hold draws no propulsion; with the energy axis priced the cheapest transit speed per metre is interior
    (hotel / v against prop v^2); with time only it is the fastest. ASV hull numbers (platform.specs.hull_asv)."""
    _, e_hold = SC.seq_cost(10.0, 0.0, 1.0, 0.0, 50.0, 400.0, 15.0, 300.0, 20.0, 1.0)
    np.testing.assert_allclose(float(e_hold), 50.0 * 10.0 / 3600.0, rtol=1e-6)
    sp_ = np.linspace(0.2, 1.0, 17)
    per_m = lambda w: np.array([float(SC.seq_cost(1.0 / (2.0 * s), 1.0 / (2.0 * s), s, 0.0, 50.0, 400.0, 15.0, 300.0,
                                                  20.0, w)[0]) for s in sp_])
    assert np.argmin(per_m(0.0)) == len(sp_) - 1
    s_star = sp_[np.argmin(per_m(1.0))]
    assert 0.4 < s_star < 0.95, s_star


def _geo(rov=True, sweep=0.72):
    return SC.RollGeo(psi0=jnp.asarray(0.3), v0=jnp.asarray(0.0), yaw_rate=jnp.asarray(0.8), a_max=jnp.asarray(0.3),
                      is_rov=jnp.asarray(1.0 if rov else 0.0), r_look=jnp.asarray(2.0), z_look=jnp.asarray(-3.0),
                      z_cell=jnp.asarray(-2.75), sweep_w=jnp.asarray(sweep if rov else 0.0),
                      slots={"cam": (0.0, 0.0, 0.0, -jnp.pi / 2, jnp.pi / 2, 0.35),
                             "fixedcam": (0.0, 0.0, 0.0, 0.0, 0.0, 0.35)})


def test_exec_gaze_command_is_the_rollout_gaze():
    """exec_gaze: the executed gaze (gaze_point at t = epoch_s from the current yaw) is the gaze the hold rollout
    scores at the end of the epoch; an ASV hold keeps its heading; an interest point closer than 1 m falls back to the
    look-ahead (before: a level look 10 m ahead that the rollout never modelled)."""
    g = _geo()
    p = jnp.array([5.0, 5.0])
    gxy, gz = SC.gaze_point(g, p, g.psi0, 0, True, p, -3.0, 4.0)
    az = float(jnp.arctan2(gxy[1] - p[1], gxy[0] - p[0]))
    np.testing.assert_allclose(az, float(SC._wrapa(g.psi0 + g.sweep_w * 4.0)), atol=1e-5)
    np.testing.assert_allclose(float(jnp.linalg.norm(gxy - p)), 2.0, rtol=1e-5)
    assert float(gz) == -3.0
    ga = _geo(rov=False)
    gxy, _ = SC.gaze_point(ga, p, ga.psi0, 0, True, p, 0.3, 4.0)
    np.testing.assert_allclose(float(jnp.arctan2(gxy[1] - p[1], gxy[0] - p[0])), 0.3, atol=1e-5)
    gxy, gz = SC.gaze_point(g, p, 0.0, 1, False, p + jnp.array([0.5, 0.0]), -1.0, 0.0)   # interest too close
    np.testing.assert_allclose(np.asarray(gxy), [7.0, 5.0], atol=1e-5)


def test_slot_look_respects_mount_limits_and_vfov_cuts_pd():
    """A fixed camera looks along the hull whatever the gaze; a tilt camera reaches the gaze elevation. With the
    filter's vertical-FOV factor a level boresight at 1 m altitude gives a seabed cell 1.5 m ahead almost no pD, while
    the tilted boresight keeps the table's pD (before, the rollout assumed tilt to every target)."""
    g = _geo()
    g = g._replace(slots={**g.slots, "pancam": (0.0, -np.pi / 4, np.pi / 4, -np.pi / 2, np.pi / 2, 0.35)})
    p = jnp.zeros(2)
    gxy, gz = jnp.array([0.0, 2.0]), jnp.asarray(-2.0)
    b_fix, el_fix, _, _ = SC._slot_look(g, "fixedcam", p, -1.0, 0.0, gxy, gz)
    b_pan, _, _, _ = SC._slot_look(g, "pancam", p, -1.0, 0.0, gxy, gz)
    b_cam, el_cam, _, _ = SC._slot_look(g, "cam", p, -1.0, np.pi / 2, gxy, gz)     # ROV: hull yawed to the gaze
    assert abs(float(b_fix)) < 1e-6 and abs(float(el_fix)) < 1e-6
    np.testing.assert_allclose(float(b_pan), np.pi / 4, atol=1e-5)
    np.testing.assert_allclose(float(b_cam), np.pi / 2, atol=1e-5)
    np.testing.assert_allclose(float(el_cam), np.arctan2(-1.0, 2.0), atol=1e-5)
    tab = _tab(pd=0.6)
    pb = _pb()._replace(cen=jnp.array([[1.5, 0.0]]), lam=jnp.array([1.0]), nd=jnp.zeros(1), ld_s=jnp.zeros(1),
                        ld_c=jnp.zeros(1))
    sp = SC.SchedParams(exec_gaze=True)
    lam_after = []
    for el in (0.0, float(np.arctan2(-1.75, 1.5))):
        upd = SC._look_slot(pb, p, 0, tab, False, -1.0, (0.0, el, 0.35, -2.75), sp, 1.0, 1.0, 1.0)
        lam_after.append(float(upd(pb.lam, pb.nd, pb.ld_s, pb.ld_c, pb.tm, pb.tdet, pb.tl_s, pb.tl_c, pb.ts2)[0][0]))
    assert lam_after[0] > 0.95 and lam_after[1] < 0.45, lam_after


def test_travel_turns_then_accelerates():
    """exec_motion: an ASV facing away first turns (it makes way from 60 deg off), then accelerates at a_max; an ROV
    translates at once but still accelerates. Before, both moved at commanded speed from t = 0."""
    ga, gr = _geo(rov=False), _geo(rov=True)
    v = 1.2
    t_d = (np.pi - np.pi / 3) / 0.8
    s_asv, T_asv = SC._travel(ga, 20.0, v, 0.0, 0.0, jnp.pi, 2.0)
    assert float(s_asv) < 1e-6 and 2.0 < t_d
    s_asv, _ = SC._travel(ga, 20.0, v, 0.0, 0.0, jnp.pi, 4.0)
    np.testing.assert_allclose(float(s_asv), 0.5 * 0.3 * (4.0 - t_d) ** 2, rtol=1e-4)
    s_rov, T_rov = SC._travel(gr, 20.0, v, 0.0, 0.0, jnp.pi, 2.0)
    np.testing.assert_allclose(float(s_rov), 0.5 * 0.3 * 4.0, rtol=1e-5)
    np.testing.assert_allclose(float(T_rov), v / 0.3 + (20.0 - 0.5 * v * v / 0.3) / v, rtol=1e-5)
    assert float(T_asv) > float(T_rov)


def test_roll_predict_is_the_filters_lam_step():
    """roll_predict: the rollout's undetected-intensity step is pmb.predict's (4-neighbour diffusion at move_speed with
    reflective edges, births at birth_rate): mass is conserved up to births and a cleared cell refills from its
    neighbours, as it does in the filter between looks."""
    from lumen.belief import pmb
    bc = pmb.BeliefCfg()
    gy, gx, cell, dt = 5, 6, 8.0, 2.0
    lam = jnp.full(gy * gx, 0.3).at[2 * gx + 3].set(0.0)
    out = SC._predict_lam(lam, (gy, gx, cell, bc.move_speed, bc.birth_rate), dt)
    np.testing.assert_allclose(float(out.sum()), float(lam.sum()) + bc.birth_rate * cell * cell * dt * gy * gx, rtol=1e-5)
    kd = min(0.24, bc.move_speed * dt / cell)
    np.testing.assert_allclose(float(out[2 * gx + 3]), kd * 0.3 + bc.birth_rate * cell * cell * dt, rtol=1e-5)


def test_hull_heading_and_brake_follow_robot_step():
    """exec_gaze: the hull (an ROV's camera azimuth) turns toward its gaze at the yaw-rate limit, so a look behind is
    not instant. exec_motion with brake_L: the last brake_L m follow robot.step's brake, an exponential approach, and
    arrival (0.5 m short) takes brake_L / v * ln(brake_L / 0.5) after the brake starts."""
    g = _geo()
    np.testing.assert_allclose(float(SC._hull_heading(g, 0.0, 3.0, 1.0)), 0.8, atol=1e-6)
    np.testing.assert_allclose(float(SC._hull_heading(g, 0.0, 0.5, 1.0)), 0.5, atol=1e-6)
    np.testing.assert_allclose(float(SC._hull_heading(g, 3.0, -3.0, 0.1)), 3.08, atol=1e-6)    # turns the short way
    gb = g._replace(brake_L=1.44)
    v = 0.72
    s0, T0 = SC._travel(g, 10.0, v, 0.0, v, 0.0, 5.0)
    s1, T1 = SC._travel(gb, 10.0, v, 0.0, v, 0.0, 5.0)
    np.testing.assert_allclose(float(s1), float(s0), rtol=1e-6)                     # cruising: brake not reached
    np.testing.assert_allclose(float(T1), (10.0 - 1.44) / v + 1.44 / v * np.log(1.44 / 0.5), rtol=1e-5)
    s_end, _ = SC._travel(gb, 10.0, v, 0.0, v, 0.0, 100.0)
    assert 9.99 < float(s_end) <= 10.0
    s_mid, _ = SC._travel(gb, 10.0, v, 0.0, v, 0.0, (10.0 - 1.44) / v + 2.0)
    np.testing.assert_allclose(float(s_mid), 10.0 - 1.44 * np.exp(-2.0 * v / 1.44), rtol=1e-5)


def test_id_mix_weights_identity_evidence_by_map_confidence():
    """id_mix: the expected log-odds gain of a track's MAP class per look is KL x P(MAP is the true class): an
    unidentified track (MAP confidence 0.3) gains 0.3x the evidence; a confident one (0.99) nearly all; off = old."""
    tab = _tab(pd=0.6)
    p = jnp.zeros(2)
    gains = {}
    for mix in (False, True):
        sp = SC.SchedParams(exec_gaze=True, id_mix=mix)
        out = []
        for q in (0.3, 0.99):
            pb = _pb()._replace(tl_s=jnp.full(3, SC._logit(q)), tl_c=jnp.full(3, SC._logit(q)))
            upd = SC._look_slot(pb, p, 0, tab, False, 0.0, (0.0, 0.0, 0.35, 0.0), sp, 1.0, 1.0, 1.0)
            res = upd(pb.lam, pb.nd, pb.ld_s, pb.ld_c, pb.tm, pb.tdet, pb.tl_s, pb.tl_c, pb.ts2)
            out.append(float(res[6][0] - pb.tl_s[0]))
        gains[mix] = out
    assert gains[False][0] > 0
    np.testing.assert_allclose(gains[True][0], 0.3 * gains[False][0], rtol=1e-4)
    np.testing.assert_allclose(gains[True][1], 0.99 * gains[False][1], rtol=1e-4)


def test_energy_price_prefers_the_cheaper_option_at_equal_gain():
    """e_price: at equal predicted gain the cheaper option (lamp 0.25 vs 1.0) scores higher; the price scales with the
    quality rate so far (q0 / t) and is zero when e_price = 0 (old behaviour)."""
    sp = SC.SchedParams(e_price=1.0, e_ref=30.0)
    pr = float(SC.energy_price(sp, 0.05, 600.0, 1200.0))
    np.testing.assert_allclose(pr, 1200.0 / 60.0 * 0.05 / 600.0, rtol=1e-6)
    T = 30.0
    e = lambda lev: SC.seq_cost(T, T, 0.8, lev, 20.0, 85.0, 30.0, 1200.0, 1.0, 0.0)[1]
    gain = 0.002
    assert gain - pr * e(0.25) / T > gain - pr * e(1.0) / T
    assert float(SC.energy_price(SC.SchedParams(e_ref=30.0), 0.05, 600.0, 1200.0)) == 0.0
    assert float(SC.energy_price(sp, 0.10, 600.0, 1200.0)) > pr


def test_hold_keep_commands_the_heading_the_rollout_assumes():
    """hold_keep: robot.step yaws an ASV toward its goal, so goal = own position (old hold) yaws it to atan2(0, 0) = 0.
    The hold command is speed 0 toward a point ahead on the current heading; a far goal is untouched."""
    me, yaw = jnp.array([10.0, 10.0]), 2.0
    g, v = SC.hold_command(me, me, True, yaw, 0.7)
    assert float(v) == 0.0
    np.testing.assert_allclose(float(jnp.arctan2(g[1] - me[1], g[0] - me[0])), yaw, atol=1e-6)
    g2, v2 = SC.hold_command(me, me + jnp.array([0.5, 0.0]), False, yaw, 0.7)      # arrived goal: also kept
    assert float(v2) == 0.0
    g3, v3 = SC.hold_command(me, me + jnp.array([5.0, 0.0]), False, yaw, 0.7)
    np.testing.assert_allclose(np.asarray(g3), [15.0, 10.0])
    np.testing.assert_allclose(float(v3), 0.7, rtol=1e-6)


def test_nav_q_drift_grows_with_distance_and_lowers_qloc():
    """nav_q: a dead-reckoning rollout adds nav_drift^2 dt v per metre moved to the frame variance, which enters the
    picture's localisation term; a hold adds none; off = old."""
    g = _geo()._replace(nav_dr=0.05 ** 2 * 0.5)
    tab = _tab(pd=0.0)
    tabs = {"cam": (tab, False, -jnp.pi / 2, jnp.pi / 2, -1.0)}
    pb = _pb()._replace(ts2=jnp.full((3, SC.KS), 0.05), tl_s=jnp.full(3, 3.0), tl_c=jnp.full(3, 3.0), tr=jnp.ones(3))
    out = {}
    for nq in (False, True):
        sp = SC.SchedParams(exec_gaze=True, nav_q=nq, d0=1.5, seg_max_s=30.0)
        for hold in (False, True):
            pbe = SC._segment_x(pb, jnp.zeros(2), jnp.array([20.0, 0.0]), jnp.array([20.0, 0.0]), -3.0, 0, 0, tabs, sp,
                                0.5, hold, (1.0, 1.0), (1.0, 1.0), 0.5, g, 0.0, 0.5)[0]
            out[(nq, hold)] = (float(pbe.nav_var), float(SC.qhat_terms(pbe, sp)[0]))
    assert out[(False, False)][0] == 0.0 and out[(True, True)][0] == 0.0
    np.testing.assert_allclose(out[(True, False)][0], 0.05 ** 2 * 0.5 * 0.5 * 15.0, rtol=0.05)   # 15 m in 30 s
    assert out[(True, False)][1] < out[(False, False)][1]


def test_lumen_defaults_are_the_tagged_method_and_the_tuning_default():
    """compare.method gives lumen its mechanisms on and its tuned dev knobs; tune.configs evaluates that default first
    ({}), and its grid contains every default value (so the re-tune can only move away from it on evidence)."""
    from lumen.belief.pmb import BeliefCfg
    from lumen.run import compare as CP, suites, tune
    from lumen.world import gen
    for d, cfg in (("asv", gen.ASV_CFG), ("rov", gen.ROV_CFG)):
        _, p, _ = CP.method("lumen", d, suites.real_suite(d), BeliefCfg(), cfg, suites.real_robot(d), 300.0)
        assert p.exec_gaze and p.exec_motion and p.roll_predict and p.id_mix and p.hold_keep and p.e_price == 1.0
        assert not p.nav_q and p.score_form == 0 and p.speed_opts == ()
        grid = dict(tune.GRIDS["lumen"])
        if d == "rov":
            grid.update({k: v for k, v in tune.ROV_OVERRIDE.items() if k in grid})
        for k, v in CP.LUMEN_DEFAULTS[d].items():
            assert getattr(p, k) == v and v in grid[k]
        assert tune.configs("lumen", 8, np.random.default_rng(0), d)[0] == {}


def test_roll_beam_uses_the_filters_in_beam_table_gate_and_colour_modes():
    """roll_beam: a pitched sonar (-25 deg, +-10 deg beam, 1.75 m over the seabed) sees a seabed track 10 m out at 50 deg
    azimuth inside its sensor-frame beam (the filter's vfov_gate), which the old world-frame factor cut to ~0; its pD is
    the in-beam table mixed over the track's colour modes (grey 0.8, black 0.2, P(black) 0.5 -> 0.5), not the
    seabed-gated table (0.3). roll_beam False keeps the old rollout."""
    el_b, half_v, z_s = float(np.deg2rad(-25.0)), float(np.deg2rad(10.0)), 1.75
    az = np.deg2rad(50.0)
    v = np.array([10 * np.cos(az), 10 * np.sin(az), -z_s]) @ np.asarray(SC.beam_rot(0.0, el_b))
    assert abs(np.arctan2(v[2], np.hypot(v[0], v[1]))) < half_v          # inside the beam in the sensor frame
    tab = _tab(pd=0.3)
    tab = tab._replace(pd_beam=jnp.full_like(tab.pd, 0.8), pd_nom=jnp.full_like(tab.pd, 0.8), pd_dark=jnp.full_like(tab.pd, 0.2))
    pb = _pb()._replace(tx=jnp.array([[10 * np.cos(az), 10 * np.sin(az)], [40.0, 0.0], [40.0, 0.0]]),
                        tz=jnp.zeros(3), tdark=jnp.full(3, 0.5))
    p = jnp.zeros(2)
    tdet = {}
    for rb in (False, True):
        sp = SC.SchedParams(exec_gaze=True, roll_beam=rb)
        upd = SC._look_slot(pb, p, 0, tab, False, z_s, (0.0, el_b, half_v, 0.0), sp, 1.0, 1.0, 1.0)
        tdet[rb] = float(upd(pb.lam, pb.nd, pb.ld_s, pb.ld_c, pb.tm, pb.tdet, pb.tl_s, pb.tl_c, pb.ts2)[5][0])
    assert tdet[False] < 0.02, tdet
    np.testing.assert_allclose(tdet[True], 0.5, rtol=1e-4)
    # roll_colour False: in-beam table (0.8) and gate, no colour modes
    sp = SC.SchedParams(exec_gaze=True, roll_beam=True, roll_colour=False)
    upd = SC._look_slot(pb, p, 0, tab, False, z_s, (0.0, el_b, half_v, 0.0), sp, 1.0, 1.0, 1.0)
    np.testing.assert_allclose(float(upd(pb.lam, pb.nd, pb.ld_s, pb.ld_c, pb.tm, pb.tdet, pb.tl_s, pb.tl_c, pb.ts2)[5][0]), 0.8,
                               rtol=1e-4)


def test_losmix_rollout_follows_the_filters_persistent_occlusion():
    """With the filter's persistent-occlusion state (Tracks.pb -> PlanBelief.tpb) a look sees a track with (1 - pb) pD'
    and the m looks of one point share the blockage (miss = pb + (1 - pb)(1 - pD')^m); pb relaxes to the pose's
    believed-LOS prior with lateral displacement from the plan pose. tpb None (model off) = the independent model."""
    tab = _tab(pd=0.5)
    sp = SC.SchedParams(exec_gaze=True)
    look = (0.0, 0.0, 0.35, 0.0)
    pb = _pb()._replace(tz=jnp.zeros(3), p0=jnp.zeros(2))
    run = lambda pb, p, vis, m: SC._look_slot(pb, p, 0, tab, False, 0.0, look, sp, 1.0, vis, m)(
        pb.lam, pb.nd, pb.ld_s, pb.ld_c, pb.tm, pb.tdet, pb.tl_s, pb.tl_c, pb.ts2)
    off = run(pb, jnp.zeros(2), jnp.ones(3), 4.0)
    on0 = run(pb._replace(tpb=jnp.zeros(3)), jnp.zeros(2), jnp.ones(3), 4.0)
    np.testing.assert_allclose(on0[4], off[4], rtol=1e-6)          # pb = 0 and clear LOS: same as before
    blk = run(pb._replace(tpb=jnp.full(3, 0.6)), jnp.zeros(2), jnp.ones(3), 4.0)
    np.testing.assert_allclose(blk[4], 0.6 + 0.4 * 0.5 ** 4, rtol=1e-5)
    np.testing.assert_allclose(blk[5], 4 * 0.4 * 0.5, rtol=1e-5)
    # far across the bearing the blockage decorrelates to the pose's prior (LOS 1 -> pb 0)
    far = run(pb._replace(tpb=jnp.full(3, 0.6)), jnp.array([0.0, 6.0]), jnp.ones(3), 1.0)
    assert float(far[5][0]) > 0.45


def test_roll_mart_values_looks_by_the_report_threshold_not_by_log_odds_growth():
    """roll_mart: equal expected evidence (+2 log-odds) is worth ~0 to a track already at q 0.98, most to one just
    under the report threshold (0.35), and little to one far below it; with no evidence the picture terms equal the
    old ones. Old form: every track's log-odds grow by the evidence."""
    q0 = jnp.array([0.98, 0.30, 0.05])
    l0 = SC._logit(q0)
    base = _pb()._replace(tr=jnp.ones(3), tm=jnp.zeros(3), ts2=jnp.full((3, SC.KS), 1e-4), tl_c=jnp.full(3, 9.0),
                          tl0_c=jnp.full(3, 9.0), tl_s=l0, tl0_s=l0, nd=jnp.zeros(5), lam=jnp.zeros(5))
    gains = {}
    for mart in (False, True):
        sp = SC.SchedParams(roll_mart=mart, report_rq=0.35)
        tp0 = []
        for k in range(3):
            one = lambda pb: SC.qhat_terms(pb._replace(tr=jnp.zeros(3).at[k].set(1.0)), sp)[0]
            tp0.append(float(one(base._replace(tl_s=l0 + 2.0)) - one(base)))
        gains[mart] = tp0
    g = gains[True]
    assert abs(g[0]) < 0.01 and g[1] > g[2] > 0 and g[1] > 0.1, g
    assert gains[False][1] > g[1]                     # deterministic growth promised more
    sp0, sp1 = SC.SchedParams(), SC.SchedParams(roll_mart=True)
    np.testing.assert_allclose(np.array(SC.qhat_terms(base, sp1)), np.array(SC.qhat_terms(base, sp0)), rtol=1e-5)


def test_losmix_also_applies_to_the_legacy_rollout_hernandez_uses():
    """The non-exec_gaze rollout (hernandez's GOSPA planner) reads the same (1 - pb) and shared-blockage miss."""
    tab = _tab(pd=0.5)
    tabs = {"cam": (tab, False, -1.0, 1.0, 0.0)}
    pb = _pb()._replace(tz=jnp.zeros(3), p0=jnp.zeros(2))
    sp = SC.SchedParams()
    off = SC._look(pb, jnp.zeros(2), 0.0, 0, tabs, sp, 1.0, 1.0, jnp.ones(3), m=4.0)
    blk = SC._look(pb._replace(tpb=jnp.full(3, 0.6)), jnp.zeros(2), 0.0, 0, tabs, sp, 1.0, 1.0, jnp.ones(3), m=4.0)
    np.testing.assert_allclose(off.tm, 0.5 ** 4, rtol=1e-5)
    np.testing.assert_allclose(blk.tm, 0.6 + 0.4 * 0.5 ** 4, rtol=1e-5)


def test_roll_ball_uses_the_filters_per_report_row():
    """roll_ball: a track whose MAP shape is not a ball gains the evidence of the BALL row (what the filter applies per
    detection), not of its own row."""
    import lumen.world.catalog as CC
    tab = _tab(pd=0.5)
    ps = jnp.full_like(tab.p_shape, 0.3).at[CC.BALL].set(0.6)
    tab = tab._replace(p_shape=ps)
    other = (CC.BALL + 1) % SC.KS
    pb = _pb()._replace(tz=jnp.zeros(3), tshape=jnp.full(3, other, jnp.int32))
    out = {}
    for rb in (False, True):
        sp = SC.SchedParams(exec_gaze=True, roll_ball=rb)
        upd = SC._look_slot(pb, jnp.zeros(2), 0, tab, False, 0.0, (0.0, 0.0, 0.35, 0.0), sp, 1.0, 1.0, 1.0)
        out[rb] = float(upd(pb.lam, pb.nd, pb.ld_s, pb.ld_c, pb.tm, pb.tdet, pb.tl_s, pb.tl_c, pb.ts2)[6][0])
    np.testing.assert_allclose(out[False], 0.5 * float(SC._kl(0.3, SC.KS)), rtol=1e-4)
    np.testing.assert_allclose(out[True], 0.5 * float(SC._kl(0.6, SC.KS)), rtol=1e-4)


def test_hernandez_gets_the_shared_scheduler_fixes():
    """Fairness: the published baseline runs with every piece of shared scheduler infrastructure lumen has (rollout =
    execution: exec_gaze, exec_motion, roll_predict; the ASV hold command fix hold_keep), and keeps its own objective
    (expected GOSPA, fixed headlamp) without lumen's objective-specific flags (id_mix, e_price)."""
    from lumen.belief.pmb import BeliefCfg
    from lumen.run import compare as CP, suites
    from lumen.world import gen
    assert set(CP.SCHED_SHARED) == {"exec_gaze", "exec_motion", "roll_predict", "hold_keep"}
    for d, cfg in (("asv", gen.ASV_CFG), ("rov", gen.ROV_CFG)):
        args = (d, suites.real_suite(d), BeliefCfg(), cfg, suites.real_robot(d), 300.0)
        _, h, _ = CP.method("hernandez", *args)
        _, lu, _ = CP.method("lumen", *args)
        for k, v in CP.SCHED_SHARED.items():
            assert getattr(h, k) == v and getattr(lu, k) == v, (d, k)
        assert h.obj == 1 and h.fixed_level == 3 and h.gospa_c == h.d0
        assert not h.id_mix and h.e_price == 0.0 and not h.nav_q


def _pb_cv(v=(0.5, 0.0), vv=0.04, c=0.0, q=0.0, tau=1e9, s2=0.25):
    NB = 3
    return _pb()._replace(tx=jnp.array([[5.0, 0.0], [3.0, -0.5], [4.0, 0.0]]), tv=jnp.tile(jnp.asarray(v), (NB, 1)),
                          ts2=jnp.full((NB, SC.KS), s2), tvv=jnp.full((NB, SC.KS), vv), tc=jnp.full((NB, SC.KS), c),
                          tq=jnp.full(SC.KS, q), ta=jnp.asarray(tau), tr=jnp.full(NB, 0.9))


def test_roll_motion_constant_velocity_track():
    """roll_motion on a constant-velocity track (no fixes, tau -> inf, no process noise): after n rollout points
    spanning T the mean has moved v T and the position variance is s2 + vv T^2 for any n; the old rule gave
    s2 + vv T^2 / n and a mean that never moved."""
    tabs = {"cam": (_tab(pd=0.0), False, -1.0, 1.0, 0.0)}           # no detections: pure prediction
    T, s2, vv = 40.0, 0.25, 0.04
    for n in (4, 8, 16):
        new, old = _pb_cv(), _pb_cv()
        for _ in range(n):
            new = SC._look(new, jnp.zeros(2), 0.0, 0, tabs, SC.SchedParams(roll_motion=True), T / n)
            old = SC._look(old, jnp.zeros(2), 0.0, 0, tabs, SC.SchedParams(), T / n)
        np.testing.assert_allclose(np.asarray(new.tx[0]), [5.0 + 0.5 * T, 0.0], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(np.asarray(new.ts2[0]), s2 + vv * T ** 2, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(old.ts2[0]), s2 + vv * T ** 2 / n, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(old.tx[0]), [5.0, 0.0])


def test_roll_motion_is_the_filters_predict_and_update():
    """With the filter's OU velocity (tau 60 s, process noise, a pos-vel covariance) the rollout's coarse steps track
    pmb.predict's 0.5 s steps (mean within 0.5 %, the filter's Euler F; covariance within 2 % over 30 s in 8 points: the rollout step is the
    exact OU discretisation), and an expected fix updates
    (p, c, v) as pmb._ck_update does with R / (m pD)."""
    from lumen.belief import pmb
    from lumen.belief.pmb import BeliefCfg
    bc = BeliefCfg()
    q = float((np.asarray(bc.v_shape) ** 2 * 2.0 / bc.v_decay_tau)[3])
    pb = _pb_cv(vv=0.09, c=0.05, q=q, tau=bc.v_decay_tau)
    for _ in range(8):
        pb = SC.roll_motion_step(pb, 30.0 / 8)
    ck = jnp.stack([jnp.full((1, SC.KS), 0.25), jnp.full((1, SC.KS), 0.05), jnp.full((1, SC.KS), 0.09)], -1)
    x, vel = 5.0, 0.5
    for _ in range(60):
        ck = pmb._ck_predict(ck, bc, 0.5)
        a = np.exp(-0.5 / bc.v_decay_tau)
        x, vel = x + 0.5 * vel, a * vel           # pmb.predict's F
    np.testing.assert_allclose(float(pb.tx[0, 0]), x, rtol=5e-3)        # exact OU mean vs the filter's 0.5 s Euler F
    np.testing.assert_allclose(float(pb.tv[0, 0]), vel, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(pb.ts2[0, 3]), np.asarray(ck[0, 3, 0]), rtol=0.02)
    np.testing.assert_allclose(np.asarray(pb.tc[0, 3]), np.asarray(ck[0, 3, 1]), rtol=0.02)
    np.testing.assert_allclose(np.asarray(pb.tvv[0, 3]), np.asarray(ck[0, 3, 2]), rtol=0.02)
    # expected fix: m pD = 2 fixes of variance R
    R = 0.3
    p0 = pb.ts2
    upd = SC.roll_motion_fix(pb, p0 / (1.0 + 2.0 * p0 / R))
    ref = pmb._ck_update(jnp.stack([pb.ts2[0], pb.tc[0], pb.tvv[0]], -1)[None], jnp.full(1, R / 2.0))[0]
    np.testing.assert_allclose(np.asarray(upd.tc[0]), np.asarray(ref[:, 1]), rtol=1e-4)
    np.testing.assert_allclose(np.asarray(upd.tvv[0]), np.asarray(ref[:, 2]), rtol=1e-4)


def test_roll_motion_gaze_follows_the_predicted_track():
    """A narrow camera (pD only in the on-axis angle bin) watching a track crossing at 4 m/s: with roll_motion the track
    moves in the rollout and the gaze aims at its predicted mean at each look (itr = its index), so it stays in the beam
    as a stationary track would; a gaze held on the plan-time position (itr = -1) loses it."""
    tab = _tab(pd=0.4)
    tab = tab._replace(pd=tab.pd.at[:, :, 1:, :].set(0.0))
    tabs = {"cam": (tab, False, -1.0, 1.0, 0.0)}
    pb = _pb_cv(v=(0.0, 4.0), vv=0.0)
    out = {}
    for rm, itr in ((False, 0), (True, 0), (True, -1)):   # robot stays (goal = its position; a hold would sweep), 2 s
        sp = SC.SchedParams(roll_motion=rm, exec_motion=True)
        pbo, *_ = SC._segment_x(pb, jnp.zeros(2), jnp.zeros(2), pb.tx[0], 0.0, 1, 0, tabs, sp, 0.5, False,
                                (1.0, 1.0), (1.0, 1.0), 0.5, _geo(), jnp.asarray(0.0), jnp.asarray(0.0), itr=itr)
        out[(rm, itr)] = float(pbo.tdet[0])
        if rm:
            np.testing.assert_allclose(np.asarray(pbo.tx[0]), [5.0, 8.0], rtol=1e-4)
    np.testing.assert_allclose(out[(True, 0)], out[(False, 0)], rtol=1e-5)
    assert out[(True, -1)] < 0.6 * out[(True, 0)], out
