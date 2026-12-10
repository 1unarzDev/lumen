"""Teams: comms channel (truth side), message fusion without double counting, contacts, N = 1 equivalence."""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lumen.belief import pmb
from lumen.belief import team as BT
from lumen.world import comms as CM
from lumen.world import gen


# ------------------------------------------------------------------------------------------------ channel
def test_loss_rises_with_range_and_is_total_beyond_max():
    c = CM.WL_M64
    d = jnp.array([1.0, 50.0, 150.0, 170.0, 199.0, 201.0, 1000.0])
    p = np.asarray(CM.p_loss(c, d))
    assert np.all(np.diff(p) >= -1e-7)
    assert abs(p[0] - c.per0) < 0.02
    assert p[-2] == 1.0 and p[-1] == 1.0


def test_arbitration_respects_epoch_airtime():
    c = CM.WL_M64                       # 64 bit/s: a 4 s epoch carries 230 bits after the guard time
    want = jnp.array([True, True, True])
    hdr = jnp.full(3, float(BT.HDR_BITS))
    sent, n, bits, t0 = CM.arbitrate(c, want, hdr, BT.TRK_BITS, jnp.array([3, 3, 3]), jnp.array([0.0, 2.0, 1.0]), 4.0)
    sent, n, bits = np.asarray(sent), np.asarray(n), np.asarray(bits)
    assert bits.sum() <= 64 * 4 * 0.9 + 1e-6
    assert sent[1] and not sent[0]                     # highest priority served first; lowest does not fit
    assert n[1] == 1                                   # 138 + 85 = 223 bits <= 230: one entry fits
    # a fast modem carries everything
    sent2, n2, _, t02 = CM.arbitrate(CM.S2CR_18_34, want, hdr, BT.TRK_BITS, jnp.array([3, 3, 3]), jnp.zeros(3), 4.0)
    assert np.all(np.asarray(sent2)) and np.all(np.asarray(n2) == 3)
    assert np.all(np.asarray(t02) >= 0)


def test_delivery_latency_and_loss():
    c = CM.WL_M64
    pos = jnp.array([[0.0, 0.0, -5.0], [100.0, 0.0, -5.0], [400.0, 0.0, -5.0]])
    sent = jnp.array([True, False, False])
    n = jnp.array([2, 0, 0])
    bits = jnp.array([BT.HDR_BITS + 2 * BT.TRK_BITS, 0.0, 0.0])
    t0 = jnp.zeros(3)
    oks = []
    for s in range(400):
        h, tk, dl = CM.deliver(c, jax.random.PRNGKey(s), pos, sent, n, bits, t0, BT.KM, BT.TRK_BITS,
                               jnp.full(3, float(BT.HDR_BITS)))
        oks.append(np.asarray(h))
    oks = np.array(oks)
    assert not oks[:, 0, 0].any()                      # never to itself
    assert not oks[:, 0, 2].any()                      # 400 m > 200 m max range
    p01 = oks[:, 0, 1].mean()                          # 3 header packets at per0 0.1 -> ~0.73
    assert 0.6 < p01 < 0.85
    assert not oks[:, 1, :].any()                      # robot 1 did not send
    dl = np.asarray(dl)
    expect = float(bits[0]) / 64.0 + 100.0 / 1500.0 + c.proc_s
    assert abs(dl[0, 1] - expect) < 1e-4               # airtime + propagation (0.67 s/km) + processing


# ------------------------------------------------------------------------------------------------ fusion
def _belief_with_track(x, var, r=0.9):
    cfg = gen.ROV_CFG
    bc = pmb.BeliefCfg()
    from lumen.belief.model import MediumEst
    b = pmb.init(cfg, bc, MediumEst(c530=jnp.asarray(0.4), inv_vis=jnp.asarray(0.0), ambient_lux=jnp.asarray(0.0)))
    tr = b.tr
    P = jnp.eye(4).at[0, 0].set(var).at[1, 1].set(var).at[2, 2].set(0.01).at[3, 3].set(0.01)
    tr = tr._replace(r=tr.r.at[0].set(r), x=tr.x.at[0, :2].set(jnp.asarray(x)), P=tr.P.at[0].set(P),
                     label=tr.label.at[0].set(0))
    return b._replace(tr=tr, next_label=jnp.asarray(1, jnp.int32)), bc, cfg


def _msg(b, bc, cfg):
    from lumen.platform.robot import init_state
    from lumen.platform.specs import hull_rov
    rs = init_state(hull_rov(), jnp.array([10.0, 10.0, -5.0]))
    prio = jnp.zeros(bc.nb).at[0].set(1.0)
    m = BT.make_msg(b, bc, cfg, rs, hull_rov(), (jnp.zeros(2), jnp.zeros(2), jnp.zeros(())), prio, True)
    return m


def test_fusion_does_not_double_count():
    """Fusing the same teammate report repeatedly must not shrink the covariance below the smaller of the two
    (CI); a naive Kalman fusion would drive it to zero."""
    ba, bc, cfg = _belief_with_track([20.0, 20.0], 1.0)
    bb, _, _ = _belief_with_track([20.3, 19.8], 0.5)
    m = _msg(bb, bc, cfg)
    ok = jnp.ones(BT.KM, bool)
    b = ba
    vars_ = []
    for _ in range(10):
        b = BT.fuse_msg(b, bc, cfg, m, jnp.asarray(True), ok, 0.0)
        vars_.append(float(b.tr.P[0, 0, 0]))
    vmin = min(1.0, float(m.tP[0, 0, 0]))
    assert vars_[0] < 1.0                              # the report did help
    assert min(vars_) >= 0.95 * vmin                   # ... but repeating it does not count it again
    assert abs(vars_[-1] - vars_[1]) < 0.2 * vmin
    assert int((b.tr.r > 0).sum()) == 1                # associated, not duplicated
    x = np.asarray(b.tr.x[0, :2])
    assert np.all(np.abs(x - np.array([20.15, 19.9])) < 0.3)


def test_fusion_noop_when_not_delivered_and_spawns_new():
    ba, bc, cfg = _belief_with_track([20.0, 20.0], 1.0)
    bb, _, _ = _belief_with_track([50.0, 50.0], 0.5)
    m = _msg(bb, bc, cfg)
    ok = jnp.ones(BT.KM, bool)
    b0 = BT.fuse_msg(ba, bc, cfg, m, jnp.asarray(False), ok, 0.0)
    for a, c in zip(jax.tree.leaves(ba), jax.tree.leaves(b0)):
        assert np.array_equal(np.asarray(a), np.asarray(c))
    b1 = BT.fuse_msg(ba, bc, cfg, m, jnp.asarray(True), ok, 0.0)
    assert int((b1.tr.r > 0).sum()) == 2               # far away: a new track from the teammate
    k = int(np.argmax(np.asarray(b1.tr.seen) & BT.SEEN_TEAM))
    assert float(b1.tr.P[k, 0, 0]) >= float(bb.tr.P[0, 0, 0])
    b2 = BT.fuse_msg(b1, bc, cfg, m, jnp.asarray(True), ok, 0.0)
    assert int((b2.tr.r > 0).sum()) == 2               # a repeated message does not spawn again


def test_frame_error_inflates_shared_tracks():
    ba, bc, cfg = _belief_with_track([20.0, 20.0], 1.0)
    bb, _, _ = _belief_with_track([50.0, 50.0], 0.2)
    m = _msg(bb, bc, cfg)
    ok = jnp.ones(BT.KM, bool)
    b_lo = BT.fuse_msg(ba, bc, cfg, m, jnp.asarray(True), ok, 0.0)
    b_hi = BT.fuse_msg(ba, bc, cfg, m, jnp.asarray(True), ok, 4.0)       # receiver's own frame variance 4 m^2
    k = lambda b: int(np.argmax(np.asarray(b.tr.seen) & BT.SEEN_TEAM))
    assert float(b_hi.tr.P[k(b_hi), 0, 0]) > float(b_lo.tr.P[k(b_lo), 0, 0]) + 3.5


def test_digest_min_fusion_is_idempotent():
    ba, bc, cfg = _belief_with_track([20.0, 20.0], 1.0)
    bb, _, _ = _belief_with_track([20.0, 20.0], 1.0)
    bb = bb._replace(lam=bb.lam.at[:8, :8].multiply(0.05))           # teammate searched a corner
    m = _msg(bb, bc, cfg)
    ok = jnp.ones(BT.KM, bool)
    b1 = BT.fuse_msg(ba, bc, cfg, m, jnp.asarray(True), ok, 0.0)
    b2 = BT.fuse_msg(b1, bc, cfg, m, jnp.asarray(True), ok, 0.0)
    assert float(b1.lam[:8, :8].sum()) < 0.2 * float(ba.lam[:8, :8].sum())
    assert np.allclose(np.asarray(b1.lam), np.asarray(b2.lam))
    assert np.allclose(np.asarray(b1.lam[20:, 20:]), np.asarray(ba.lam[20:, 20:]))   # untouched elsewhere


# ------------------------------------------------------------------------------------------------ contacts
def test_contacts_leave_no_overlap():
    from lumen.platform.robot import init_state
    from lumen.platform.specs import hull_rov
    from lumen.run.team_runner import resolve_contacts
    h = hull_rov()
    old = jax.vmap(lambda p: init_state(h, p))(jnp.array([[0.0, 0, -5], [2.0, 0, -5], [4.0, 0, -5]]))
    new = old._replace(pos=jnp.array([[1.0, 0, -5], [1.1, 0, -5], [4.0, 0, -5]]))
    rad = jnp.full(3, 0.35)
    out, hold = resolve_contacts(old, new, rad, jnp.ones(3, bool))
    p = np.asarray(out.pos)
    d = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(3) * 9
    assert d.min() >= 0.7 - 1e-6
    assert np.asarray(hold)[1]


# ------------------------------------------------------------------------------------------------ N = 1 equivalence
@pytest.mark.skipif(os.environ.get("LUMEN_SLOW", "0") != "1", reason="compiles the full physics twice (LUMEN_SLOW=1)")
def test_team_runner_n1_matches_single_robot():
    from lumen.run.team_runner import equivalence
    assert equivalence("asv", "lumen", seeds=(0,), t_max=12.0, verbose=False) == []


# ------------------------------------------------------------------------------------- teammate avoidance (belief only)
def _cmd_to(goal):
    from lumen.platform.robot import Command, NL
    g = jnp.asarray(goal, jnp.float32)
    return Command(goal=g, speed=jnp.ones(()), gaze=g, lamp_aim=jnp.tile(g, (NL, 1)), lamp_level=jnp.zeros(NL),
                   lamp_duty=jnp.ones(NL), alt=jnp.asarray(2.0, jnp.float32))


def test_avoid_turns_starboard_from_a_believed_mate_and_ignores_unknown():
    from lumen.plan import team_avoid as TA
    from lumen.platform.robot import init_state
    from lumen.run import suites
    _, _, robots, _ = suites.roster("rov_camsonar")
    rs = init_state(jax.tree.map(lambda a: a[0], robots).hull, jnp.array([0.0, 0.0, -5.0]))
    cmd = _cmd_to([10.0, 0.0, -5.0])
    est = jnp.array([[0.0, 0.0], [1.5, 0.0], [30.0, 30.0]])
    sig = jnp.array([0.0, 0.1, 0.1])
    act = jnp.ones(3, bool)
    out, on = TA.avoid(0, cmd, rs, robots, est, sig, jnp.array([False, True, True]), act)
    g = np.asarray(out.goal)
    assert bool(on) and g[1] < -0.5 and g[0] < 10.0 and g[2] == -5.0      # turned to starboard, depth untouched
    out2, on2 = TA.avoid(0, cmd, rs, robots, est, sig, jnp.array([False, False, True]), act)
    assert not bool(on2) and np.allclose(np.asarray(out2.goal), np.asarray(cmd.goal))   # unknown mate: no keep-out
    out3, on3 = TA.avoid(0, cmd, rs, robots, est, sig, jnp.array([False, False, True]), act, True)
    assert bool(on3) and float(out3.goal[0]) < 0.0                              # held by a contact: backs off


def test_estimate_forgets_stale_comms_and_prefers_newer_fix():
    from lumen.plan import team_avoid as TA
    from lumen.run import suites
    _, _, robots, _ = suites.roster("rov_camsonar")
    mt = BT.mates_init(jnp.array([[0.0, 0.0], [5.0, 0.0], [9.0, 0.0]]))
    near = TA.near_init(3)
    near = TA.near_update(near, jnp.array([[0.0, 0.0], [6.0, 1.0], [0.0, 0.0]]), jnp.array([False, True, False]),
                          jnp.full(3, 0.01), 100.0)
    pos, sig, known = TA.estimate(0, near, mt, robots, 101.0, 0.0, jnp.zeros(3))
    assert bool(known[1]) and np.allclose(np.asarray(pos[1]), [6.0, 1.0])     # own fix (t 100) newer than comms (t 0)
    assert not bool(known[2])                                                   # 101 s old comms: unknown
    assert not bool(known[0])                                                   # self


def test_sense_mates_needs_fov_and_a_ranging_sensor():
    from lumen.platform.robot import init_state
    from lumen.run import suites
    from lumen.run.team_runner import sense_mates
    cfg = gen.ROV_CFG
    w = jax.tree.map(jnp.asarray, gen.make_world(cfg, 0, t_max=10.0))
    w = w._replace(geom=w.geom._replace(occ=jnp.zeros_like(w.geom.occ), floor=jnp.full_like(w.geom.floor, -30.0)))
    _, suite, robots, _ = suites.roster("rov_camsonar")           # 0 camera only, 1 and 2 sonar
    # robot 1 faces +x toward robot 0 (8 m ahead); robot 2 is 8 m BEHIND robot 1 (outside the 130 deg sonar FOV)
    pos = jnp.array([[28.0, 30.0, -10.0], [20.0, 30.0, -10.0], [12.0, 30.0, -10.0]])
    rs = jax.vmap(lambda h, p: init_state(h, p, yaw=0.0))(robots.hull, pos)
    hits = np.mean([np.asarray(sense_mates(w, robots, rs, jnp.ones(3, bool), jax.random.PRNGKey(k), suite, cfg)[1])
                    for k in range(20)], axis=0)
    assert hits[1, 0] > 0.6                       # sonar robot sees the robot ahead
    assert hits[1, 2] == 0.0                      # ... not the one behind it
    assert hits[0].sum() == 0.0                   # the camera-only robot has no ranging sensor
    assert hits[2, 1] > 0.6 and hits[2, 0] > 0.6  # robot 2 sees both ahead


def test_sector_hook_keeps_only_own_strip():
    from lumen.plan import team as PT
    from lumen.plan.scheduler import PlanBelief
    z = jnp.zeros(4)
    cen = jnp.array([[5.0, 5.0], [30.0, 5.0], [55.0, 5.0], [75.0, 5.0]])
    pb = PlanBelief(cen=cen, lam=jnp.ones(4), nd=z, ld_s=z, ld_c=z, tx=cen, tr=jnp.ones(4), tm=z, tdet=z, tl_s=z,
                    tl_c=z, ts2=z, tshape=z, tvv=z, tps=z, tz=z)
    out = PT.sector_hook(pb, 1, 3, jnp.array([10.0, 0.0]), jnp.array([60.0, 20.0]))    # strips 10-30, 30-50, 50-70
    assert np.allclose(np.asarray(out.lam), [0, 1, 0, 0]) and np.allclose(np.asarray(out.tr), [0, 1, 0, 0])
    out0 = PT.sector_hook(pb, 0, 3, jnp.array([10.0, 0.0]), jnp.array([60.0, 20.0]))   # edge strips extend outward
    assert np.allclose(np.asarray(out0.lam), [1, 0, 0, 0])


def test_fused_slot_is_stamped_and_sonar_robot_leaves_identified_team_contact():
    from lumen.plan import scheduler as SC
    from lumen.plan import team as PT
    from lumen.run import suites
    ba, bc, cfg = _belief_with_track([20.0, 20.0], 1.0)
    # sender's copy of the same contact, confidently identified
    tr = ba.tr
    ps = jnp.zeros_like(tr.ps[0]).at[0].set(1.0)
    pc = jnp.zeros_like(tr.pc[0]).at[0].set(1.0)
    Ps = tr.P.at[0, 0, 0].set(0.01).at[0, 1, 1].set(0.01)                  # the camera teammate's copy is precise
    bs = ba._replace(tr=tr._replace(ps=tr.ps.at[0].set(ps), pc=tr.pc.at[0].set(pc), P=Ps))
    m = _msg(bs, bc, cfg)
    ok = jnp.zeros(BT.KM, bool).at[0].set(True)
    b1, tt, tv = BT.fuse_msg(ba, bc, cfg, m, jnp.asarray(True), ok, 0.0, jnp.full(bc.nb, -jnp.inf),
                             jnp.full(bc.nb, 1e6))
    assert float(tt[0]) == float(ba.t) and np.all(np.isinf(np.asarray(tt[1:])))
    assert float(tv[0]) < 0.5
    mt = BT.mates_init(jnp.zeros((3, 2)), nb=bc.nb)._replace(tt=tt, tv=tv)
    _, _, robots, _ = suites.roster("rov_camsonar")                     # 0 camera, 1 sonar
    pb = SC.plan_belief(b1, bc, cfg, SC.SchedParams())
    sonar = jax.tree.map(lambda a: a[1], robots)
    cam = jax.tree.map(lambda a: a[0], robots)
    assert float(PT.leave_identified(pb, b1, mt, sonar, b1.t + 1.0).tr[0]) == 0.0     # left to the camera teammate
    assert float(PT.leave_identified(pb, b1, mt, cam, b1.t + 1.0).tr[0]) == float(pb.tr[0])
    assert float(PT.leave_identified(pb, b1, mt, sonar, b1.t + 1e3).tr[0]) == float(pb.tr[0])   # report went stale
    mt_bad = mt._replace(tv=mt.tv.at[0].set(50.0))                          # teammate's copy worse than my own
    assert float(PT.leave_identified(pb, b1, mt_bad, sonar, b1.t + 1.0).tr[0]) == float(pb.tr[0])


def test_uniform_class_report_leaves_class_untouched():
    ba, bc, cfg = _belief_with_track([20.0, 20.0], 1.0)
    tr = ba.tr
    ps = jnp.full_like(tr.ps[0], 0.02).at[2].set(1 - 0.02 * (tr.ps.shape[1] - 1))
    ba = ba._replace(tr=tr._replace(ps=tr.ps.at[0].set(ps)))
    bu = ba._replace(tr=ba.tr._replace(ps=jnp.full_like(ba.tr.ps, 1.0 / ba.tr.ps.shape[1]),
                                       pc=jnp.full_like(ba.tr.pc, 1.0 / ba.tr.pc.shape[1])))
    m = _msg(bu, bc, cfg)
    ok = jnp.zeros(BT.KM, bool).at[0].set(True)
    b1 = ba
    for _ in range(10):
        b1 = BT.fuse_msg(b1, bc, cfg, m, jnp.asarray(True), ok, 0.0)
    assert np.allclose(np.asarray(b1.tr.ps[0]), np.asarray(ba.tr.ps[0]), atol=1e-6)


def test_novelty_grows_as_the_teammates_copy_goes_stale():
    b, bc, cfg = _belief_with_track([20.0, 20.0], 0.5)
    sent = BT.sent_init(bc.nb, jnp.zeros(2))
    prio = jnp.zeros(bc.nb).at[0].set(1.0)
    sent = BT.mark_sent(sent, b, prio, 1, jnp.zeros(2), b.t)
    n0 = float(BT.novelty(b, sent)[0])
    n1 = float(BT.novelty(b._replace(t=b.t + 60.0), sent)[0])
    assert n0 < 0.05 and n1 > 0.5


def test_late_report_of_a_moving_contact_associates_instead_of_spawning():
    """Entries carry no velocity: a 10 s old copy 2.5 m from my track is the same moving contact (covariance grown by
    the class speed prior x age), while the same copy received at once is precise enough to be a second contact."""
    ba, bc, cfg = _belief_with_track([20.0, 20.0], 0.2)
    bb, _, _ = _belief_with_track([22.5, 20.0], 0.2)
    m = _msg(bb, bc, cfg)
    ok = jnp.ones(BT.KM, bool)
    b_now = BT.fuse_msg(ba, bc, cfg, m, jnp.asarray(True), ok, 0.0)
    b_late = BT.fuse_msg(ba._replace(t=m.t + 10.0), bc, cfg, m, jnp.asarray(True), ok, 0.0)
    assert int((b_now.tr.r > 0).sum()) == 2
    assert int((b_late.tr.r > 0).sum()) == 1
    assert abs(float(b_late.tr.x[0, 0]) - 20.0) < 1.0     # the stale copy gets little weight


def test_report_goes_to_the_track_that_explains_it_not_the_broadest():
    """A stale broad track (25 m^2) 1.5 m away has the smaller Mahalanobis distance than a tight track (0.2 m^2)
    0.8 m away; nearest-d2 association let broad tracks swallow reports and jump onto other contacts (ASV share
    leader id switches). Likelihood association updates the tight track and leaves the broad one alone."""
    ba, bc, cfg = _belief_with_track([20.0, 20.0], 0.2)
    tr = ba.tr
    P = jnp.eye(4).at[0, 0].set(25.0).at[1, 1].set(25.0).at[2, 2].set(0.01).at[3, 3].set(0.01)
    tr = tr._replace(r=tr.r.at[1].set(0.9), x=tr.x.at[1, :2].set(jnp.array([20.7, 21.5])), P=tr.P.at[1].set(P),
                     label=tr.label.at[1].set(1))
    ba = ba._replace(tr=tr, next_label=jnp.asarray(2, jnp.int32))
    bb, _, _ = _belief_with_track([20.7, 20.1], 0.2)
    m = _msg(bb, bc, cfg)
    b1 = BT.fuse_msg(ba, bc, cfg, m, jnp.asarray(True), jnp.ones(BT.KM, bool), 0.0)
    assert float(b1.tr.x[0, 0]) > 20.2                                    # tight track pulled toward the report
    assert np.allclose(np.asarray(b1.tr.x[1, :2]), [20.7, 21.5])           # broad track untouched
    assert int((b1.tr.r > 0).sum()) == 2
