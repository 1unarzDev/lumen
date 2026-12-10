"""Team coordination on top of the single-robot scheduler (SYSTEM.md D9 "Teams"; BRIEF "Comms and coordination").

Each robot keeps a stale model of every teammate (belief/team.Mates: last heard position and intent). From it a robot
PREDICTS each teammate's current macro-action (move from the last heard position toward the announced goal at the
teammate's planning speed, looking at its announced gaze point with its announced lamp level) and rolls the
teammate's looks through the SAME expected-belief update the scheduler uses, with the TEAMMATE's capability tables
(fixed hardware is known to the team). The predicted looks are applied to the robot's planning belief before it
chooses its own plan (scheduler pb_hook), so a camera robot does not re-search what a sonar teammate is about to
cover and does not chase a track a teammate will identify.

Coordination modes (the spectrum the owner asked to test):
  MODE_INDEP  (a) no comms, no teammate model beyond the launch briefing
  MODE_SHARE  (b) field practice: every robot broadcasts its contacts (tracks with r >= 0.3) and status every k s in
              its turn; planners are independent (no teammate prediction)
  MODE_JOINT  (c) joint planning when connected: every epoch every robot broadcasts tracks + search digest + intent,
              and plans are improved by coordinate ascent (each robot best-responds to teammates' current plans;
              n_sweeps rounds, Jacobi order, each round's intents exchanged over the same lossy channel)
  MODE_SECTOR (b') field practice with area ownership: as MODE_SHARE, plus the search box is cut into NR equal
              strips along its long side (robot i owns strip i, the multi-vehicle survey partition of MCM practice);
              a robot searches only inside its own strip; robots without an identity sensor also handle only the
              contacts inside it, robots with one identify contacts anywhere (planning-belief hook)
  MODE_VOI    (d) predict teammates, talk on surprise: plans use predicted teammates; a robot transmits only when the
              value of information of its message exceeds the airtime cost (voi below)

Lamp-only robots (no sensor of their own) escort the camera teammate they last heard from: they hold a position
beside and behind its announced position and aim their lamp at its announced gaze point ("another robot's lamp"
as one placement case; offsets ASSUMED, swept). Truth physics decides whether that light helps or glares.

Known approximations (for the lead): teammates' predicted looks are applied before the robot's own rollout (not
interleaved in time) and without believed line of sight; the camera planner's tables do not yet include a
teammate's lamp (it under-values an escort); VOI considers one alternative per teammate per candidate track (go
identify it) and the intent-surprise term below, not the full re-plan of the teammate.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..belief import team as BT
from ..world import comms as CM
from . import scheduler as SC
from . import tables as TB

MODE_INDEP, MODE_SHARE, MODE_JOINT, MODE_VOI, MODE_SECTOR = 0, 1, 2, 3, 4
MODES = {"indep": MODE_INDEP, "share": MODE_SHARE, "joint": MODE_JOINT, "voi": MODE_VOI, "sector": MODE_SECTOR}

ESCORT_SIDE_M = 1.5          # lamp robot lateral offset from the camera robot (ASSUMED; s* ~ r / sqrt(3 + c r) ~ 1 m
ESCORT_BACK_M = 0.5          #   for r 2-3 m in turbid water, LESSONS D0100; swept 0.75-3)
VOI_APPROACH_M = 5.0         # VOI: final approach leg gazing at the cued track (ASSUMED; swept 2-10)
PRED_TAU_FACTOR = 1.0        # teammate-prediction confidence time constant in units of seg_max_s (ASSUMED, swept)


def mate_tabs(suite, robot_j, tabs_j, z_s):
    """Scheduler tabs dict for a teammate (same structure as scheduler.plan builds for itself)."""
    d = {}
    for si, slot in enumerate(suite):
        m = getattr(robot_j, slot.mount)
        hv = slot.module.fov(slot.spec)[1]
        tl = m.tilt_lim if slot.pt == "cam" else jnp.zeros(2)
        d[slot.name] = (tabs_j[si], TB.is_omni(slot), m.pitch0 + tl[0] - hv, m.pitch0 + tl[1] + hv, z_s + m.offset[2])
    return d


def predict_mate(mt: BT.Mates, j, t, v):
    """Teammate j's predicted position now and its announced macro-action."""
    p0, g = mt.pos[j], mt.goal[j]
    d = g - p0
    dist = jnp.linalg.norm(d)
    trav = jnp.clip(v * (t - mt.t[j]), 0.0, dist)
    p = p0 + d / jnp.maximum(dist, 1e-3) * trav
    hold = (dist - trav) < 1.0
    return p, g, mt.gaze[j], hold, TB.level_index(mt.lev[j])


def _sel(tree, j):
    return jax.tree.map(lambda a: a[j], tree)


def apply_mates(pb, i, mt: BT.Mates, robots, tabs_all, suite, sp, t, z_s, dt_step):
    """Planning belief after the predicted looks of every teammate j != i (scan over teammates)."""
    NR = mt.pos.shape[0]

    def body(pb, j):
        rj, tj = _sel(robots, j), _sel(tabs_all, j)
        v = sp.speed * rj.hull.v_max
        p, g, gz, hold, li = predict_mate(mt, j, t, v)
        pb2, _, _, _ = SC._segment(pb, p, g, gz, 1, li, mate_tabs(suite, rj, tj, z_s), sp, v, hold, dt_step=dt_step)
        use = (j != i) & mt.valid[j]
        # probabilistic prediction: the teammate is still on its announced macro-action with probability
        # exp(-age / tau), tau = the planner's own segment horizon (ASSUMED; a macro-action is replanned within it);
        # the predicted looks enter as that mixture (expected belief), so stale intents fade instead of binding
        c = jnp.exp(-jnp.maximum(t - mt.t[j], 0.0) / PRED_TAU_FACTOR / sp.seg_max_s)
        mix = lambda a, b: a + c * (b - a) if jnp.issubdtype(a.dtype, jnp.floating) else b
        return jax.tree.map(lambda a, b: jnp.where(use, mix(a, b), a), pb, pb2), None

    pb, _ = jax.lax.scan(body, pb, jnp.arange(NR))
    return pb


def best_id_range(tabs_j, suite):
    """A robot's best identification range from its camera table (nominal ball, full light); 3 m if no camera."""
    from ..world import catalog as C
    for si, slot in enumerate(suite):
        if slot.name == "cam":
            tab = tabs_j[si]
            val = tab.pd[C.BALL, :, 0, -1] * tab.p_shape[C.BALL, :, 0, -1]
            return jnp.where(jnp.max(val) > 1e-3, tab.r_grid[jnp.argmax(val)], 3.0)
    return jnp.asarray(3.0)


def voi(i, b, bc, cfg_w, rs, robot_i, tabs_i, mt: BT.Mates, sent: BT.Sent, robots, tabs_all, suite, sp, chan,
        goal_now, lev_now, dt_step, kappa):
    """Value of information of robot i's message, in Q-hat seconds (the scheduler's own currency).

    tracks  for each teammate j and each candidate track k (own tracks ordered by novelty: what teammates do not know
            yet), the gain of j switching from its predicted macro-action to identifying k (j's tables, standoff at
            j's best identification range), both evaluated on i's planning belief:
            v_jk = max(0, A_k - g_pred (T_k + transit_k)) (1 - PER(d_ij)), A_k = Q-area of the final approach to the
            standoff; a track is worth its bits if sum_j v_jk > kappa x its
            airtime; message value = sum_j max_k v_jk over the worthwhile tracks
    intent  surprise of i's own plan versus what teammates predict of it (its last announced goal): the Q-area of the
            announced plan, which teammates wrongly count as being done, x (1 - exp(-(d / r_fp)^2)), d = distance
            between the current and announced goals, r_fp = the robot's best sensing footprint radius
    Returns (prio [NB] per-track inclusion priority (> 0 = include), value of the message, cost of the message)."""
    me3 = rs.pos + rs.nav_err
    me = me3[:2]
    NR = mt.pos.shape[0]
    pb0 = SC.plan_belief(b, bc, cfg_w, sp)._replace(p0=me)
    q0 = SC._value(pb0, sp)
    nov = BT.novelty(b, sent)
    order = jnp.argsort(-nov)[:BT.KM]
    cand = nov[order] > 0.05
    txy = b.tr.x[order, :2]
    z_s = me3[2]

    def per_mate(j):
        rj, tj = _sel(robots, j), _sel(tabs_all, j)
        v = sp.speed * rj.hull.v_max
        p, g, gz, hold, li = predict_mate(mt, j, t=b.t, v=v)
        tabs = mate_tabs(suite, rj, tj, z_s)
        _, qa, T, _ = SC._segment(pb0, p, g, gz, 1, li, tabs, sp, v, hold, dt_step=dt_step)
        g_pred = (qa - q0 * T) / T
        rb = best_id_range(tj, suite)
        lev_alt = jnp.where(jnp.any(rj.lamps.present > 0), TB.LEVELS.shape[0] - 1, 0)

        def alt(xy):
            # j drives to the standoff (transit: no gain, its predicted plan's gain rate forgone), then approaches the
            # last VOI_APPROACH_M gazing at the track. A single segment from j's position capped at seg_max_s gave
            # zero value to every cue farther than ~v x seg_max_s (15 m for an ROV): VOI sent almost only headers
            away = p - xy
            n = jnp.linalg.norm(away)
            u = away / jnp.maximum(n, 1e-3)
            r_s = jnp.minimum(rb, n)
            goal = xy + u * r_s
            l_app = jnp.minimum(VOI_APPROACH_M, n - r_s)
            t_tr = jnp.maximum(n - r_s - l_app, 0.0) / v
            _, qa2, T2, _ = SC._segment(pb0, goal + u * l_app, goal, xy, 1, lev_alt, tabs, sp, v, False, dt_step=dt_step)
            return jnp.maximum((qa2 - q0 * T2) - g_pred * (T2 + t_tr), 0.0)

        vk = jax.vmap(alt)(txy)
        live = (j != i) & mt.valid[j]
        ok = 1.0 - CM.p_loss(chan, jnp.linalg.norm(me - p))
        return jnp.where(live & cand, vk, 0.0) * ok                 # [KM]

    V = jax.vmap(per_mate)(jnp.arange(NR))                           # [NR, KM]
    vtrk = V.sum(0)
    worth = cand & (vtrk > kappa * CM.airtime(chan, BT.TRK_BITS))
    val_trk = jnp.max(jnp.where(worth[None], V, 0.0), axis=1).sum()
    # intent surprise
    own = mate_tabs(suite, robot_i, tabs_i, z_s)
    v_i = sp.speed * robot_i.hull.v_max
    hold_a = jnp.linalg.norm(sent.goal - me) < 1.0
    _, qa, T, _ = SC._segment(pb0, me, sent.goal, sent.goal, 1, TB.level_index(lev_now), own, sp, v_i, hold_a,
                              dt_step=dt_step)
    r_fp = jnp.maximum(best_id_range(tabs_i, suite), 2.0 * sp.d0)
    mism = 1.0 - jnp.exp(-(jnp.linalg.norm(goal_now - sent.goal) / r_fp) ** 2)
    n_mates = jnp.sum(mt.valid) - 1
    val_int = mism * jnp.maximum(qa - q0 * T, 0.0) * (n_mates > 0)
    prio = jnp.zeros(b.tr.r.shape[0]).at[order].set(jnp.where(worth, vtrk + 1e-6, 0.0))
    n_inc = worth.sum()
    cost = kappa * CM.airtime(chan, BT.HDR_BITS + n_inc * BT.TRK_BITS)
    return prio, val_trk + val_int, cost


def escort(i, rs, robot_i, mt: BT.Mates, robots, has_cam, t, ctx, cmd_own):
    """Lamp-only robot: hold beside/behind the camera teammate's predicted position, lamp on its gaze point."""
    from ..platform.robot import NL
    NR = mt.pos.shape[0]
    lamp_only = jnp.any(robot_i.lamps.present > 0) & (robot_i.cam.present <= 0) & (robot_i.sonar.present <= 0) & \
        (robot_i.lidar.present <= 0) & (robot_i.thermal.present <= 0)
    pick = has_cam & mt.valid & (jnp.arange(NR) != i)
    c = jnp.argmax(pick)
    rc = _sel(robots, c)
    p, g, gz, hold, _ = predict_mate(mt, c, t, 0.7 * rc.hull.v_max)
    u = gz - p
    u = u / jnp.maximum(jnp.linalg.norm(u), 1e-3)
    n = jnp.array([-u[1], u[0]])
    goal = p + ESCORT_SIDE_M * n - ESCORT_BACK_M * u
    me3 = rs.pos + rs.nav_err
    z_goal = jnp.where(ctx.is_asv, 0.0, ctx.cruise_z)
    gz_z = jnp.where(ctx.is_asv, 0.3, me3[2] - ctx.alt)
    gaze = jnp.concatenate([gz, gz_z[None]])
    esc = cmd_own._replace(goal=jnp.concatenate([goal, z_goal[None]]), speed=jnp.asarray(1.0, jnp.float32), gaze=gaze,
                           lamp_aim=jnp.tile(gaze, (NL, 1)), lamp_level=jnp.ones(NL), lamp_duty=jnp.ones(NL))
    use = lamp_only & jnp.any(pick)
    return jax.tree.map(lambda a, b: jnp.where(use, b.astype(a.dtype), a), cmd_own, esc)


def sector_hook(pb, i, nr, box_origin, box_extent, has_id=False):
    """Static area ownership: zero the planning belief's undetected intensity outside strip i (search) and, for a
    robot without an identity sensor, track existence outside it too. A robot with an identity sensor reacquires and
    identifies contacts anywhere (MCM practice: survey vehicles own sectors, the identification vehicle services
    every contact; restricting the only camera robot to one strip cut the uneven ASV team's auc to a quarter)."""
    long_x = box_extent[0] >= box_extent[1]
    ax = jnp.where(long_x, 0, 1)
    w = box_extent[ax] / nr
    lo = box_origin[ax] + i * w
    hi = lo + w
    lo = jnp.where(i == 0, -jnp.inf, lo)
    hi = jnp.where(i == nr - 1, jnp.inf, hi)
    inside = lambda xy: (xy[:, ax] >= lo) & (xy[:, ax] < hi)
    return pb._replace(lam=pb.lam * inside(pb.cen), tr=jnp.where(has_id, pb.tr, pb.tr * inside(pb.tx)))


T_FRESH_S = 30.0      # a teammate's report keeps a contact "maintained by the team" this long (ASSUMED = seg_max_s; SWEPT)
Q_ID = 0.5            # a contact counts as identified at max P(shape) x max P(colour) >= Q_ID (ASSUMED)


def leave_identified(pb, b, mt: BT.Mates, robot_i, t, d0=3.0):
    """Team-picture credit for robots WITHOUT an identity sensor (no camera, no thermal). A robot's Q-hat counts its
    own picture, but the scored picture is the team's: a contact a teammate has identified and reports with a better
    position than this robot's own copy is already in the team picture, so keeping it localised adds nothing. Such
    contacts are dropped from this robot's planning belief; once the teammate's copy (variance at its report, grown
    by the contact's velocity variance since) is both worse than the robot's own and no longer adequate for the
    picture (P(within d0/2) < 0.9), the contact is the robot's to maintain. Comparing copies alone kept every lidar
    boat on the camera boat's contacts (its lidar copies are more precise; ASV dev: goals near a track 58 % vs 13 %).
    Without the rule every lidar robot converged on the team's identified contacts and stopped searching (ASV dev
    seeds, share: goals near a track 48 % vs 9 % independent; map coverage 0.49 vs 0.71). An earlier rule that left
    every recently reported identified contact to the team also stopped sonar robots from maintaining contacts the
    camera robot had left behind (ROV share: auc 0.028 -> 0.005)."""
    tr = b.tr
    q = jnp.max(tr.ps, 1) * jnp.max(tr.pc, 1)
    no_id = (robot_i.cam.present <= 0) & (robot_i.thermal.present <= 0)
    age = jnp.maximum(t - mt.tt, 0.0)
    v_mate = mt.tv + jnp.sum(pb.tps * pb.tvv, 1) * age * age
    v_own = jnp.sum(pb.tps * pb.ts2, 1)
    v_adeq = (0.5 * d0) ** 2 / (2.0 * jnp.log(10.0))
    owned = ((tr.seen & BT.SEEN_TEAM) > 0) & (age < T_FRESH_S) & (q >= Q_ID) & no_id & \
        (v_mate <= jnp.maximum(v_own, v_adeq))
    return pb._replace(tr=jnp.where(owned, 0.0, pb.tr))
