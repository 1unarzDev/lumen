"""Field-practice baselines (SYSTEM.md D10). Each is a policy with the scheduler's signature:

    policy(params, b, rs, robot, pstate, key, ctx) -> (Command, pstate)

- frontier_headlamp: nearest-frontier exploration (Yamauchi 1997), camera fixed forward, lamps fixed forward at
  full power, continuous (the documented default of ROV and ASV practice: lights on, look ahead).
- scripted_stack: RoboBoat team-style perception stack (VLP-16 -> Euclidean clusters -> project to the camera ->
  YOLO class/colour; Georgia Tech / VantTec / UM::Autonomy RoboBoat 2024 TDRs, OUXT RobotX 2022): explore by
  frontier, and when a lidar/sonar track has no confident identity, turn and approach it to the camera's
  identification range; light follows the camera.
- lawnmower: boustrophedon over the operating box with fixed sensors (IAMSAR parallel sweep).
- still: a trivially wrong policy for the metric-validity check (DATA_LOOP §2.3), not a baseline: holds at home with
  the lamps at full level and the camera gaze turning slowly (one revolution per spin_s). A metric that scores it near
  the real methods cannot tell good from bad.
`params` holds every tunable knob so baselines get the same tuning budget as the system (BENCHMARKS.md).
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from ..platform.robot import NL, Command
from ..plan import macro
from ..plan import tables as TB


class FPParams(NamedTuple):
    speed: float = 0.6          # fraction of v_max
    lamp_level: float = 1.0
    id_conf: float = 0.8        # identity confidence that counts as "identified"
    approach_r: float = 8.0     # stand-off for identification (m)
    min_frontier: float = 4.0
    lane_spacing: float = 20.0
    # --- field-practice completeness (docs/knowledge/RESEARCH_detect_far_identify_near.md; defaults = old behaviour) ---
    giveup: bool = False        # True: one try per contact (UF-MIL NaviGator `investigated` set, navigation.py:331):
                                #   after dwell_s near the standoff without reaching id_conf the track is marked tried
                                #   and never re-targeted. False: re-target the nearest unidentified track forever (a
                                #   contact the camera can never name is a livelock)
    dwell_s: float = 5.0        # s at the standoff before giving up (UF inspect_object: 6 m, look_at, sleep 5 s; 8 s in
                                #   explore_towers, 10 s for dock placards)
    look_r_max: float = 1e9     # only contacts within this range get a close look (UF 25 m / 30 m, GT 25 m on the ASV;
                                #   ROV 10 m ASSUMED from Duke / SubjuGator sonar search ranges 10-11 m; swept)
    look_keep: bool = True      # ASV at its standoff (or inside approach_r): speed 0 toward a point 10 m along the bearing
                                #   to the contact, so the hull (and its fixed camera) faces it, as UF-MIL's look_at.
                                #   False = the old command (goal = the standoff recomputed from the current position,
                                #   i.e. the boat's own position once inside approach_r: arbitrary heading). Pre-tag code
                                #   review 2026-12-07; the same command-path bug hold_keep fixed for the schedulers
    id_alt: float = 0.0         # ROV: > 0 descends to this altitude (m) near the standoff to identify, back to the
                                #   transit altitude after (Duke holds ~0.3 m over bins, SubjuGator 1.5 -> 0.75 m; both
                                #   clear pools; ASSUMED value, swept). 0 = stay at the transit altitude
    spin_s: float = 60.0        # `still` only: seconds per revolution of its gaze (metric-validity arm, not tuned)


N_TRIED = 64


class StackState(NamedTuple):
    tried: jnp.ndarray          # [N_TRIED] labels of contacts already given their close look (-1 empty)
    n: jnp.ndarray              # number of tried labels written (ring buffer index)
    cur: jnp.ndarray            # label of the contact currently being approached (-1 none)
    dwell: jnp.ndarray          # s spent near its standoff
    t_last: jnp.ndarray         # belief time at the previous decision


def stack_init(world=None):
    return StackState(tried=jnp.full(N_TRIED, -1, jnp.int32), n=jnp.zeros((), jnp.int32), cur=jnp.full((), -1, jnp.int32),
                      dwell=jnp.zeros(()), t_last=jnp.zeros(()))


def _fwd_point(rs, dist=10.0):
    return rs.pos + rs.nav_err + dist * jnp.array([jnp.cos(rs.yaw), jnp.sin(rs.yaw), 0.0]) + jnp.array([0, 0, -0.5])


def _travel_gaze(rs, goal_xy, is_asv, alt=2.5):
    """Look where you are going (ROV pilots face their track; an ROV yaws to its gaze, so a heading-relative gaze would
    freeze its heading and blind its forward sonar). ASV: 10 m ahead at the waterline. ROV seabed search: camera on
    the seabed 4 m ahead (~30 deg down at 2.5 m altitude, inside the camera's turbid-water range)."""
    me = rs.pos + rs.nav_err
    d = goal_xy - me[:2]
    n = jnp.linalg.norm(d)
    u = jnp.where(n > 1.0, d / jnp.maximum(n, 1e-3), jnp.array([jnp.cos(rs.yaw), jnp.sin(rs.yaw)]))
    dist = jnp.where(is_asv, 10.0, 4.0)
    z = jnp.where(is_asv, 0.3, me[2] - alt)
    return jnp.concatenate([me[:2] + dist * u, z[None]])


def _cmd(goal_xy, z, speed, gaze, level, alt=2.5):
    return Command(goal=jnp.concatenate([goal_xy, z[None]]), speed=jnp.asarray(speed), gaze=gaze,
                   lamp_aim=jnp.tile(gaze, (NL, 1)), lamp_level=jnp.full(NL, level), lamp_duty=jnp.ones(NL),
                   alt=jnp.asarray(alt, jnp.float32))


def frontier_headlamp(p: FPParams, b, rs, robot, pstate, key, ctx):
    me = rs.pos + rs.nav_err
    goal, found = macro.nearest_frontier(b, ctx.h, me[:2], p.min_frontier, default=ctx.home[:2])
    z = jnp.where(ctx.is_asv, 0.0, ctx.cruise_z)
    gaze = _travel_gaze(rs, goal, ctx.is_asv, ctx.alt)
    return _cmd(goal, z, p.speed, gaze, p.lamp_level), pstate


def scripted_stack(p: FPParams, b, rs, robot, pstate, key, ctx):
    me = rs.pos + rs.nav_err
    tr = b.tr
    st = pstate if isinstance(pstate, StackState) else None
    conf = jnp.minimum(jnp.max(tr.ps, 1), jnp.max(tr.pc, 1))
    d = jnp.hypot(tr.x[:, 0] - me[0], tr.x[:, 1] - me[1])
    need = (tr.r > 0.3) & (conf < p.id_conf) & (d <= p.look_r_max)
    if st is not None:
        tried = jnp.any((tr.label[:, None] == st.tried[None, :]) & (st.tried[None, :] >= 0), axis=1)
        need = need & ~((jnp.asarray(p.giveup, jnp.float32) > 0.5) & tried)
    cost = jnp.where(need, d, jnp.inf)
    k = jnp.argmin(cost)
    has = jnp.isfinite(cost[k])
    tgt = tr.x[k, :2]
    away = (me[:2] - tgt) / jnp.maximum(d[k], 1e-3)
    approach = tgt + away * jnp.minimum(p.approach_r, d[k])
    fgoal, _ = macro.nearest_frontier(b, ctx.h, me[:2], p.min_frontier, default=ctx.home[:2])
    goal = jnp.where(has, approach, fgoal)
    z = jnp.where(ctx.is_asv, 0.0, ctx.cruise_z)
    gaze = jnp.where(has, jnp.concatenate([tgt, jnp.where(ctx.is_asv, 0.3, tr.z[k])[None]]), _travel_gaze(rs, goal, ctx.is_asv, ctx.alt))
    near = has & (jnp.linalg.norm(approach - me[:2]) < 1.5)       # at the standoff (autopilot arrival ~1 m)
    look = (jnp.asarray(p.look_keep, jnp.float32) > 0.5) & jnp.asarray(ctx.is_asv, bool) & has & \
        (near | (d[k] <= p.approach_r))
    goal = jnp.where(look, me[:2] - away * 10.0, goal)
    speed = jnp.where(look, 0.0, p.speed)
    # ROV: descend to identify near the standoff (negative alt = the policy's own set-point, runner.decide)
    alt = jnp.where((p.id_alt > 0) & near & jnp.logical_not(jnp.asarray(ctx.is_asv, bool)), -p.id_alt, 2.5)
    if st is not None:
        lab = jnp.where(has, tr.label[k], -1)
        dt_ = jnp.maximum(b.t - st.t_last, 0.0)
        dwell = jnp.where((lab == st.cur) & (lab >= 0), st.dwell + jnp.where(near, dt_, 0.0), 0.0)
        give = (jnp.asarray(p.giveup, jnp.float32) > 0.5) & has & (dwell >= p.dwell_s)
        tried_new = jnp.where(give, st.tried.at[st.n % N_TRIED].set(lab), st.tried)
        st = StackState(tried=tried_new, n=st.n + give.astype(jnp.int32), cur=jnp.where(give, -1, lab),
                        dwell=jnp.where(give, 0.0, dwell), t_last=b.t)
        pstate = st
    return _cmd(goal, z, speed, gaze, p.lamp_level, alt), pstate


def lawnmower(p: FPParams, b, rs, robot, pstate, key, ctx):
    goal = macro.lawnmower_goal(b.t, ctx.box_origin, ctx.box_extent, p.lane_spacing, p.speed * robot.hull.v_max)
    z = jnp.where(ctx.is_asv, 0.0, ctx.cruise_z)
    return _cmd(goal, z, p.speed, _travel_gaze(rs, goal, ctx.is_asv, ctx.alt), p.lamp_level), pstate


def still(p: FPParams, b, rs, robot, pstate, key, ctx):
    """Metric-validity arm: stay at home (return at p.speed if pushed > 3 m off), lamps at p.lamp_level, gaze turning
    one revolution per p.spin_s. Within 3 m of home the speed is 0 and the goal sits 10 m along the gaze bearing, so an
    ASV hull (fixed camera) turns with the gaze as in the stack's look_keep; an ROV yaws to its gaze."""
    me = rs.pos + rs.nav_err
    home = ctx.home[:2]
    ang = 2.0 * jnp.pi * b.t / p.spin_s
    u = jnp.array([jnp.cos(ang), jnp.sin(ang)])
    off = jnp.linalg.norm(me[:2] - home) > 3.0
    goal = jnp.where(off, home, me[:2] + 10.0 * u)
    speed = jnp.where(off, p.speed, 0.0)
    z = jnp.where(ctx.is_asv, 0.0, ctx.cruise_z)
    dist = jnp.where(ctx.is_asv, 10.0, 4.0)
    gz = jnp.where(ctx.is_asv, 0.3, me[2] - ctx.alt)
    gaze = jnp.concatenate([me[:2] + dist * u, jnp.reshape(gz, (1,))])
    return _cmd(goal, z, speed, gaze, p.lamp_level, ctx.alt), pstate
