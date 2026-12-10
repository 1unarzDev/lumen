"""Platforms as data plus reduced dynamics (SYSTEM.md D6).

A robot = Hull (limits, energy, navigation error, wave attitude) + device mounts (camera, lidar, sonar, thermal,
NL lamps; each mount may be absent) + device specs from lumen/phys. Robots of a team stack along a leading [NR]
axis so every function here is written for one robot and vmapped.

Fast-tier dynamics: ASV = unicycle (surge speed, yaw rate, accel limits) drifting with current, with wave roll and
pitch that move every beam and lidar ring; ROV = holonomic surge/sway/heave with yaw slaved to the camera's gaze
(BlueROV2 cameras tilt but do not pan, so the vehicle yaws to look). Checked against CRANE T1 plants later
(profile.py boat, marine6.py ROV) on paired command sequences.

Every constant is a row in docs/SOURCES.md (platform.*).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.types import SensorPose

HULL_ASV, HULL_ROV = 0, 1
NL = 2  # lamp slots per robot


class Hull(NamedTuple):
    kind: jnp.ndarray          # HULL_ASV | HULL_ROV
    v_max: jnp.ndarray         # surge (m/s)
    v_sway: jnp.ndarray        # sway limit (ROV) (m/s)
    v_heave: jnp.ndarray       # heave limit (ROV) (m/s)
    a_max: jnp.ndarray         # accel (m/s^2)
    yaw_rate: jnp.ndarray      # (rad/s)
    hotel_w: jnp.ndarray       # computer, sensors' base load not listed per device (W)
    prop_w: jnp.ndarray        # propulsion power at v_max (W); P = prop_w (v/v_max)^3
    battery_wh: jnp.ndarray
    nav_kind: jnp.ndarray      # 0: GNSS (OU error), 1: dead reckoning (random walk ~ distance)
    nav_sigma: jnp.ndarray     # GNSS horizontal error std (m)
    nav_tau: jnp.ndarray       # GNSS error correlation time (s)
    nav_drift: jnp.ndarray     # dead-reckoning drift std per metre travelled (fraction)
    roll_amp: jnp.ndarray      # wave roll amplitude per unit sea state (rad); 0 for ROV
    pitch_amp: jnp.ndarray
    wave_T: jnp.ndarray        # dominant encounter period (s)
    radius: jnp.ndarray        # collision radius (m)


class Mount(NamedTuple):
    present: jnp.ndarray       # 0/1
    offset: jnp.ndarray        # [3] body frame (FLU) position (m)
    yaw0: jnp.ndarray          # base orientation in body (rad)
    pitch0: jnp.ndarray        # base elevation (rad, + up)
    pan_lim: jnp.ndarray       # [2] pan range relative to base (rad); [0, 0] = fixed
    tilt_lim: jnp.ndarray      # [2]
    slew: jnp.ndarray          # pan/tilt slew rate (rad/s)
    bias: jnp.ndarray          # [2] TRUE extrinsic misalignment (yaw, pitch) unknown to the robot (#11) (rad)


class RobotState(NamedTuple):
    pos: jnp.ndarray           # [3] true position
    yaw: jnp.ndarray
    vel: jnp.ndarray           # [3] world velocity (m/s)
    yaw_rate: jnp.ndarray
    roll: jnp.ndarray
    pitch: jnp.ndarray
    phase: jnp.ndarray         # [2] wave phases
    cam_pt: jnp.ndarray        # [2] camera pan, tilt (relative to mount base)
    lamp_pt: jnp.ndarray       # [NL, 2]
    lamp_level: jnp.ndarray    # [NL] 0..1 of max flux
    lamp_duty: jnp.ndarray     # [NL] 1 continuous, <1 strobed
    energy_wh: jnp.ndarray     # consumed
    nav_err: jnp.ndarray       # [3] believed minus true position
    odo: jnp.ndarray           # metres travelled
    alive: jnp.ndarray         # battery remains
    bump: jnp.ndarray          # last step was stopped by an obstacle (proprioceptive: thrust without motion)
    bump_xy: jnp.ndarray       # [2] attempted (true-frame) position that was blocked; valid when bump
    cam_w: jnp.ndarray         # [3] world-frame angular velocity of the camera (rad/s): hull yaw rate + wave roll/pitch
                               # rates + pan/tilt slew. Gyro + gimbal encoders, so the robot knows it (proprioceptive)


class Command(NamedTuple):
    goal: jnp.ndarray          # [3] world goal (in the robot's believed frame)
    speed: jnp.ndarray         # 0..1 of v_max
    gaze: jnp.ndarray          # [3] world point the camera (and gimbal sensors) should look at
    lamp_aim: jnp.ndarray      # [NL, 3] world points the lamps should point at
    lamp_level: jnp.ndarray    # [NL] 0..1
    lamp_duty: jnp.ndarray     # [NL] strobe duty (1 = continuous)
    alt: jnp.ndarray = 2.5     # ROV altitude-hold set-point above the seabed (m; ignored by the ASV)


def rot_rpy(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = jnp.cos(roll), jnp.sin(roll), jnp.cos(pitch), jnp.sin(pitch), jnp.cos(yaw), jnp.sin(yaw)
    Rz = jnp.array([[cy, -sy, 0.], [sy, cy, 0.], [0., 0., 1.]])
    Ry = jnp.array([[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]])
    Rx = jnp.array([[1., 0., 0.], [0., cr, -sr], [0., sr, cr]])
    return Rz @ Ry @ Rx


def _rz(a):
    c, s = jnp.cos(a), jnp.sin(a)
    return jnp.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _ry_up(e):
    """Rotation turning +x toward +z by elevation e."""
    c, s = jnp.cos(e), jnp.sin(e)
    return jnp.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])


def body_R(st: RobotState):
    # body pitch convention here: + nose up (elevation); rot_rpy's pitch is + nose down in FLU, so negate
    return rot_rpy(st.roll, -st.pitch, st.yaw)


def mount_pose(st: RobotState, m: Mount, pt, believed=False) -> SensorPose:
    """World pose of a mounted device with pan/tilt pt [2]. believed=True drops the unknown bias and adds the
    navigation error (the robot's own idea of where its sensor is and points)."""
    Rb = body_R(st)
    pos = st.pos + Rb @ m.offset
    bias = jnp.where(believed, 0.0, 1.0) * m.bias
    Rm = _rz(m.yaw0 + pt[0] + bias[0]) @ _ry_up(m.pitch0 + pt[1] + bias[1])
    pos = pos + jnp.where(believed, 1.0, 0.0) * st.nav_err
    return SensorPose(pos=pos, R=Rb @ Rm)


def camera_omega(st: RobotState, m: Mount, pt, roll_rate, pitch_rate, pt_rate):
    """World-frame angular velocity of a pan/tilt camera (rad/s): body rates (small wave angles: roll about body x,
    elevation rate about body y, negative because + elevation turns +x toward +z, yaw about z) plus the pan rate about
    the mount z axis and the tilt rate about the panned mount y axis. pt_rate [2]: pan, tilt rates."""
    Rb = body_R(st)
    w_body = jnp.array([roll_rate, -pitch_rate, 0.0]) + jnp.array([0.0, 0.0, 1.0]) * pt_rate[0] \
        - (_rz(m.yaw0 + pt[0]) @ jnp.array([0.0, 1.0, 0.0])) * pt_rate[1]
    return Rb @ w_body + jnp.array([0.0, 0.0, 1.0]) * st.yaw_rate


def los_rate(cam_w, cam_pos, cam_vel, tgt_pos, tgt_vel):
    """Angular rate (rad/s) at which a target's image moves across a camera: the line-of-sight rotation from relative
    translation, (v_rel - (v_rel . u) u) / r, minus the camera's own rotation w x u (the image of a fixed direction
    moves at -w x u in the camera frame). Motion blur in pixels is this rate x exposure x focal length in pixels."""
    d = tgt_pos - cam_pos
    r = jnp.maximum(jnp.sqrt(jnp.sum(d * d) + 1e-12), 0.1)
    u = d / r
    vr = tgt_vel - cam_vel
    udot = (vr - jnp.dot(vr, u) * u) / r
    return jnp.linalg.norm(udot - jnp.cross(cam_w, u))


def _aim_pt(st: RobotState, m: Mount, target, pt):
    """Pan/tilt that points mount m at a world target, clipped to limits, slewed from pt in one call by caller."""
    Rb = body_R(st)
    base = st.pos + Rb @ m.offset
    d = Rb.T @ (target - base)                       # body frame
    d = _rz(-m.yaw0) @ d
    pan = jnp.arctan2(d[1], d[0])
    tilt = jnp.arctan2(d[2], jnp.hypot(d[0], d[1])) - m.pitch0
    pan = jnp.clip(pan, m.pan_lim[0], m.pan_lim[1])
    tilt = jnp.clip(tilt, m.tilt_lim[0], m.tilt_lim[1])
    return jnp.array([pan, tilt])


def _slew(pt, want, rate, dt):
    d = jnp.arctan2(jnp.sin(want - pt), jnp.cos(want - pt))
    return pt + jnp.clip(d, -rate * dt, rate * dt)


def init_state(hull: Hull, pos, yaw=0.0, key=None) -> RobotState:
    ph = jnp.zeros(2) if key is None else jax.random.uniform(key, (2,), maxval=2 * jnp.pi)
    z = jnp.zeros(())
    return RobotState(pos=jnp.asarray(pos, jnp.float32), yaw=jnp.asarray(yaw, jnp.float32), vel=jnp.zeros(3),
                      yaw_rate=z, roll=z, pitch=z, phase=ph, cam_pt=jnp.zeros(2), lamp_pt=jnp.zeros((NL, 2)),
                      lamp_level=jnp.zeros(NL), lamp_duty=jnp.ones(NL), energy_wh=z, nav_err=jnp.zeros(3), odo=z,
                      alive=jnp.ones((), bool), bump=jnp.zeros((), bool),
                      bump_xy=jnp.zeros(2), cam_w=jnp.zeros(3))


def step(st: RobotState, cmd: Command, hull: Hull, cam: Mount, lamps: Mount, device_w, lamp_w_per_level,
         geom, h, current, sea_state, t, dt, key):
    """Advance one robot by dt. device_w: constant draw of present sensors (W); lamp_w_per_level [NL]: electrical
    W at level 1 (continuous). Returns the new state."""
    k1, k2 = jax.random.split(key)
    alive = st.alive
    goal_true = cmd.goal - st.nav_err                # the robot steers in its believed frame
    d = goal_true - st.pos
    dist_xy = jnp.hypot(d[0], d[1])
    vmax = hull.v_max * jnp.clip(cmd.speed, 0.0, 1.0)
    brake = jnp.clip(dist_xy / jnp.maximum(1.0, 2.0 * hull.v_max), 0.0, 1.0)
    want_yaw_goal = jnp.arctan2(d[1], d[0])
    # ROV yaws to its gaze (camera pans by vehicle yaw); ASV yaws to its goal
    gz = cmd.gaze - st.nav_err - st.pos
    want_yaw_gaze = jnp.arctan2(gz[1], gz[0])
    is_rov = hull.kind == HULL_ROV
    want_yaw = jnp.where(is_rov, want_yaw_gaze, want_yaw_goal)
    err = jnp.arctan2(jnp.sin(want_yaw - st.yaw), jnp.cos(want_yaw - st.yaw))
    yaw_rate = jnp.clip(1.5 * err, -hull.yaw_rate, hull.yaw_rate)
    yaw = st.yaw + yaw_rate * dt
    # desired world velocity
    u_dir = jnp.where(dist_xy > 1e-3, d[:2] / jnp.maximum(dist_xy, 1e-3), 0.0)
    v_asv = vmax * brake * jnp.maximum(0.0, jnp.cos(err)) * jnp.array([jnp.cos(yaw), jnp.sin(yaw)])
    # ROV: surge/sway ellipse limit on the direction of travel relative to heading
    rel = jnp.arctan2(u_dir[1], u_dir[0]) - yaw
    lim = 1.0 / jnp.sqrt((jnp.cos(rel) / hull.v_max) ** 2 + (jnp.sin(rel) / jnp.maximum(hull.v_sway, 1e-3)) ** 2 + 1e-9)
    v_rov = jnp.minimum(lim * jnp.clip(cmd.speed, 0, 1), vmax) * brake * u_dir
    v_xy = jnp.where(is_rov, v_rov, v_asv)
    vz = jnp.where(is_rov, jnp.clip(0.5 * d[2], -hull.v_heave, hull.v_heave), 0.0)
    v_want = jnp.concatenate([v_xy, vz[None]])
    dv = jnp.clip(v_want - st.vel, -hull.a_max * dt, hull.a_max * dt)
    vel = jnp.where(alive, st.vel + dv, 0.0)
    cur3 = jnp.concatenate([current, jnp.zeros(1)])
    p_new = st.pos + (vel + cur3) * dt
    # collision with true geometry: a blocked hull slides along the obstacle (axis-separated: full move, else the
    # x-only or y-only part that is free, else stop); `bump` flags contact whenever the full move is blocked
    ny, nx = geom.occ.shape

    def blocked(q):
        j = jnp.clip(jnp.floor(q[0] / h).astype(jnp.int32), 0, nx - 1)
        i = jnp.clip(jnp.floor(q[1] / h).astype(jnp.int32), 0, ny - 1)
        return (geom.occ[i, j] & (q[2] <= geom.top[i, j])) | (q[2] <= geom.floor[i, j] + 0.3)

    p_try = p_new
    hit = blocked(p_try)
    p_x = st.pos.at[0].set(p_try[0]).at[2].set(p_try[2])
    p_y = st.pos.at[1].set(p_try[1]).at[2].set(p_try[2])
    bx, by = blocked(p_x), blocked(p_y)
    p_new = jnp.where(~hit, p_try, jnp.where(~bx, p_x, jnp.where(~by, p_y, st.pos)))
    vel = jnp.where(hit, jnp.where(~bx, vel.at[1].set(0.0), jnp.where(~by, vel.at[0].set(0.0), 0.0)), vel)
    p_new = p_new.at[2].set(jnp.where(is_rov, jnp.minimum(p_new[2], -0.3), 0.0))
    step_len = jnp.linalg.norm(p_new - st.pos)
    # wave attitude (ASV)
    w = 2 * jnp.pi / hull.wave_T
    roll = hull.roll_amp * sea_state * jnp.sin(w * t + st.phase[0])
    pitch = hull.pitch_amp * sea_state * jnp.sin(1.13 * w * t + st.phase[1])
    roll_rate = hull.roll_amp * sea_state * w * jnp.cos(w * t + st.phase[0])
    pitch_rate = hull.pitch_amp * sea_state * 1.13 * w * jnp.cos(1.13 * w * t + st.phase[1])
    st1 = st._replace(pos=p_new, yaw=yaw, vel=vel, yaw_rate=yaw_rate, roll=roll, pitch=pitch)
    # gimbals
    cam_want = _aim_pt(st1, cam, cmd.gaze - st.nav_err, st.cam_pt)
    cam_pt = jnp.where(cam.present > 0, _slew(st.cam_pt, cam_want, cam.slew, dt), st.cam_pt)
    dpt = jnp.arctan2(jnp.sin(cam_pt - st.cam_pt), jnp.cos(cam_pt - st.cam_pt)) / dt
    cam_w = camera_omega(st1, cam, cam_pt, roll_rate, pitch_rate, dpt)
    lamp_want = jax.vmap(lambda m, a, p: _aim_pt(st1, m, a - st.nav_err, p))(lamps, cmd.lamp_aim, st.lamp_pt)
    lamp_pt = jax.vmap(lambda p, wnt, r: _slew(p, wnt, r, dt))(st.lamp_pt, lamp_want, lamps.slew)
    level = jnp.where(lamps.present > 0, jnp.clip(cmd.lamp_level, 0.0, 1.0), 0.0) * alive
    duty = jnp.clip(cmd.lamp_duty, 0.01, 1.0)
    # energy
    speed = jnp.linalg.norm(vel)
    p_w = hull.hotel_w + device_w + hull.prop_w * (speed / hull.v_max) ** 3 + jnp.sum(lamp_w_per_level * level * duty)
    energy = st.energy_wh + jnp.where(alive, p_w * dt / 3600.0, 0.0)
    alive = alive & (energy < hull.battery_wh)
    # navigation error
    a = jnp.exp(-dt / jnp.maximum(hull.nav_tau, 1e-3))
    n2 = jax.random.normal(k1, (3,)) * jnp.array([1., 1., 0.])
    e_gnss = a * st.nav_err + jnp.sqrt(1 - a * a) * hull.nav_sigma * n2
    e_dr = st.nav_err + hull.nav_drift * step_len * n2
    nav_err = jnp.where(hull.nav_kind == 0, e_gnss, e_dr)
    return st1._replace(cam_pt=cam_pt, cam_w=cam_w, lamp_pt=lamp_pt, lamp_level=level, lamp_duty=duty, energy_wh=energy,
                        nav_err=nav_err, odo=st.odo + step_len, alive=alive, bump=hit,
                        bump_xy=jnp.where(hit, p_try[:2], st.bump_xy))


class Robot(NamedTuple):
    """One robot's fixed hardware (stack along [NR] for a team)."""
    hull: Hull
    cam: Mount
    lidar: Mount
    sonar: Mount
    thermal: Mount
    lamps: Mount               # leaves [NL]
    lamp_flux: jnp.ndarray     # [NL] max luminous flux (lm)
    lamp_half: jnp.ndarray     # [NL] half-power half angle in the medium (rad)
    lamp_w: jnp.ndarray        # [NL] electrical W at full level, continuous
