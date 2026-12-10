"""Teammate collision avoidance from BELIEF only (REALITY: planners never read truth).

Each robot keeps a position estimate of every teammate (Near) from two sources:
  own sensing   a ranging sensor (sonar, lidar) that has the teammate's hull inside its FOV, range window and line of
                sight reports it (team_runner.sense_mates: the truth side, like any other sensor model); the fix is
                in the observer's believed frame (own navigation error included)
  comms         the teammate's last heard header (belief/team.Mates: position and announced goal), propagated along
                its announced macro-action (plan/team.predict_mate), as MOOS-IvP node reports feed its collision
                avoidance behaviour (Benjamin et al. 2010, J. Field Robotics 27(6))
The newer source wins. The estimate's uncertainty grows with its age; a teammate whose 1-sigma uncertainty exceeds
U_MAX_M is treated as unknown (no keep-out at all: the robot does not know where it is).

The avoidance layer runs every simulation step between the robot's waypoint (scheduler + autopilot) and its
thrusters, as a reactive local planner does under a global route (velocity-obstacle / potential-field family,
Khatib 1986): within a look-ahead zone around a teammate's keep-out disc the approach component of the heading is
removed progressively, a push-away term acts inside the disc, and a head-on encounter is resolved by both turning to
starboard (COLREGs rule 14). Real robot-robot contacts then happen only when the estimate and the sensing both fail
(stale comms, teammate outside every FOV, or an estimate error larger than the keep-out margin).

Every parameter below is ASSUMED; the sweep range is in its comment.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import team as PT

P_D_HULL = 0.9        # per-look detection probability of a teammate hull inside FOV/range/LOS (ASSUMED; SWEPT 0.5-1)
SIG0_M = 0.1          # teammate fix noise floor (m) (ASSUMED: imaging-sonar range resolution / lidar spot ~ cm-dm)
SIG_R = 0.02          # teammate fix noise growth per metre of range (ASSUMED: ~1 deg cross-range)
MARGIN_M = 0.3        # keep-out margin added to the two hull radii (ASSUMED; SWEPT 0-1)
LOOK_S = 2.0          # look-ahead time (s): zone = keep-out + LOOK_S x own v_max (ASSUMED; SWEPT 1-4)
SIG_AGE_SENSE = 0.5   # 1-sigma growth of a sensed fix: fraction of the teammate's v_max per second of age (ASSUMED)
SIG_AGE_COMMS = 0.3   # same for a comms fix propagated along the announced goal (ASSUMED: intent known)
BACKOFF_M = 1.0      # back-off waypoint distance after a contact (ASSUMED)
U_MAX_M = 3.0         # an estimate with larger 1-sigma is "unknown" (ASSUMED; SWEPT 1-6)


class Near(NamedTuple):
    """One robot's own-sensing fixes of every teammate (index = teammate)."""
    pos: jnp.ndarray      # [NR, 2] believed-frame position at the fix
    var: jnp.ndarray      # [NR] fix variance (m^2, per axis)
    t: jnp.ndarray        # [NR] fix time (-inf = never)


def near_init(nr):
    return Near(pos=jnp.zeros((nr, 2)), var=jnp.full(nr, 1e6), t=jnp.full(nr, -jnp.inf))


def near_update(nr_i: Near, meas, ok, var, t):
    """meas [NR, 2], ok [NR], var [NR]: this step's teammate fixes of one robot."""
    return Near(pos=jnp.where(ok[:, None], meas, nr_i.pos), var=jnp.where(ok, var, nr_i.var),
                t=jnp.where(ok, t, nr_i.t))


def estimate(i, near_i: Near, mt_i, robots, t, own_nav_var, mate_nav_var):
    """Robot i's current estimate of every teammate: pos [NR, 2], 1-sigma [NR], known [NR] bool."""
    nr = near_i.t.shape[0]
    vmax = robots.hull.v_max

    def comms(j):
        p, _, _, _, _ = PT.predict_mate(mt_i, j, t, 0.7 * vmax[j])
        return p
    pc = jax.vmap(comms)(jnp.arange(nr))
    age_c = jnp.maximum(t - mt_i.t, 0.0)
    var_c = own_nav_var + mate_nav_var + (SIG_AGE_COMMS * vmax * age_c) ** 2
    age_s = jnp.maximum(t - near_i.t, 0.0)
    var_s = near_i.var + (SIG_AGE_SENSE * vmax * age_s) ** 2
    use_s = near_i.t >= jnp.where(mt_i.valid, mt_i.t, -jnp.inf)
    pos = jnp.where(use_s[:, None], near_i.pos, pc)
    var = jnp.where(use_s, var_s, jnp.where(mt_i.valid, var_c, 1e6))
    sig = jnp.sqrt(var)
    known = (sig < U_MAX_M) & (jnp.arange(nr) != i)
    return pos, sig, known


def avoid(i, cmd, rs, robots, est_pos, est_sig, known, active, bumped=False):
    """Deflect robot i's waypoint away from believed teammates (z untouched). Unchanged when no teammate is near.
    bumped: the robot was held by a contact last step (proprioceptive: thrust without motion in its odometry); it
    then backs off opposite its intended heading, veering to starboard, for one step."""
    me = (rs.pos + rs.nav_err)[:2]
    g = cmd.goal[:2] - me
    L = jnp.linalg.norm(g)
    gu = g / jnp.maximum(L, 1e-6)
    r_i = robots.hull.radius[i]
    v = est_pos - me[None]
    d = jnp.linalg.norm(v, axis=1)
    n = v / jnp.maximum(d, 1e-6)[:, None]
    keep = r_i + robots.hull.radius + MARGIN_M + 2.0 * est_sig
    zone = keep + LOOK_S * robots.hull.v_max[i]
    toward = jnp.maximum(gu @ n.T, 0.0)
    ramp = jnp.clip((zone - d) / jnp.maximum(zone - keep, 1e-6), 0.0, 1.0)     # 0 at the zone edge, 1 at keep-out
    push = jnp.clip((keep - d) / jnp.maximum(0.5 * keep, 1e-6), 0.0, 1.0)      # inside the keep-out disc only
    on = known & active & (d < zone) & ((toward > 0.0) | (push > 0.0))
    stbd = jnp.stack([n[:, 1], -n[:, 0]], axis=1)                        # right of the line to the teammate
    a = (toward * ramp + push) * on
    corr = -(a[:, None] * n) + (0.5 * ramp * toward * on)[:, None] * stbd
    dvec = gu + corr.sum(0)
    dn = jnp.linalg.norm(dvec)
    step = jnp.maximum(L, jnp.max(push * on) * 1.0)
    wp = me + dvec / jnp.maximum(dn, 1e-6) * step
    wp = jnp.where(dn > 1e-6, wp, me)
    back = me + BACKOFF_M * (-gu + 0.5 * jnp.array([gu[1], -gu[0]]))
    wp = jnp.where(bumped, back, wp)
    act = jnp.any(on) | bumped
    goal = cmd.goal.at[:2].set(jnp.where(act, wp, cmd.goal[:2]))
    return cmd._replace(goal=goal), act
