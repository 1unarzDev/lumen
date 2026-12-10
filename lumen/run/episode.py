"""Episode loop (SYSTEM.md D3): truth world, one robot (teams next), sensing, belief, policy; jit + vmap over envs.

Structure: an epoch = one decision (policy call) followed by `epoch_steps` simulation steps (lax.scan). Traces are
recorded every `trace_every` steps: the picture (reported tracks), the truth targets, robot pose/energy and belief
summaries. Metrics are computed on the host from traces (metrics/hota.py), so every loss can be read.

ROV altitude: the robot holds `altitude` metres above the seabed using its echosounder (a real sensor on every
BlueROV2 build, water.yaml nav_sensing), so the local seabed height under the robot is legitimately known.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..belief import model as M
from ..belief import pmb
from ..plan import nav
from ..plan import tables as TB
from ..platform import robot as R
from ..sense import measure as S
from ..world import sediment as SD
from ..world import targets as TG


@dataclass(frozen=True)
class EpisodeCfg:
    t_max: float = 900.0
    epoch_steps: int = 8         # 4 s macro-action at dt 0.5
    trace_every: int = 2         # 1 Hz traces
    altitude: float = 2.5        # ROV altitude hold (m)
    med_noise: float = 0.2       # relative noise of the robot's local medium estimate (SOURCES belief.med_est)
    med_alpha: float = 0.05      # EMA weight of the medium estimate
    tables_every: int = 4        # rebuild capability tables every k epochs (split runner)
    alt_auto: bool = False       # ROV: choose altitude from the believed capability tables (tables.coverage_score)
    alt_mode: int = 0            # with alt_auto: 0 = seabed coverage score of each option's tables; 1 = the objective:
                                 #   the best plan's score with each option's tables (policy.plan_value), so the ROV
                                 #   flies low when unidentified seabed contacts make identity worth it and high to search;
                                 #   2 = cue-to-identify coverage (tables.coverage_score cue_id): detection area weighted by
                                 #   the best identifying look the camera has at that altitude (turbid water: 1.0 m, where
                                 #   0 picked the sonar's 1.75 m and the camera could not identify; stress 2026-12-07)
    med_view: bool = True        # ROV: turbidity reading along the camera's view (sense/measure.view_turbidity), not at
                                 #   the robot's own position inside its thruster wash (False / LUMEN_MODEL_OLD=medview)


class Ctx(NamedTuple):
    h: float
    home: jnp.ndarray
    is_asv: bool
    cruise_z: jnp.ndarray
    box_origin: jnp.ndarray
    box_extent: jnp.ndarray
    tabs: tuple = ()            # per-slot CapTable for this epoch (plan/tables.py): the robot's own sensor model
    alt: jnp.ndarray = 2.5      # ROV altitude set-point this epoch (fixed knob, or chosen from the tables)


class Trace(NamedTuple):
    t: jnp.ndarray
    pr_rep: jnp.ndarray     # [NB]
    pr_pos: jnp.ndarray     # [NB, 3]
    pr_cls: jnp.ndarray     # [NB, 2]
    pr_id: jnp.ndarray      # [NB]
    pr_r: jnp.ndarray       # [NB]
    pr_q: jnp.ndarray       # [NB] MAP-class confidence max(ps) * max(pc) (post-hoc reporting-threshold tuning)
    gt_alive: jnp.ndarray   # [NT]
    gt_pos: jnp.ndarray     # [NT, 3]
    gt_cls: jnp.ndarray     # [NT, 2]
    gt_id: jnp.ndarray      # [NT]
    rob_pos: jnp.ndarray    # [3]
    energy: jnp.ndarray
    lam_sum: jnp.ndarray
    n_det: jnp.ndarray      # detections this step (all sensors, incl. false alarms)
    n_fa: jnp.ndarray
    goal: jnp.ndarray = 0.0      # [3] commanded waypoint after the autopilot (believed frame)
    goal_m: jnp.ndarray = 0.0    # [3] the method's own goal before routing
    bump: jnp.ndarray = False    # robot stalled on an obstacle this step
    nav_err: jnp.ndarray = 0.0   # [3] believed minus true position (frame error of the reported picture)
    n_bad: jnp.ndarray = 0       # non-finite track existences zeroed this step (runner guard; should stay 0)
    lamp: jnp.ndarray = 0.0      # mean commanded lamp level x duty over present lamps (diagnostic: light energy)
    spd: jnp.ndarray = 0.0       # commanded speed fraction of v_max (diagnostic: propulsion energy)


def _device_w(suite, robot):
    w = 0.0
    for slot in suite:
        w = w + jnp.where(getattr(robot, slot.mount).present > 0, slot.module.power_w(slot.spec), 0.0)
    return w


def _local_fields(world, p, h):
    ny, nx = world.medium.c530.shape
    j = jnp.clip((p[0] / h).astype(jnp.int32), 0, nx - 1)
    i = jnp.clip((p[1] / h).astype(jnp.int32), 0, ny - 1)
    return world.medium.c530[i, j], 1.0 / jnp.maximum(world.medium.vis_m[i, j], 1.0), world.geom.floor[i, j]


def make_episode(cfg_w, bc: pmb.BeliefCfg, ec: EpisodeCfg, suite, policy, params, pstate_init=None):
    """Returns run(world, robot, key) -> (final belief, Trace stacked over time). Single env; vmap outside."""
    is_asv = cfg_w.domain == "asv"
    is_water = 0.0 if is_asv else 1.0
    dt = cfg_w.dt
    n_epochs = int(round(ec.t_max / (dt * ec.epoch_steps)))

    def run(world, robot, key):
        pstate = jnp.zeros(()) if pstate_init is None else pstate_init(world)
        robot_g = robot
        dev_w = _device_w(suite, robot)
        hull = robot.hull
        def sim_step(carry, key):
            world, rs, b, cmd, ctx = carry
            k = jax.random.split(key, 4 + 2 * len(suite))
            world = TG.step(world, k[0], cfg_w)
            c_loc, iv_loc, floor_loc = _local_fields(world, rs.pos, cfg_w.h)
            if not is_asv:
                cmd = cmd._replace(goal=cmd.goal.at[2].set(floor_loc + ec.altitude + rs.nav_err[2]))
            rs = R.step(rs, cmd, robot_g.hull, robot_g.cam, robot_g.lamps, dev_w, robot_g.lamp_w, world.geom, cfg_w.h,
                        world.medium.current, world.medium.sea_state, world.t, dt, k[1])
            world = SD.stir(world, rs.pos, cfg_w, rs.vel)   # thruster-stirred sediment (ROV; no-op in air)
            if not is_asv and ec.med_view and not M.old("medview"):
                c_loc = S.view_turbidity(world, robot_g, rs, cfg_w)
            lights = S.robot_lights(robot_g, rs)
            b = pmb.predict(b, bc, cfg_w, dt, pmb.frame_q(hull, rs, dt))
            n_det = jnp.zeros((), jnp.int32)
            n_fa = jnp.zeros((), jnp.int32)
            for si, slot in enumerate(suite):
                dets = S.look(slot, world, robot_g, rs, lights, k[2 + 2 * si], cfg_w)
                tab, omni = ctx.tabs[si], TB.is_omni(slot)
                lpd = pmb.lam_pd(b, bc, cfg_w, slot, robot_g, rs, tab, omni)
                b = pmb.update_sensor(b, bc, cfg_w, slot, si, robot_g, rs, dets, lpd, is_water, tab, omni)
                n_det = n_det + dets.valid.sum()
                n_fa = n_fa + (dets.valid & (dets.gid < 0)).sum()
                if slot.maps:
                    rays = S.map_rays(slot, world, robot_g, rs, cfg_w, k[3 + 2 * si], lights)
                    b = pmb.update_occupancy(b, cfg_w, rays)
            b = pmb.merge_duplicates(b, bc)
            b = nav.mark_bump(b, cfg_w.h, rs.bump_xy + rs.nav_err[:2], rs.bump)
            b = pmb.update_density(b, bc, cfg_w)
            # local medium estimate (stand-in for veil/lidar-return estimation; SYSTEM.md D2, D7)
            nz = jax.random.normal(k[-1], (2,))
            med = b.med
            med = med._replace(c530=(1 - ec.med_alpha) * med.c530 + ec.med_alpha * c_loc * (1 + ec.med_noise * nz[0]),
                               inv_vis=(1 - ec.med_alpha) * med.inv_vis + ec.med_alpha * iv_loc * (1 + ec.med_noise * nz[1]))
            b = b._replace(med=med)
            T = world.targets
            rep, ppos, pcls, plab = pmb.picture(b, bc, is_asv)
            gpos = T.pos.at[:, 2].set(jnp.where(is_asv, 0.0, T.pos[:, 2]))
            tr = Trace(t=world.t, pr_rep=rep, pr_pos=ppos, pr_cls=pcls, pr_id=plab, pr_r=b.tr.r, pr_q=jnp.max(b.tr.ps, 1) * jnp.max(b.tr.pc, 1), gt_alive=T.alive,
                       gt_pos=gpos, gt_cls=jnp.stack([T.phys.shape, T.phys.colour], 1), gt_id=T.gid,
                       rob_pos=rs.pos, energy=rs.energy_wh, lam_sum=b.lam.sum(), n_det=n_det, n_fa=n_fa,
                       goal=cmd.goal, goal_m=cmd.goal, bump=rs.bump, nav_err=rs.nav_err)
            return (world, rs, b, cmd, ctx), tr

        def epoch(carry, key):
            world, rs, b, cmd, ctx, ps = carry
            kp, ks = jax.random.split(key)
            ctx = ctx._replace(tabs=TB.build_suite(suite, robot_g, rs, b.med, is_water, is_asv))
            cmd, ps = policy(params, b, rs, robot_g, ps, kp, ctx)
            cmd = nav.autopilot(cmd, b, cfg_w.h, rs)                 # shared obstacle-aware routing (D15)
            (world, rs, b, cmd, ctx), trs = jax.lax.scan(sim_step, (world, rs, b, cmd, ctx),
                                                        jax.random.split(ks, ec.epoch_steps))
            trs = jax.tree.map(lambda a: a[ec.trace_every - 1::ec.trace_every], trs)
            return (world, rs, b, cmd, ctx, ps), trs


        k0, k1, k2 = jax.random.split(key, 3)
        rs = R.init_state(robot.hull, world.home, yaw=jnp.pi / 2, key=k0)
        c_loc, iv_loc, floor_loc = _local_fields(world, world.home, cfg_w.h)
        b = pmb.init(cfg_w, bc, M.MediumEst(c530=c_loc, inv_vis=iv_loc, ambient_lux=world.medium.ambient_lux))
        W, H = cfg_w.extent
        ctx = Ctx(h=cfg_w.h, home=world.home, is_asv=is_asv, cruise_z=floor_loc + ec.altitude,
                  box_origin=jnp.array([0.1 * W, 0.1 * H]), box_extent=jnp.array([0.8 * W, 0.8 * H]))
        # placeholder of the right shape (the epoch builds the real tables before any use); avoids a second copy of
        # the full-physics table graph in the compiled program
        shp = jax.eval_shape(lambda r, m: TB.build_suite(suite, robot, r, m, is_water, is_asv), rs, b.med)
        ctx = ctx._replace(tabs=jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), shp))
        cmd0 = R.Command(goal=world.home, speed=jnp.zeros(()), gaze=world.home + jnp.array([0., 10., 0.]),
                         lamp_aim=jnp.tile(world.home, (R.NL, 1)), lamp_level=jnp.zeros(R.NL), lamp_duty=jnp.ones(R.NL))
        carry = (world, rs, b, cmd0, ctx, pstate)
        carry, trs = jax.lax.scan(epoch, carry, jax.random.split(k1, n_epochs))
        trs = jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), trs)
        return carry[2], carry[1], trs

    return run
