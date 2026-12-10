"""Team runner (BRIEF level 2: fixed uneven teams, realistic comms, coordination spectrum). SYSTEM.md D3, D7, D9.

Same split-jit structure as run/runner.py (truth step, belief step, tables, decision; host loop over epochs/steps;
vmapped over environments), with a static number NR of robots per env, vmapped over robots inside every piece:

  truth   world motion; every robot's dynamics (own hull, battery, navigation error); robot-robot contact (a robot
          whose move would overlap another's old or new footprint is held: no shared cell, no passing through);
          every robot's full-physics looks with ALL robots' lamps in the scene (a teammate's lamp lights my target
          and glares when it is in my field of view: phys/camera handles any lamp list); thruster-stirred sediment
          (world/sediment.stir) once per step from every robot's true pose, one shared plume field; teammates seen
          by each robot's ranging sensors (sense_mates: FOV, range window, line of sight)
  avoid   every step, between the waypoint and the thrusters: each robot steers clear of teammates it BELIEVES are
          near (own ranging fixes or comms-propagated positions; plan/team_avoid.py), never of true positions
  comms   messages scheduled in the decision piece are fused when their delivery time has passed (belief/team.py:
          covariance intersection for tracks, min-fusion for search digests, header -> teammate model)
  belief  per robot, from its own sensors (identical code path to the single-robot runner)
  tables  per robot (its own mounts and believed medium)
  decide  per robot; the coordination mode (plan/team.py) decides teammate prediction, joint sweeps, what to send;
          the channel (world/comms.py) arbitrates airtime and samples loss/latency (truth side)

With NR = 1 and mode 'indep' every array the single-robot runner produces is reproduced (tests/test_team.py and
`python -m lumen.run.team_runner equiv`): robot 0 uses exactly the single runner's random keys and code path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..belief import model as M
from ..belief import pmb
from ..belief import team as BT
from ..plan import nav
from ..plan import scheduler as SC
from ..plan import tables as TB
from ..plan import team as PT
from ..plan import team_avoid as TA
from ..platform import robot as R
from ..sense import measure as S
from ..world import comms as CM
from ..world import sediment as SD
from ..world import targets as TG
from ..world.raycast import ray_vis
from ..core.types import SurfacePhys
from .episode import Ctx, EpisodeCfg, Trace, _device_w, _local_fields


@dataclass(frozen=True)
class TeamCfg:
    mode: str = "indep"                 # indep | share | joint | voi
    chan: CM.ChannelSpec = field(default_factory=lambda: CM.WL_M64)
    share_every_s: float = 8.0          # (b) field-practice broadcast period per robot (ASSUMED, swept 4-30 s)
    n_sweeps: int = 2                   # (c) coordinate-ascent rounds
    kappa: float = 1e-3                 # (d) channel shadow price, Q-hat s per s of airtime (ASSUMED, swept 0-3e-3)
    spacing: float = 0.0                # launch spacing (m); 0 -> 2 m ROV, 4 m ASV
    predict: bool = True                # (c, d) plan on teammates' predicted looks (False: ablation)


class Pending(NamedTuple):
    msg: BT.Msg              # leaves [NR_sender, ...]: latest message per sender
    hdr: jnp.ndarray         # [NRs, NRr] bool: header still to be delivered
    trk: jnp.ndarray         # [NRs, NRr, KM] bool
    t: jnp.ndarray           # [NRs, NRr] delivery time (s)


class Comms(NamedTuple):
    bits: jnp.ndarray        # [NR] cumulative bits sent
    msgs: jnp.ndarray        # [NR] cumulative messages sent
    rx: jnp.ndarray          # [NR] cumulative headers received
    contact: jnp.ndarray     # [NR] cumulative robot-robot contact steps
    want: jnp.ndarray        # [NR] cumulative messages wanted (incl. not fitting in the epoch)
    avoid: jnp.ndarray       # [NR] cumulative steps with the teammate-avoidance layer active
    seen: jnp.ndarray        # [NR] cumulative teammate fixes from the robot's own ranging sensors


def team_starts(world_np, nr, cfg_w, spacing=0.0):
    """Launch positions (host side, from the launch site like a real deployment): home, then alternately left/right
    of it along x, then rows behind, each checked free of truth geometry with a margin."""
    h = cfg_w.h
    sp = spacing or (4.0 if cfg_w.domain == "asv" else 2.0)
    home = np.asarray(world_np.home, np.float32)
    occ = np.asarray(world_np.geom.occ)
    ny, nx = occ.shape
    out = [home]
    cands = []
    for row in range(0, 6):
        for k in range(1, 8):
            for sgn in (-1, 1):
                cands.append(home + np.array([sgn * k * sp, -row * sp, 0.0], np.float32))
    for c in cands:
        if len(out) >= nr:
            break
        j, i = int(c[0] / h), int(c[1] / h)
        r = int(np.ceil(1.0 / h))
        if not (r <= i < ny - r and r <= j < nx - r) or occ[i - r:i + r + 1, j - r:j + r + 1].any():
            continue
        if min(np.linalg.norm(c[:2] - o[:2]) for o in out) < 0.9 * sp:
            continue
        out.append(c)
    while len(out) < nr:
        out.append(home + np.array([0.0, -sp * len(out), 0.0], np.float32))
    return np.stack(out[:nr])


def _rkeys(keys, nr):
    """Per-robot copies of a key array: robot 0 gets the keys unchanged (N = 1 equivalence), robot r folds in r."""
    def one(r):
        f = jax.vmap(lambda k: jax.random.fold_in(k, r)) if keys.ndim == 2 else (lambda k: jax.random.fold_in(k, r))
        return jnp.where(r == 0, keys, f(keys))
    return jax.vmap(one)(jnp.arange(nr))


def _rmap(nr, f, in_axes=0):
    """vmap over robots; with one robot, call f unbatched (squeeze, call, expand) so the compiled graph is the single
    runner's (a size-1 vmap changes XLA fusion and float rounding, enough to flip near-tie decisions)."""
    if nr > 1:
        return jax.vmap(f, in_axes=in_axes)
    from jax import tree_util as tu

    def g(*args):
        axes = in_axes if isinstance(in_axes, (tuple, list)) else (in_axes,) * len(args)
        sq = []
        for ax, a in zip(axes, args):
            if ax is None:
                sq.append(a)
            elif ax == 0:
                sq.append(jax.tree.map(lambda x: x[0], a))
            else:                                    # pytree prefix of axes (None / 0 per field)
                sq.append(tu.tree_map(lambda axx, x: x if axx is None else jax.tree.map(lambda y: y[0], x), ax, a,
                                      is_leaf=lambda z: z is None))
        return jax.tree.map(lambda x: jnp.asarray(x)[None], f(*sq))
    return g


def resolve_contacts(rs_old, rs_new, radius, active):
    """Hold robot i at its old pose when its new footprint overlaps another robot's old footprint, or a lower-index
    robot's new footprint (yield rule). The result has no overlaps if the old poses had none."""
    po, pn = rs_old.pos, rs_new.pos
    nr = po.shape[0]
    rr = radius[:, None] + radius[None, :]
    off = ~jnp.eye(nr, dtype=bool) & active[:, None] & active[None, :]
    d_old = jnp.linalg.norm(pn[:, None] - po[None, :], axis=-1)
    d_new = jnp.linalg.norm(pn[:, None] - pn[None, :], axis=-1)
    lower = jnp.arange(nr)[None, :] < jnp.arange(nr)[:, None]
    hold = jnp.any(off & ((d_old < rr) | (lower & (d_new < rr))), axis=1)
    pos = jnp.where(hold[:, None], po, pn)
    vel = jnp.where(hold[:, None], 0.0, rs_new.vel)
    return rs_new._replace(pos=pos, vel=vel), hold


def sense_mates(world, robots, rs, active, key, suite, cfg_w):
    """Teammates seen by each robot's own ranging sensors (sonar, lidar; the camera is not used): hull inside the
    sensor's horizontal FOV and range window (crop and the medium-limited max range as for mapping), clear geometric
    line of sight, detected with P_D_HULL. Returns fixes in the OBSERVER's believed frame: meas [NR, NR, 2],
    ok [NR, NR], var [NR, NR]."""
    nr = rs.pos.shape[0]
    is_water = 0.0 if cfg_w.domain == "asv" else 1.0
    fields = S._fields(world)
    ny, nx = world.medium.c530.shape
    surf = SurfacePhys(rho_nir=world.geom.rho_nir, ts_db_m2=world.geom.sb_db)
    k_det, k_n = jax.random.split(key)
    ok = jnp.zeros((nr, nr), bool)
    rng = jnp.full((nr, nr), jnp.inf)
    for slot in suite:
        if not slot.maps or hasattr(slot.module, "map_range_lit"):
            continue
        half_h, _, r_min, r_max = slot.module.fov(slot.spec)

        def one(robot_i, rs_i):
            m = getattr(robot_i, slot.mount)
            pose = R.mount_pose(rs_i, m, jnp.zeros(2))
            jj = jnp.clip((pose.pos[0] / cfg_w.h).astype(jnp.int32), 0, nx - 1)
            ii = jnp.clip((pose.pos[1] / cfg_w.h).astype(jnp.int32), 0, ny - 1)
            med = S.medium_from(is_water, world.medium.c530[ii, jj], 1.0 / jnp.maximum(world.medium.vis_m[ii, jj], 1.0),
                                world.medium.ambient_lux)
            rmax = jnp.minimum(slot.module.max_map_range(S.true_spec(slot, world), pose, med, surf), r_max)
            d = rs.pos - pose.pos[None]
            r = jnp.linalg.norm(d[:, :2], axis=1)
            fwd = pose.R[:, 0]
            az = jnp.arctan2(d[:, 1], d[:, 0]) - jnp.arctan2(fwd[1], fwd[0])
            az = jnp.abs(jnp.arctan2(jnp.sin(az), jnp.cos(az)))
            clear = jax.vmap(lambda p: ray_vis(world.geom, fields, cfg_w.h, pose.pos, p, cfg_w.ray_samples // 2)[0])(rs.pos)
            inside = (az <= half_h) & (r >= jnp.maximum(r_min, slot.crop_r)) & (r <= rmax) & (clear > 0.5)
            return inside & (m.present > 0), r
        ins, r = jax.vmap(one)(robots, rs)
        ok = ok | ins
        rng = jnp.where(ins, jnp.minimum(rng, r), rng)
    off = ~jnp.eye(nr, dtype=bool) & active[:, None] & active[None, :]
    ok = ok & off & (jax.random.uniform(k_det, (nr, nr)) < TA.P_D_HULL)
    sig = TA.SIG0_M + TA.SIG_R * jnp.where(ok, rng, 0.0)
    me_b = (rs.pos + rs.nav_err)[:, :2]
    meas = me_b[:, None, :] + (rs.pos[None, :, :2] - rs.pos[:, None, :2]) + sig[..., None] * jax.random.normal(k_n, (nr, nr, 2))
    return meas, ok, sig ** 2


def make_team_runner(cfg_w, bc: pmb.BeliefCfg, ec: EpisodeCfg, suite, policy, params, pstate_init, nr: int,
                     tc: TeamCfg = TeamCfg()):
    """Returns run(worlds, robots, starts, keys, active=None, prof=None) -> (beliefs, robot states, trace dict)."""
    is_asv = cfg_w.domain == "asv"
    is_water = 0.0 if is_asv else 1.0
    dt = cfg_w.dt
    n_epochs = int(round(ec.t_max / (dt * ec.epoch_steps)))
    ns = len(suite)
    mode = PT.MODES[tc.mode]
    sched = isinstance(params, SC.SchedParams)
    hook_on = sched and nr > 1 and mode in (PT.MODE_JOINT, PT.MODE_VOI) and tc.predict
    chan = tc.chan
    epoch_s = dt * ec.epoch_steps
    k_ep = max(1, int(round(tc.share_every_s / epoch_s)))
    # joint mode adds the search digest only when the link can carry every robot's header + digest + 2 entries per
    # epoch (EvoLogics, radio); on a 64 bit/s modem a 338-bit header+digest never fits a 4 s epoch (230 bits)
    cap_epoch = chan.bitrate_bps * epoch_s * (1.0 - chan.guard)
    dig_bits = BT.n_digest(cfg_w, bc) * BT.DIG_BITS_PER_CELL
    with_dig = mode == PT.MODE_JOINT and cap_epoch >= nr * (BT.HDR_BITS + dig_bits + 2 * BT.TRK_BITS)

    # ---------------------------------------------------------------- truth (one env, all robots)
    def truth_step(world, rs, cmd, robots, active, key):
        k = jax.random.split(key, 2 + 2 * ns)
        world = TG.step(world, k[0], cfg_w)
        rk = _rkeys(k[1:], nr)                                         # [NR, 1 + 2 ns, 2]

        def move(rs_r, cmd_r, robot_r, kr, act):
            c_loc, iv_loc, floor_loc = _local_fields(world, rs_r.pos, cfg_w.h)
            if not is_asv:
                cmd_r = cmd_r._replace(goal=cmd_r.goal.at[2].set(floor_loc + cmd_r.alt + rs_r.nav_err[2]))
            cmd_m = cmd_r._replace(speed=cmd_r.speed * act)
            rs2 = R.step(rs_r, cmd_m, robot_r.hull, robot_r.cam, robot_r.lamps, _device_w(suite, robot_r), robot_r.lamp_w,
                         world.geom, cfg_w.h, world.medium.current, world.medium.sea_state, world.t, dt, kr[0])
            return rs2, cmd_r, c_loc, iv_loc

        rs2, cmd, c_loc, iv_loc = _rmap(nr, move)(rs, cmd, robots, rk, active.astype(jnp.float32))
        if nr > 1:
            rs2, hold = resolve_contacts(rs, rs2, robots.hull.radius, active)
        else:
            hold = jnp.zeros(1, bool)
        # thruster-stirred sediment: one shared plume field, every (active) robot stirs it after all have stepped
        p_st = jnp.where(active[:, None], rs2.pos, rs2.pos + jnp.array([0.0, 0.0, 1e3]))
        world = SD.stir(world, p_st, cfg_w, rs2.vel)
        if not is_asv and ec.med_view and not M.old("medview"):     # camera-view turbidity reading (2026-12-06)
            c_loc = _rmap(nr, lambda robot_r, rs_r: S.view_turbidity(world, robot_r, rs_r, cfg_w))(robots, rs2)
        lr = _rmap(nr, S.robot_lights)(robots, rs2)
        lights = jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), lr)       # every lamp in the scene

        def sense(robot_r, rs_r, kr):
            dets, rays = [], []
            for si, slot in enumerate(suite):
                dets.append(S.look(slot, world, robot_r, rs_r, lights, kr[1 + 2 * si], cfg_w))
                if slot.maps:
                    rays.append(S.map_rays(slot, world, robot_r, rs_r, cfg_w, kr[2 + 2 * si], lights))
            return tuple(dets), tuple(rays)

        dets, rays = _rmap(nr, sense)(robots, rs2, rk)
        if nr > 1:
            seen = sense_mates(world, robots, rs2, active, jax.random.fold_in(key, 7), suite, cfg_w)
        else:
            seen = None
        return world, rs2, cmd, (dets, rays, c_loc, iv_loc), hold, seen

    # ---------------------------------------------------------------- comms delivery (one env)
    def deliver(b, mates, pend, robots):
        t = b.t[0]
        due = pend.hdr & (pend.t <= t + 1e-6)                             # [NRs, NRr]
        nv = jax.vmap(BT.nav_var)(robots.hull, b.t)

        def recv(b_j, mt_j, j, nv_j):
            def body(c, i):
                bb, mt = c
                m = jax.tree.map(lambda a: a[i], pend.msg)
                ok = due[i, j]
                bb, tt, tv = BT.fuse_msg(bb, bc, cfg_w, m, ok, pend.trk[i, j], nv_j, mt.tt, mt.tv)
                return (bb, BT.update_mates(mt, i, m, ok)._replace(tt=tt, tv=tv)), None
            (b2, mt2), _ = jax.lax.scan(body, (b_j, mt_j), jnp.arange(nr))
            anyd = jnp.any(due[:, j])
            return jax.tree.map(lambda a, c: jnp.where(anyd, c, a), b_j, b2), mt2

        b, mates = jax.vmap(recv)(b, mates, jnp.arange(nr), nv)
        return b, mates, pend._replace(hdr=pend.hdr & ~due), due.sum(0)

    # ---------------------------------------------------------------- belief (one robot; same as runner.belief_step)
    def belief_step(b, rs, world, sensed, tabs, robot, key, cmd, goal_m):
        dets_all, rays_all, c_loc, iv_loc = sensed
        b = pmb.predict(b, bc, cfg_w, dt, pmb.frame_q(robot.hull, rs, dt))
        n_det = jnp.zeros((), jnp.int32)
        n_fa = jnp.zeros((), jnp.int32)
        n_bad = jnp.zeros((), jnp.int32)
        ri = 0
        for si, slot in enumerate(suite):
            dets = dets_all[si]
            tab, omni = tabs[si], TB.is_omni(slot)
            lpd = pmb.lam_pd(b, bc, cfg_w, slot, robot, rs, tab, omni, alt=cmd.alt)
            b = pmb.update_sensor(b, bc, cfg_w, slot, si, robot, rs, dets, lpd, is_water, tab, omni)
            okr = jnp.isfinite(b.tr.r)
            n_bad = n_bad + (~okr).sum()
            b = b._replace(tr=b.tr._replace(r=jnp.where(okr, b.tr.r, 0.0)))
            n_det = n_det + dets.valid.sum()
            n_fa = n_fa + (dets.valid & (dets.gid < 0)).sum()
            if slot.maps:
                b = pmb.update_occupancy(b, cfg_w, rays_all[ri])
                ri += 1
        b = pmb.merge_duplicates(b, bc)
        b = nav.mark_bump(b, cfg_w.h, rs.bump_xy + rs.nav_err[:2], rs.bump)
        b = pmb.update_density(b, bc, cfg_w)
        nz = jax.random.normal(key, (2,))
        med = b.med
        med = med._replace(c530=(1 - ec.med_alpha) * med.c530 + ec.med_alpha * c_loc * (1 + ec.med_noise * nz[0]),
                           inv_vis=(1 - ec.med_alpha) * med.inv_vis + ec.med_alpha * iv_loc * (1 + ec.med_noise * nz[1]))
        b = b._replace(med=med)
        T = world.targets
        rep, ppos, pcls, plab = pmb.picture(b, bc, is_asv)
        gpos = T.pos.at[:, 2].set(jnp.where(is_asv, 0.0, T.pos[:, 2]))
        tr = Trace(t=world.t, pr_rep=rep, pr_pos=ppos, pr_cls=pcls, pr_id=plab, pr_r=b.tr.r,
                   pr_q=jnp.max(b.tr.ps, 1) * jnp.max(b.tr.pc, 1), gt_alive=T.alive,
                   gt_pos=gpos, gt_cls=jnp.stack([T.phys.shape, T.phys.colour], 1), gt_id=T.gid,
                   rob_pos=rs.pos, energy=rs.energy_wh, lam_sum=b.lam.sum(), n_det=n_det, n_fa=n_fa,
                   goal=cmd.goal, goal_m=goal_m, bump=rs.bump, nav_err=rs.nav_err, n_bad=n_bad,
                   lamp=jnp.sum(rs.lamp_level * rs.lamp_duty) / jnp.maximum(jnp.sum(robot.lamps.present > 0), 1),
                   spd=cmd.speed)
        if nr == 1:
            return b, tr
        # diagnostics for the cue-and-identify analysis (truth ids; never read by belief or planners): which targets
        # the camera detected this step, which detections carried class evidence, and the camera boresight
        ci = [k for k, sl in enumerate(suite) if sl.name == "cam"]
        if ci:
            dc = dets_all[ci[0]]
            hit = dc.valid[None, :] & (dc.gid[None, :] == T.gid[:, None])                # [NT, M]
            cam_det = jnp.any(hit, 1)
            cam_id = jnp.any(hit & jnp.any(dc.attr >= 0, -1)[None, :], 1)
            bore = R.mount_pose(rs, robot.cam, rs.cam_pt).R[:, 0]
        else:
            cam_det = cam_id = jnp.zeros(T.gid.shape, bool)
            bore = jnp.zeros(3)
        return b, tr, dict(cam_det=cam_det, cam_id=cam_id, cam_bore=bore)

    def belief_team(b, rs, world, sensed, tabs, robots, key, cmd, goal_m):
        dets, rays, c_loc, iv_loc = sensed
        bk = _rkeys(key, nr)
        return _rmap(nr, lambda b_, rs_, d_, r_, c_, i_, t_, rob, k_, cm, g: belief_step(b_, rs_, world, (d_, r_, c_, i_), t_, rob, k_, cm, g))(
            b, rs, dets, rays, c_loc, iv_loc, tabs, robots, bk, cmd, goal_m)

    def tables(rs, med, robots, alt):
        return _rmap(nr, lambda r_, m_, rob, a: TB.build_suite(suite, rob, r_, m_, is_water, is_asv, a))(rs, med, robots, alt)

    # ---------------------------------------------------------------- decide (one env, all robots)
    ctx_axes = Ctx(h=None, home=None, is_asv=None, cruise_z=None, box_origin=None, box_extent=None, tabs=0, alt=0)

    def plan_all(b, rs, ps, keys, ctx, robots, mates):
        tabs_all = ctx.tabs

        def one(i, b_i, rs_i, ps_i, k_i, ctx_i, robot_i, mt_i):
            ctx_i = ctx_i._replace(h=cfg_w.h, is_asv=is_asv)
            if sched:
                pw = robot_i.hull.hotel_w + _device_w(suite, robot_i)
                hook = None
                if sched and nr > 1 and mode != PT.MODE_INDEP:
                    z_s = (rs_i.pos + rs_i.nav_err)[2]

                    def hook(pb):
                        pb = PT.leave_identified(pb, b_i, mt_i, robot_i, b_i.t, params.d0)
                        if hook_on:
                            pb = PT.apply_mates(pb, i, mt_i, robots, tabs_all, suite, params, b_i.t, z_s, dt)
                        if mode == PT.MODE_SECTOR:
                            pb = PT.sector_hook(pb, i, nr, ctx_i.box_origin, ctx_i.box_extent,
                                                (robot_i.cam.present > 0) | (robot_i.thermal.present > 0))
                        return pb
                cmd, ps2 = SC.plan(params, b_i, rs_i, robot_i, ps_i, k_i, ctx_i, suite, bc, cfg_w, pw, ec.t_max,
                                   pb_hook=hook)
            else:
                cmd, ps2 = policy(params, b_i, rs_i, robot_i, ps_i, k_i, ctx_i)
            cmd = cmd._replace(alt=jnp.where(cmd.alt < 0, -cmd.alt, jnp.asarray(ctx_i.alt, jnp.float32)).astype(jnp.float32))
            if nr > 1:
                has_cam = robots.cam.present > 0
                cmd = PT.escort(i, rs_i, robot_i, mt_i, robots, has_cam, b_i.t, ctx_i, cmd)
            return cmd, ps2

        return _rmap(nr, one, in_axes=(0, 0, 0, 0, 0, ctx_axes, 0, 0))(jnp.arange(nr), b, rs, ps, keys, ctx, robots, mates)

    def _intent(cmd):
        return cmd.goal[:, :2], cmd.gaze[:, :2], cmd.lamp_level[:, 0]

    def decide(b, rs, ps, key, ctx, robots, mates, sent, pend, cm, ep, active):
        ctx = ctx._replace(h=cfg_w.h, is_asv=is_asv)
        rk = _rkeys(key, nr)
        kc = jax.random.fold_in(key, 7777)
        t = b.t[0]
        ex_air = jnp.zeros(())
        ex_bits = jnp.zeros(nr)
        if mode == PT.MODE_JOINT and nr > 1:
            for s in range(tc.n_sweeps - 1):            # coordinate ascent: plan, exchange intents, best-respond
                cmd_s, _ = plan_all(b, rs, ps, rk, ctx, robots, mates)
                g, gz, lv = _intent(cmd_s)
                hb = jnp.full(nr, float(BT.HDR_BITS))
                snt, n_s, bits, t0 = CM.arbitrate(chan, active, hb, BT.TRK_BITS, jnp.zeros(nr, jnp.int32),
                                                  -((jnp.arange(nr) + ep + s) % nr).astype(jnp.float32), epoch_s)
                hok, _, _ = CM.deliver(chan, jax.random.fold_in(kc, s), rs.pos, snt, n_s, bits, t0, 1, BT.TRK_BITS, hb)
                me = (rs.pos + rs.nav_err)[:, :2]

                def upd(a, v):                              # receiver j, sender i: a [NRr, NRs, ...], v [NRs, ...]
                    okb = jnp.swapaxes(hok, 0, 1).reshape(hok.shape + (1,) * (v.ndim - 1))
                    return jnp.where(okb, v[None], a)
                mates = BT.Mates(pos=upd(mates.pos, me), goal=upd(mates.goal, g), gaze=upd(mates.gaze, gz),
                                 lev=upd(mates.lev, lv), t=upd(mates.t, jnp.full(nr, t)),
                                 valid=mates.valid | jnp.swapaxes(hok, 0, 1), tt=mates.tt, tv=mates.tv)
                ex_air = ex_air + CM.airtime(chan, bits.sum())
                ex_bits = ex_bits + bits
        cmd, ps = plan_all(b, rs, ps, rk, ctx, robots, mates)
        goal_m = cmd.goal
        g, gz, lv = _intent(cmd)
        # ---- what to send
        r = b.tr.r
        idx = jnp.arange(nr)
        if mode == PT.MODE_INDEP or nr == 1:
            want = jnp.zeros(nr, bool)
            prio = jnp.zeros_like(r)
            parb = jnp.zeros(nr)
        elif mode in (PT.MODE_SHARE, PT.MODE_SECTOR):
            want = (((ep - idx) % k_ep) == 0) & active
            prio = jnp.where(r >= 0.3, r, 0.0)
            parb = -((idx + ep) % nr).astype(jnp.float32)
        elif mode == PT.MODE_JOINT:
            want = active
            prio = jnp.where(r >= 0.1, r, 0.0)
            parb = -((idx + ep) % nr).astype(jnp.float32)
        else:                                               # MODE_VOI
            def v1(i, b_i, rs_i, robot_i, tab_i, mt_i, snt_i, g_i, lv_i, mu_i):
                p, val, cost = PT.voi(i, b_i, bc, cfg_w, rs_i, robot_i, tab_i, mt_i, snt_i, robots, ctx.tabs, suite,
                                      params, chan, g_i, lv_i, dt, tc.kappa)
                e_cost = mu_i * chan.tx_w * CM.airtime(chan, BT.HDR_BITS + jnp.sum(p > 0) * BT.TRK_BITS) / 3600.0
                return p, val - cost - e_cost
            mu = ps.mu if sched else jnp.zeros(nr)
            prio, net = jax.vmap(v1)(idx, b, rs, robots, ctx.tabs, mates, sent, g, lv, mu)
            want = (net > 0) & active
            parb = net
        # contact reports carry a robot's OWN contacts only (no relaying: a relayed copy echoes the receiver's own
        # class evidence back to it), and class fields only from robots with an identity sensor
        own = (b.tr.seen & (BT.SEEN_TEAM - 1)) > 0
        prio = jnp.where(own, prio, 0.0)
        has_id = (robots.cam.present > 0) | (robots.thermal.present > 0)
        n_units = jnp.minimum(jnp.sum(prio > 0, axis=1), BT.KM).astype(jnp.int32)
        msgs = jax.vmap(lambda b_i, rs_i, h_i, gi, gzi, li, pi, hi: BT.make_msg(b_i, bc, cfg_w, rs_i, h_i, (gi, gzi, li), pi, with_dig, hi))(
            b, rs, robots.hull, g, gz, lv, prio, has_id)
        hdr_bits = jnp.full(nr, float(BT.HDR_BITS)) + (BT.n_digest(cfg_w, bc) * BT.DIG_BITS_PER_CELL if with_dig else 0.0)
        snt, n_s, bits, t0 = CM.arbitrate(chan, want, hdr_bits, BT.TRK_BITS, n_units, parb,
                                          jnp.maximum(epoch_s - ex_air, 0.0))
        msgs = msgs._replace(tn=jnp.minimum(msgs.tn, n_s))
        hok, tok, delay = CM.deliver(chan, kc, rs.pos, snt, n_s, bits, t0 + ex_air, BT.KM, BT.TRK_BITS, hdr_bits)
        hok = hok & active[None, :]
        pend = Pending(msg=jax.tree.map(lambda new, old: jnp.where(snt.reshape((-1,) + (1,) * (new.ndim - 1)), new, old), msgs, pend.msg),
                       hdr=jnp.where(snt[:, None], hok, pend.hdr), trk=jnp.where(snt[:, None, None], tok, pend.trk),
                       t=jnp.where(snt[:, None], t + delay, pend.t))
        sent2 = jax.vmap(BT.mark_sent)(sent, b, prio, n_s, g, jnp.full(nr, t))
        sent = jax.tree.map(lambda new, old: jnp.where(snt.reshape((-1,) + (1,) * (new.ndim - 1)), new, old), sent2, sent)
        bits_all = bits + ex_bits
        e_tx = chan.tx_w * CM.airtime(chan, bits_all) / 3600.0
        rs = rs._replace(energy_wh=rs.energy_wh + e_tx)
        cm = cm._replace(bits=cm.bits + bits_all, msgs=cm.msgs + snt.astype(jnp.int32), want=cm.want + want.astype(jnp.int32))
        cmd = _rmap(nr, lambda c_, b_, r_: nav.autopilot(c_, b_, cfg_w.h, r_))(cmd, b, rs)
        return cmd, ps, goal_m, rs, mates, sent, pend, cm

    # ---------------------------------------------------------------- init (one env)
    def init(world, robots, starts, key):
        ks = _rkeys(key, nr)

        def one(robot_r, st, k):
            return R.init_state(robot_r.hull, st, yaw=jnp.pi / 2, key=k)
        rs = _rmap(nr, one)(robots, starts, ks)
        c_loc, iv_loc, floor_loc = _local_fields(world, world.home, cfg_w.h)
        cl = jax.vmap(lambda p: _local_fields(world, p, cfg_w.h))(starts)
        b = _rmap(nr, lambda c, iv: pmb.init(cfg_w, bc, M.MediumEst(c530=c, inv_vis=iv, ambient_lux=world.medium.ambient_lux)))(cl[0], cl[1])
        W, H = cfg_w.extent
        ctx = Ctx(h=jnp.zeros(()), home=world.home, is_asv=jnp.zeros(()), cruise_z=floor_loc + ec.altitude,
                  box_origin=jnp.array([0.1 * W, 0.1 * H]), box_extent=jnp.array([0.8 * W, 0.8 * H]), tabs=(),
                  alt=jnp.full(nr, ec.altitude, jnp.float32))
        cmd = jax.vmap(lambda st: R.Command(goal=st, speed=jnp.zeros(()), gaze=st + jnp.array([0., 10., 0.]),
                                            lamp_aim=jnp.tile(st, (R.NL, 1)), lamp_level=jnp.zeros(R.NL),
                                            lamp_duty=jnp.ones(R.NL), alt=jnp.asarray(ec.altitude, jnp.float32)))(starts)
        ps = jax.vmap(lambda st: jnp.zeros(()) if pstate_init is None else pstate_init(world._replace(home=st)))(starts)
        mates = jax.vmap(lambda _: BT.mates_init(starts[:, :2], nb=bc.nb))(jnp.arange(nr))
        sent = jax.vmap(lambda st: BT.sent_init(bc.nb, st[:2]))(starts)
        m0 = jax.vmap(lambda b_i, rs_i, h_i: BT.make_msg(b_i, bc, cfg_w, rs_i, h_i, (jnp.zeros(2), jnp.zeros(2), jnp.zeros(())),
                                                         jnp.zeros(bc.nb), with_dig))(b, rs, robots.hull)
        pend = Pending(msg=m0, hdr=jnp.zeros((nr, nr), bool), trk=jnp.zeros((nr, nr, BT.KM), bool),
                       t=jnp.full((nr, nr), jnp.inf))
        z = jnp.zeros(nr)
        cm = Comms(bits=z, msgs=z.astype(jnp.int32), rx=z.astype(jnp.int32), contact=z.astype(jnp.int32),
                   want=z.astype(jnp.int32), avoid=z.astype(jnp.int32), seen=z.astype(jnp.int32))
        return rs, b, ctx, cmd, ps, mates, sent, pend, cm

    # ---------------------------------------------------------------- teammate avoidance (one env; belief only)
    def near_step(near, seen, t):
        meas, ok, var = seen
        near = jax.vmap(TA.near_update)(near, meas, ok, var, t)
        return near, ok.sum(1).astype(jnp.int32)

    def avoid_step(cmd, rs, near, mates, robots, t, active, held):
        nv = jax.vmap(BT.nav_var)(robots.hull, t)

        def one(i, c, rs_i, n_i, mt_i, nv_i, t_i, h_i):
            pos, sig, known = TA.estimate(i, n_i, mt_i, robots, t_i, nv_i, nv)
            return TA.avoid(i, c, rs_i, robots, pos, sig, known, active, h_i)
        return jax.vmap(one)(jnp.arange(nr), cmd, rs, near, mates, nv, t, held)

    def strong(f):                  # as runner.py: strong-typed outputs (stable cache keys, no retrace)
        def g(*a):
            return jax.tree.map(lambda x: x.astype(x.dtype), f(*a))
        return g

    V = lambda f, ax: jax.jit(jax.vmap(strong(f), in_axes=ax))
    j_near = V(near_step, (0, 0, 0))
    j_avoid = V(avoid_step, (0, 0, 0, 0, None, 0, None, 0))
    j_truth = V(truth_step, (0, 0, 0, None, None, 0))
    j_deliver = V(deliver, (0, 0, 0, None))
    j_belief = V(belief_team, (0, 0, 0, 0, 0, None, 0, 0, 0))
    j_tables0 = V(tables, (0, 0, None, 0))
    # as in runner.py: tables on the default device (GPU), compiled once per (domain, batch) into the persistent
    # cache; LUMEN_TABLES_CPU=1 restores the CPU build
    import os as _os
    if jax.default_backend() != "cpu" and _os.environ.get("LUMEN_TABLES_CPU", "0") == "1":
        _cpu, _dflt = jax.devices("cpu")[0], jax.devices()[0]

        def j_tables(rs, med, robots, alt):
            out = j_tables0(*(jax.device_put(x, _cpu) for x in (rs, med, robots, alt)))
            return jax.device_put(out, _dflt)
    else:
        j_tables = j_tables0
    j_decide = V(decide, (0, 0, 0, 0, 0, None, 0, 0, 0, 0, None, None))
    j_cov = jax.jit(jax.vmap(jax.vmap(lambda t: TB.coverage_score(t, cue_id=ec.alt_mode == 2))))
    j_cov_det = jax.jit(jax.vmap(jax.vmap(lambda t: TB.coverage_score(t, cue_id=False))))
    j_init = V(init, (0, None, 0, 0))
    split = jax.jit(jax.vmap(lambda k: jax.random.split(k, 4)))
    split2 = jax.jit(jax.vmap(lambda k: jax.random.split(k, 2)))

    def run(worlds, robots, starts, keys, active=None, prof=None):
        import time as _time

        def T(name, f, *a):
            if prof is None:
                return f(*a)
            t0 = _time.perf_counter()
            out = jax.block_until_ready(f(*a))
            prof[name] = prof.get(name, 0.0) + _time.perf_counter() - t0
            return out
        E = keys.shape[0]
        active = jnp.ones(nr, bool) if active is None else jnp.asarray(active, bool)
        kk = split2(keys)
        rs, b, ctx, cmd, ps, mates, sent, pend, cm = j_init(worlds, robots, jnp.asarray(starts), kk[:, 0])
        near = jax.tree.map(lambda a: jnp.broadcast_to(a, (E, nr) + a.shape), TA.near_init(nr))
        hold = jnp.zeros((E, nr), bool)
        key = kk[:, 1]
        world = worlds
        traces, ctr, diag = [], [], []
        alt = None
        _t0, _prog = _time.perf_counter(), _os.environ.get("LUMEN_PROGRESS", "0") == "1"
        for ep in range(n_epochs):
            if _prog and ep % 25 == 0:
                print(f"  epoch {ep}/{n_epochs} {_time.perf_counter() - _t0:.0f}s", flush=True)
            if ep % ec.tables_every == 0:
                if ec.alt_auto and not is_asv and (ep // ec.tables_every) % 4 == 0:
                    opts = [T("tables", j_tables, rs, b.med, robots, jnp.full((E, nr), a, jnp.float32)) for a in TB.ALT_OPTIONS]
                    sc = jnp.stack([T("tables", j_cov, o) for o in opts])                 # [n_alt, E, NR]
                    if ec.alt_mode == 2:
                        # a robot that cannot identify (sonar only: p_id = 0) scores 0 at every altitude under
                        # cue-to-identify coverage, and argmax would send it to the lowest option (pre-tag review
                        # 2026-12-07); such a robot keeps the detection-coverage choice (alt_mode 0)
                        sc_det = jnp.stack([T("tables", j_cov_det, o) for o in opts])
                        sc = jnp.where(jnp.all(sc <= 0.0, axis=0)[None], sc_det, sc)
                    k = jnp.argmax(sc, axis=0)
                    alt = jnp.asarray(TB.ALT_OPTIONS, jnp.float32)[k]
                    ie, ir = jnp.arange(E)[:, None], jnp.arange(nr)[None, :]
                    tabs = jax.tree.map(lambda *xs: jnp.stack(xs)[k, ie, ir], *opts)
                else:
                    alt = jnp.full((E, nr), ec.altitude, jnp.float32) if not (ec.alt_auto and not is_asv) else alt
                    tabs = T("tables", j_tables, rs, b.med, robots, alt)
            ctx = ctx._replace(tabs=tabs, alt=alt)
            ks = split(key)
            key = ks[:, 0]
            cmd, ps, goal_m, rs, mates, sent, pend, cm = T("decide", j_decide, b, rs, ps, ks[:, 1], ctx, robots, mates,
                                                           sent, pend, cm, ep, active)
            for st in range(ec.epoch_steps):
                ks = split(key)
                key = ks[:, 0]
                if nr > 1:
                    cmd_s, av = T("avoid", j_avoid, cmd, rs, near, mates, robots, b.t, active, hold)
                    world, rs, cmd_o, sensed, hold, seen = T("truth", j_truth, world, rs, cmd_s, robots, active, ks[:, 1])
                    cmd = cmd_o._replace(goal=cmd_o.goal.at[..., :2].set(cmd.goal[..., :2]))
                    near, nseen = T("avoid", j_near, near, seen, b.t)
                    b, mates, pend, nrx = T("comms", j_deliver, b, mates, pend, robots)
                    cm = cm._replace(rx=cm.rx + nrx, contact=cm.contact + hold.astype(jnp.int32),
                                     avoid=cm.avoid + av.astype(jnp.int32), seen=cm.seen + nseen)
                else:
                    world, rs, cmd, sensed, hold, _ = T("truth", j_truth, world, rs, cmd, robots, active, ks[:, 1])
                out = T("belief", j_belief, b, rs, world, sensed, tabs, robots, ks[:, 2], cmd, goal_m)
                b, tr = out[0], out[1]
                if (st + 1) % ec.trace_every == 0:
                    traces.append(tr)
                    ctr.append(cm)
                    if nr > 1:
                        diag.append(out[2])
        # stack each leaf on the device, then one device->host copy per leaf (as runner.py: per-step copies hit the
        # container pids limit)
        stk = lambda xs: jax.tree.map(lambda *a: np.asarray(jnp.stack(a, axis=1)), *xs)
        if nr > 1:
            run.last_diag = stk(diag)
        return b, rs, stk(traces), stk(ctr)

    return run


# -------------------------------------------------------------------------------------------- N = 1 equivalence
EQ_KEYS = ("rob_pos", "pr_rep", "pr_pos", "pr_cls", "pr_r", "gt_pos", "gt_alive", "lam_sum", "energy", "n_det", "n_fa",
           "goal_m", "bump", "n_bad")


def equivalence(domain="asv", method="lumen", seeds=(0, 1), t_max=40.0, tol=1e-4, verbose=True, self_check=False):
    """Run the single-robot runner and the team runner with N = 1 (mode indep) on the same worlds and keys; return
    the list of arrays that differ (empty = equivalent). self_check: compare the single runner with a second run of
    itself instead (the backend's run-to-run noise floor: GPU scatter-adds are not deterministic)."""
    from ..world import gen
    from . import compare as CP
    from . import suites
    from .runner import make_runner
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    suite = suites.real_suite(domain)
    robot = suites.real_robot(domain)
    bc = pmb.BeliefCfg()
    worlds_np = [gen.make_world(cfg, s, t_max=t_max) for s in seeds]
    worlds = gen.stack(worlds_np)
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds) + 1000)
    pol, params, pinit = CP.method(method, domain, suite, bc, cfg, robot, t_max)
    ec = CP.episode_cfg(method, domain, t_max)
    _, _, tr1 = make_runner(cfg, bc, ec, suite, pol, params, pinit)(worlds, robot, keys)
    robots = jax.tree.map(lambda a: a[None], robot)
    starts = np.stack([team_starts(w, 1, cfg) for w in worlds_np])
    if self_check:
        _, _, tr2 = make_runner(cfg, bc, ec, suite, pol, params, pinit)(worlds, robot, keys)
        trT = jax.tree.map(lambda a: np.asarray(a)[:, :, None], tr2)
    else:
        _, _, trT, _ = make_team_runner(cfg, bc, ec, suite, pol, params, pinit, 1)(worlds, robots, starts, keys)
    bad = []
    for k in EQ_KEYS:
        a = np.asarray(getattr(tr1, k))
        c = np.asarray(getattr(trT, k))[:, :, 0]
        if a.shape != c.shape:
            bad.append((k, "shape", a.shape, c.shape))
        elif a.dtype.kind in "biu":
            n = int((a != c).sum())
            if n:
                bad.append((k, "int", n, a.size))
        else:
            d = float(np.nanmax(np.abs(a - c))) if a.size else 0.0
            if d > tol * max(float(np.nanmax(np.abs(a))) if a.size else 1.0, 1.0):
                bad.append((k, "float", d))
    if verbose:
        what = "single vs single (noise floor)" if self_check else "N=1 equivalence"
        print(f"{what} {jax.default_backend()} {domain}/{method} seeds {list(seeds)} t {t_max}: " + ("EQUIVALENT" if not bad else str(bad)))
    return bad


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "equiv":
        dom = sys.argv[2] if len(sys.argv) > 2 else "asv"
        meth = sys.argv[3] if len(sys.argv) > 3 else "lumen"
        tm = float(sys.argv[4]) if len(sys.argv) > 4 else 40.0
        equivalence(dom, meth, t_max=tm, self_check=len(sys.argv) > 5 and sys.argv[5] == "self")
