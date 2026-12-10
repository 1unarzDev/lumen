"""Planner predicted-vs-realised check: finds bugs in the world or in the robot's own sensor model (SYSTEM.md D2, D9).

    python -m lumen.run.predcheck --domain rov --seeds 0:4 --t 300 --method lumen --tag pw1 [--tuned] [--world JSON]
                                  [--robot '{"sonar": false}'] [--knobs JSON]

Re-runs the split-jit episode with the same pieces and the same random streams as run/runner.py (so the executed
episode is the runner's episode; tests/test_predcheck.py checks this), plus two diagnostic pieces that read the state
and change nothing:

  per step, per sensor, per true target  predicted pD = what the robot believes for a target at the true target's
      position with its true nominal shape: capability table (lower envelope, as the filter) x believed line of sight
      (occupancy belief) x vertical-FOV factor, clipped to pd_max, i.e. exactly the filter's per-track pD formula;
      truth pD = sense/measure.look's cap.p_det x clear x seen_ok; realised = the detection the runner drew.
      Decomposition columns (truth side, toward the table's assumptions): cap_aim = truth capability with every lamp
      aimed at the target within its own pan/tilt; cap_aim_nom = the same with the shape's nominal physics. So
      cap -> cap_aim isolates lamp aim, cap_aim -> cap_aim_nom target colour/size, cap_aim_nom -> pred_tab the
      believed medium (c_bel vs path c_path), table geometry (seabed placement, horizontal range, tilt) and the
      world's per-seed sensor parameters (measure.true_spec; the tables keep the nominal spec).
      Also the filter's own expected detection counts at the realised pose: sum r_i pD_i over tracks and
      sum lam pD over the undetected-intensity grid.
  per decision epoch (scheduler methods)  the chosen macro-action re-rolled with the planner's own rollout model
      (scheduler._look) over the executed window (epoch_steps x dt, one look per step, straight-line motion as the
      planner assumes): expected detections of existing tracks (sum r_i tdet_i), expected newly discovered targets
      (pool growth), predicted Q-hat change; against the realised counts and the realised Q-hat change.

Outputs results/predcheck_<domain>_<tag>.csv (calibration: sensor x range bin x predicted-pD bin, with mean predicted,
mean truth pD, realised detection rate, n; also split by target class and by ROV altitude), results/predcheck_<domain>_
<tag>_epochs.csv (per epoch) and a printed summary flagging bins with |predicted - realised| > 0.15 and n >= 30.
"realised existing-track detections" = detections of true targets that had a believed track (r > 0.05) within d0 of
them (believed frame) at the start of the epoch; "realised new" = distinct true targets first detected in the window
with no such track (re-detections of lost or badly localised targets count again); "realised first" = targets
detected for the first time in the episode. These are proximity proxies for the filter's association (not exposed).
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from ..belief import model as M
from ..belief import pmb
from ..belief.pmb import BeliefCfg
from ..plan import nav
from ..plan import scheduler as SC
from ..plan import tables as TB
from ..platform import robot as R
from ..sense import measure as S
from ..world import catalog as C
from ..world import gen
from ..world import sediment as SD
from ..world import targets as TG
from ..world.raycast import ray_pclear, ray_vis
from . import batch as B
from . import compare as CP
from .episode import Ctx, Trace, _device_w, _local_fields
from .runner import Sensed

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R_EDGES = {"asv": (0, 3, 6, 10, 15, 20, 30, 45, 70, 100, 150), "rov": (0, 1, 2, 3, 4, 6, 8, 12, 16, 25, 40)}
P_EDGES = (0.0, 0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)
ALT_EDGES = (0.0, 1.25, 2.0, 3.0, 99.0)
FLAG_DP, FLAG_N = 0.15, 30


# ------------------------------------------------------------------------------------------------ diagnostic pieces
def truth_pd(slot, world, robot, rs, lights, cfg, decompose=False):
    """measure.look's per-target detection probability (before the Bernoulli draw) and its parts. [NT] each."""
    is_asv = cfg.domain == "asv"
    is_water = 0.0 if is_asv else 1.0
    T = world.targets
    m = getattr(robot, slot.mount)
    pt = rs.cam_pt if slot.pt == "cam" else jnp.zeros(2)
    pose = R.mount_pose(rs, m, pt)
    fields = S._fields(world)
    tp = S.target_point(T, is_asv)
    spec_t = S.true_spec(slot, world)          # the world's sensor (per-seed parameters); tables keep slot.spec

    blur = S.camera_blur_kw(slot)

    def one(p_t, phys_t, shape_t, v_t):
        clear, fm = ray_vis(world.geom, fields, cfg.h, pose.pos, p_t, cfg.ray_samples)
        lv = jax.vmap(lambda lp: ray_vis(world.geom, fields, cfg.h, lp, p_t, cfg.ray_samples // 2)[0])(lights.pos)
        med = S.medium_from(is_water, fm[0], fm[1], S.ambient_at(world, p_t[2]))
        kw = dict(ang_rate=R.los_rate(rs.cam_w, pose.pos, rs.vel + S._cur3(world), p_t, v_t)) if blur else {}
        cap = slot.module.capability(spec_t, pose, lights, lv, p_t, phys_t, med, **kw)
        if not decompose:
            return cap.p_det, clear, fm[0], cap.p_det, cap.p_det, cap.p_attr[0], cap.p_attr[0], cap.p_attr[0]
        # decomposition toward the table's assumptions: (1) every lamp aimed at this target within its own pan/tilt
        # (the table aims lamps at each table point; truth lamps point at the commanded gaze), (2) plus the nominal
        # physics of the target's shape (tables: nominal grey target, no per-target colour/size)
        lamp_pt = jax.vmap(lambda lm: R._aim_pt(rs, lm, p_t, jnp.zeros(2)))(robot.lamps)
        l_aim = S.robot_lights(robot, rs._replace(lamp_pt=lamp_pt))
        cap_a = slot.module.capability(spec_t, pose, l_aim, lv, p_t, phys_t, med, **kw)
        ph_n = jax.tree.map(lambda x: x[shape_t], M.NOMINAL)
        cap_an = slot.module.capability(spec_t, pose, l_aim, lv, p_t, ph_n, med, **kw)
        return cap.p_det, clear, fm[0], cap_a.p_det, cap_an.p_det, cap.p_attr[0], cap_a.p_attr[0], cap_an.p_attr[0]

    cap_pd, clear, c_path, cap_aim, cap_aim_nom, ps_t, ps_a, ps_an = jax.vmap(one)(tp, T.phys, T.phys.shape, T.vel)
    seen_ok = T.alive & (T.exposed | (not is_asv))
    p = cap_pd * clear * seen_ok * (m.present > 0)
    rng = jnp.linalg.norm(tp - pose.pos, axis=1)
    p = jnp.where(rng >= slot.crop_r, p, 0.0)
    return dict(truth_pd=p, cap_pd=cap_pd, cap_aim=cap_aim, cap_aim_nom=cap_aim_nom, clear=clear, seen=seen_ok,
                ps_truth=ps_t,     # P(shape report correct | detected): measure.look draws the report from cap.p_attr
                ps_aim=ps_a, ps_aim_nom=ps_an,   # the same with lamps aimed at the target / plus nominal physics
                c_path=c_path, r_slant=rng,
                r_horiz=jnp.linalg.norm((tp - pose.pos)[:, :2], axis=1), tz=tp[:, 2])


def believed_pd(slot, b, bc, cfg_w, robot, rs, tab, pts_b, shape_idx):
    """The filter's per-track pD formula (pmb.update_sensor) for hypothetical tracks at believed points pts_b [N, 3]."""
    tab = TB.rate_view(tab, TB.extra_rate(robot, rs))      # as pmb.update_sensor: blur at the own rotation rate
    omni = TB.is_omni(slot)
    occ_p = pmb.los_occ(b, bc, cfg_w.h)
    spos, yaw = TB.sensor_frame(slot, robot, rs)
    lev = TB.level_index(rs.lamp_level[0])
    hv = pmb._hv(slot, robot, rs, omni)                              # same table read as pmb (hfov)
    c = TB.belief_points(tab, omni, spos, yaw, pts_b, shape_idx, lev, hv=hv)
    los = jax.vmap(lambda p3: ray_pclear(occ_p, cfg_w.h, spos, p3, 96))(pts_b)
    vf = jnp.where(omni, 1.0, TB.vfov(slot, robot, rs, pts_b))      # same gate as pmb.update_sensor
    pd = jnp.clip(c["pd"] * los * vf, 0.0, bc.pd_max)
    # believed P(shape report correct): the filter's attribute likelihood reads the table's p_shape at the detection
    # for a BALL (pmb.update_sensor cap_d); ps_true = the same table for the target's true shape
    ps_ball = TB.belief_points(tab, omni, spos, yaw, pts_b, jnp.full_like(shape_idx, 0) + C.BALL, lev, hv=hv)["p_shape"]
    return dict(pred_pd=pd, pred_tab=c["pd"], los_b=los, vf=vf, ps_ball=ps_ball, ps_true=c["p_shape"])


def make_diag_runner(cfg_w, bc, ec, suite, policy, params, pinit=None, sched=None):
    """Like runner.make_runner (same pieces, same key splits) plus diagnostics. sched = (power_w, t_max) for scheduler
    methods (SC.SchedParams params): enables per-epoch predictions. Returns run(worlds, robot, keys) -> dict."""
    is_asv = cfg_w.domain == "asv"
    is_water = 0.0 if is_asv else 1.0
    dt = cfg_w.dt
    n_epochs = int(round(ec.t_max / (dt * ec.epoch_steps)))
    ns = len(suite)
    d0 = B.D0[cfg_w.domain]

    # ---- the runner's pieces, verbatim (keep in step with run/runner.py; tests/test_predcheck.py compares traces)
    def truth_step(world, rs, cmd, robot, key):
        k = jax.random.split(key, 2 + 2 * ns)
        world = TG.step(world, k[0], cfg_w)
        c_loc, iv_loc, floor_loc = _local_fields(world, rs.pos, cfg_w.h)
        if not is_asv:
            cmd = cmd._replace(goal=cmd.goal.at[2].set(floor_loc + cmd.alt + rs.nav_err[2]))
        rs = R.step(rs, cmd, robot.hull, robot.cam, robot.lamps, _device_w(suite, robot), robot.lamp_w, world.geom,
                    cfg_w.h, world.medium.current, world.medium.sea_state, world.t, dt, k[1])
        world = SD.stir(world, rs.pos, cfg_w, rs.vel)
        if not is_asv and ec.med_view and not M.old("medview"):     # camera-view turbidity reading (2026-12-06)
            c_loc = S.view_turbidity(world, robot, rs, cfg_w)
        lights = S.robot_lights(robot, rs)
        dets, rays = [], []
        for si, slot in enumerate(suite):
            dets.append(S.look(slot, world, robot, rs, lights, k[2 + 2 * si], cfg_w))
            if slot.maps:
                rays.append(S.map_rays(slot, world, robot, rs, cfg_w, k[3 + 2 * si], lights))
        return world, rs, cmd, Sensed(tuple(dets), tuple(rays), c_loc, iv_loc)

    def belief_step(b, rs, world, sensed, tabs, robot, key, cmd, goal_m):
        b = pmb.predict(b, bc, cfg_w, dt, pmb.frame_q(robot.hull, rs, dt))
        n_det = jnp.zeros((), jnp.int32)
        n_fa = jnp.zeros((), jnp.int32)
        n_bad = jnp.zeros((), jnp.int32)
        ri = 0
        for si, slot in enumerate(suite):
            dets = sensed.dets[si]
            tab, omni = tabs[si], TB.is_omni(slot)
            lpd = pmb.lam_pd(b, bc, cfg_w, slot, robot, rs, tab, omni, alt=cmd.alt)
            b = pmb.update_sensor(b, bc, cfg_w, slot, si, robot, rs, dets, lpd, is_water, tab, omni)
            okr = jnp.isfinite(b.tr.r)
            n_bad = n_bad + (~okr).sum()
            b = b._replace(tr=b.tr._replace(r=jnp.where(okr, b.tr.r, 0.0)))
            n_det = n_det + dets.valid.sum()
            n_fa = n_fa + (dets.valid & (dets.gid < 0)).sum()
            if slot.maps:
                b = pmb.update_occupancy(b, cfg_w, sensed.rays[ri])
                ri += 1
        b = pmb.merge_duplicates(b, bc)
        b = nav.mark_bump(b, cfg_w.h, rs.bump_xy + rs.nav_err[:2], rs.bump)
        b = pmb.update_density(b, bc, cfg_w)
        nz = jax.random.normal(key, (2,))
        med = b.med
        med = med._replace(c530=(1 - ec.med_alpha) * med.c530 + ec.med_alpha * sensed.c_loc * (1 + ec.med_noise * nz[0]),
                           inv_vis=(1 - ec.med_alpha) * med.inv_vis + ec.med_alpha * sensed.iv_loc * (1 + ec.med_noise * nz[1]))
        b = b._replace(med=med)
        T = world.targets
        rep, ppos, pcls, plab = pmb.picture(b, bc, is_asv)
        gpos = T.pos.at[:, 2].set(jnp.where(is_asv, 0.0, T.pos[:, 2]))
        tr = Trace(t=world.t, pr_rep=rep, pr_pos=ppos, pr_cls=pcls, pr_id=plab, pr_r=b.tr.r, pr_q=jnp.max(b.tr.ps, 1) * jnp.max(b.tr.pc, 1), gt_alive=T.alive,
                   gt_pos=gpos, gt_cls=jnp.stack([T.phys.shape, T.phys.colour], 1), gt_id=T.gid,
                   rob_pos=rs.pos, energy=rs.energy_wh, lam_sum=b.lam.sum(), n_det=n_det, n_fa=n_fa,
                   goal=cmd.goal, goal_m=goal_m, bump=rs.bump, nav_err=rs.nav_err, n_bad=n_bad)
        return b, tr

    def tables(rs, med, robot, alt):
        return TB.build_suite(suite, robot, rs, med, is_water, is_asv, alt)

    def decide(b, rs, ps, key, ctx, robot):
        ctx = ctx._replace(h=cfg_w.h, is_asv=is_asv)
        cmd, ps = policy(params, b, rs, robot, ps, key, ctx)
        # a policy may set its own ROV altitude by returning alt < 0 (|alt|; field-practice stack descends to identify)
        cmd = cmd._replace(alt=jnp.where(cmd.alt < 0, -cmd.alt, jnp.asarray(ctx.alt, jnp.float32)).astype(jnp.float32))
        return nav.autopilot(cmd, b, cfg_w.h, rs), ps, cmd.goal

    def init(world, robot, key):
        pstate = jnp.zeros(()) if pinit is None else pinit(world)
        rs = R.init_state(robot.hull, world.home, yaw=jnp.pi / 2, key=key)
        c_loc, iv_loc, floor_loc = _local_fields(world, world.home, cfg_w.h)
        b = pmb.init(cfg_w, bc, M.MediumEst(c530=c_loc, inv_vis=iv_loc, ambient_lux=world.medium.ambient_lux))
        W, H = cfg_w.extent
        ctx = Ctx(h=jnp.zeros(()), home=world.home, is_asv=jnp.zeros(()), cruise_z=floor_loc + ec.altitude,
                  box_origin=jnp.array([0.1 * W, 0.1 * H]), box_extent=jnp.array([0.8 * W, 0.8 * H]), tabs=(), alt=jnp.asarray(ec.altitude, jnp.float32))
        cmd = R.Command(goal=world.home, speed=jnp.zeros(()), gaze=world.home + jnp.array([0., 10., 0.]),
                        lamp_aim=jnp.tile(world.home, (R.NL, 1)), lamp_level=jnp.zeros(R.NL), lamp_duty=jnp.ones(R.NL),
                        alt=jnp.asarray(ec.altitude, jnp.float32))
        return rs, b, ctx, cmd, pstate

    # ---- diagnostics (read-only)
    def diag_step(b_prev, rs, world, sensed, tabs, robot, alt):
        T = world.targets
        lights = S.robot_lights(robot, rs)
        tp = S.target_point(T, is_asv)
        pts_b = tp + rs.nav_err[None]                        # true target in the robot's believed frame
        if is_asv:
            pts_b = pts_b.at[:, 2].set(0.0)
        # ROV hypotheses: the filter uses the track's believed z; a converged track sits at the target's true z
        pts_h = jax.vmap(lambda p, s: M.hyp_point(p[:2], p[2], is_asv, M.NOMINAL.height[s]))(pts_b, T.phys.shape)
        _, _, floor_r = _local_fields(world, rs.pos, cfg_w.h)
        ny, nx = world.geom.floor.shape
        jj = jnp.clip((tp[:, 0] / cfg_w.h).astype(jnp.int32), 0, nx - 1)
        ii = jnp.clip((tp[:, 1] / cfg_w.h).astype(jnp.int32), 0, ny - 1)
        dz_t = tp[:, 2] - world.geom.floor[ii, jj]
        tr = b_prev.tr
        near = jnp.linalg.norm(tr.x[None, :, :2] - pts_b[:, None, :2], axis=-1) < d0
        tracked = jnp.any(near & (tr.r[None] > 0.05), axis=1)
        out = []
        for si, slot in enumerate(suite):
            tab, omni = tabs[si], TB.is_omni(slot)
            tp_ = truth_pd(slot, world, robot, rs, lights, cfg_w, decompose=True)
            bp = believed_pd(slot, b_prev, bc, cfg_w, robot, rs, tab, pts_h, T.phys.shape)
            det = sensed.dets[si].valid[: T.gid.shape[0]]
            rep0 = sensed.dets[si].attr[: T.gid.shape[0], 0]
            # the filter's own expectations at the realised pose
            map_shape = jnp.argmax(tr.ps, axis=1)
            p3_tr = jax.vmap(lambda xy, z, hh: M.hyp_point(xy, z, is_asv, hh))(tr.x[:, :2], tr.z, M.NOMINAL.height[map_shape])
            bpt = believed_pd(slot, b_prev, bc, cfg_w, robot, rs, tab, p3_tr, map_shape)
            pd_tr = bpt["pred_pd"] * (tr.r > 0)
            if tr.pb is not None and not M.old("losmix"):   # the filter's own per-track pD (persistent blockage pb)
                pd_tr = jnp.clip(bpt["pred_tab"] * bpt["vf"], 0.0, bc.pd_max) * (1.0 - tr.pb) * (tr.r > 0)
            lpd = pmb.lam_pd(b_prev, bc, cfg_w, slot, robot, rs, tab, omni, alt=alt)
            lam_exp = jnp.sum(b_prev.lam.ravel() * pmb.coarse_free(b_prev, bc).ravel() * lpd)
            dts = sensed.dets[si]
            out.append(dict(det=det, ps_rep=det & (rep0 >= 0), ps_ok=det & (rep0 == T.phys.shape),
                            tracked=tracked, shape=T.phys.shape, colour=T.phys.colour, lux=world.medium.ambient_lux,
                            dz_t=dz_t, alt_r=rs.pos[2] - floor_r,
                            exp_trk=jnp.sum(tr.r * pd_tr), exp_new=lam_exp,
                            n_true=jnp.sum(det), n_fa=jnp.sum(dts.valid & (dts.gid < 0)),
                            c_stir_r=world.medium.c_stir[jnp.clip((rs.pos[1] / cfg_w.h).astype(jnp.int32), 0, ny - 1),
                                                         jnp.clip((rs.pos[0] / cfg_w.h).astype(jnp.int32), 0, nx - 1)]
                            if world.medium.c_stir is not None else jnp.zeros(()),
                            c_bel=b_prev.med.c530, lev=rs.lamp_level[0], w_ex=TB.extra_rate(robot, rs), **tp_, **bp))
        return tuple(out)

    def pred_epoch(b, rs, ps, key, ctx, robot, world):
        """Re-runs the scheduler's decision (same inputs and key -> same choice) and rolls the chosen macro-action over
        the executed window with the planner's rollout model."""
        ctx = ctx._replace(h=cfg_w.h, is_asv=is_asv)
        power_w, t_max = sched
        cmd, _, dbg = SC.plan(params, b, rs, robot, ps, key, ctx, suite, bc, cfg_w, power_w, t_max, debug=True)
        best = dbg["best"]
        gi, gm, li = dbg["GI"][best], dbg["GM"][best], dbg["LI"][best]
        pb0, goals, hold = dbg["pb0"], dbg["goals"], dbg["hold"]
        me = (rs.pos + rs.nav_err)[:2]
        hd = hold[gi]
        # the scheduler's own replay of the chosen macro-action over the executed window (scheduler.replay_window: the
        # same rollout model as its scoring, one look per step, epoch_s = epoch_steps x dt)
        assert int(round(params.epoch_s / dt)) == ec.epoch_steps, "SchedParams.epoch_s must match EpisodeCfg"
        T = world.targets
        pts_b = S.target_point(T, is_asv)[:, :2] + rs.nav_err[None, :2]
        near = jnp.linalg.norm(b.tr.x[None, :, :2] - pts_b[:, None], axis=-1) < d0
        tracked0 = jnp.any(near & (b.tr.r[None] > 0.05), axis=1) & T.alive
        # best score per candidate kind (frontier, lam, track, hold, prev): what the planner weighed against what
        GIa, K = dbg["GI"], goals.shape[0]
        kind = jnp.where(GIa < params.k_front, 0, jnp.where(GIa < params.k_front + params.k_lam, 1,
                         jnp.where(GIa < params.k_front + params.k_lam + params.k_trk, 2,
                                   jnp.where(GIa == K - 2, 3, jnp.where(GIa == K - 1, 4, 5)))))
        sc_kind = jnp.stack([jnp.max(jnp.where(kind == k, dbg["score"], -1e9)) for k in range(5)])
        return dict(sc_kind=sc_kind, q0_terms=dbg["q0_terms"], n_rep=jnp.sum(b.tr.r >= bc.report_r),
                    r_max=jnp.max(b.tr.r), q_max=jnp.max(jnp.where(b.tr.r > 0.3, jnp.max(b.tr.ps, 1) * jnp.max(b.tr.pc, 1), 0.0)),
                    c_bel=b.med.c530,pred_trk=dbg["win_trk"], pred_new=dbg["win_new"], q0=dbg["q0"],
                    pred_dq=dbg["win_dq"], score=dbg["score"][best], hold=hd, gaze_mode=gm, level=TB.LEVELS[li],
                    goal_kind=jnp.where(gi < params.k_front, 0, jnp.where(gi < params.k_front + params.k_lam, 1,
                                        jnp.where(gi < params.k_front + params.k_lam + params.k_trk, 2,
                                                  jnp.where(gi == goals.shape[0] - 2, 3,
                                                            jnp.where(gi == goals.shape[0] - 1, 4, 5))))),
                    pred_end=dbg["win_end"], goal_pred=cmd.goal[:2], tracked0=tracked0, me=me, n_trk=jnp.sum(b.tr.r > 0.05),
                    lam_sum=pb0.lam.sum(), **loc_forecast(pb0, b, pts_b, T, params))

    V = lambda f, ax: jax.jit(jax.vmap(f, in_axes=ax))
    j_truth = V(truth_step, (0, 0, 0, None, 0))
    j_belief = V(belief_step, (0, 0, 0, 0, 0, None, 0, 0, 0))
    j_tables0 = V(tables, (0, 0, None, 0))
    on_gpu = jax.default_backend() != "cpu"
    if on_gpu and os.environ.get("LUMEN_TABLES_CPU", "1") == "1":
        cpu, dflt = jax.devices("cpu")[0], jax.devices()[0]

        def j_tables(rs, med, robot, alt):
            out = j_tables0(jax.device_put(rs, cpu), jax.device_put(med, cpu), jax.device_put(robot, cpu),
                            jax.device_put(alt, cpu))
            return jax.device_put(out, dflt)
    else:
        j_tables = j_tables0
    j_decide = V(decide, (0, 0, 0, 0, 0, None))
    j_cov = jax.jit(jax.vmap(lambda t: TB.coverage_score(t, cue_id=ec.alt_mode == 2)))
    j_init = V(init, (0, None, 0))
    j_diag = V(diag_step, (0, 0, 0, 0, 0, None, 0))
    j_pred = V(pred_epoch, (0, 0, 0, 0, 0, None, 0)) if sched is not None else None
    split = jax.jit(jax.vmap(lambda k: jax.random.split(k, 4)))
    split2 = jax.jit(jax.vmap(lambda k: jax.random.split(k, 2)))

    def run(worlds, robot, keys):
        E = keys.shape[0]
        kk = split2(keys)
        rs, b, ctx, cmd, ps = j_init(worlds, robot, kk[:, 0])
        key = kk[:, 1]
        world = worlds
        traces, steps, epochs = [], [], []
        alt = jnp.full(E, ec.altitude, jnp.float32)
        for ep in range(n_epochs):
            if ep % ec.tables_every == 0:
                if ec.alt_auto and not is_asv and (ep // ec.tables_every) % 4 == 0:
                    opts = [j_tables(rs, b.med, robot, jnp.full(E, a, jnp.float32)) for a in TB.ALT_OPTIONS]
                    sc = jnp.stack([j_cov(t) for t in opts])
                    k = jnp.argmax(sc, axis=0)
                    alt = jnp.asarray(TB.ALT_OPTIONS, jnp.float32)[k]
                    tabs = jax.tree.map(lambda *xs: jnp.stack(xs)[k, jnp.arange(E)], *opts)
                else:
                    alt = jnp.full(E, ec.altitude, jnp.float32) if not (ec.alt_auto and not is_asv) else alt
                    tabs = j_tables(rs, b.med, robot, alt)
            ctx = ctx._replace(tabs=tabs, alt=alt)
            ks = split(key)
            key = ks[:, 0]
            pr = j_pred(b, rs, ps, ks[:, 1], ctx, robot, world) if j_pred is not None else None
            cmd, ps, goal_m = j_decide(b, rs, ps, ks[:, 1], ctx, robot)
            if pr is not None:
                pr = jax.tree.map(np.asarray, pr)
                pr["goal_exec"] = np.asarray(goal_m)[:, :2]
                pr["alt"] = np.asarray(alt)
                epochs.append(pr)
            for st in range(ec.epoch_steps):
                ks = split(key)
                key = ks[:, 0]
                b_prev = b
                world, rs, cmd, sensed = j_truth(world, rs, cmd, robot, ks[:, 1])
                b, tr = j_belief(b, rs, world, sensed, tabs, robot, ks[:, 2], cmd, goal_m)
                steps.append(_compact(jax.tree.map(np.asarray, j_diag(b_prev, rs, world, sensed, tabs, robot, alt)), ep))
                if (st + 1) % ec.trace_every == 0:
                    traces.append(tr)
        trs = jax.tree.map(lambda *a: np.stack([np.asarray(x) for x in a], axis=1), *traces)
        return dict(trace=trs, steps=steps, epochs=epochs, belief=b)

    return run


SAMPLE_KEYS = ("pred_pd", "pred_tab", "los_b", "vf", "truth_pd", "cap_pd", "cap_aim", "cap_aim_nom", "clear", "r_slant", "r_horiz", "dz_t", "tz",
               "c_path", "ps_truth", "ps_ball", "ps_true", "ps_rep", "ps_ok", "ps_aim", "ps_aim_nom")


def _compact(diag, ep):
    """Host side: keep target samples where either model gives pD > 0.01 (in view); per-sensor step sums."""
    out = []
    for si, d in enumerate(diag):
        E, NT = d["det"].shape
        keep = (np.maximum(d["pred_pd"], d["truth_pd"]) > 0.01) | d["det"]
        e_idx, t_idx = np.nonzero(keep)
        smp = {k: d[k][e_idx, t_idx] for k in SAMPLE_KEYS}
        smp.update(det=d["det"][e_idx, t_idx], tracked=d["tracked"][e_idx, t_idx], shape=d["shape"][e_idx, t_idx],
                   colour=d["colour"][e_idx, t_idx], lux=d["lux"][e_idx],
                   env=e_idx, tid=t_idx, alt_r=d["alt_r"][e_idx], c_stir_r=d["c_stir_r"][e_idx], c_bel=d["c_bel"][e_idx],
                   lev=d["lev"][e_idx], w_ex=d["w_ex"][e_idx])
        sums = dict(exp_trk=d["exp_trk"], exp_new=d["exp_new"], n_true=d["n_true"], n_fa=d["n_fa"],
                    det_all=d["det"], tracked=d["tracked"])
        out.append(dict(smp=smp, sums=sums, ep=ep))
    return out


LOC_H = (4.0, 20.0, 40.0)        # s: localisation forecast horizons (1, 5, 10 epochs of 4 s)


def loc_forecast(pb0, b, pts_b, T, params):
    """Planned track localisation over LOC_H with no looks, both rollout motion models: roll_motion (mean along the
    velocity estimate, the filter's OU variance; SC.roll_motion_step) and the old rule (mean fixed, variance
    s2 + vv H^2 / n_pts, what n_pts rollout points of H / n_pts s add). Class-mixture per-axis variance. Plus the true
    targets (believed frame) to score the forecast against the truth LOC_H later (host: loc_rows)."""
    mix = lambda s2: jnp.sum(pb0.tps * s2, axis=1)
    out = dict(loc_r=b.tr.r, loc_x0=pb0.tx, loc_pts=pts_b, loc_alive=T.alive, loc_tv=jnp.linalg.norm(T.vel[:, :2], axis=1))
    for H in LOC_H:
        pr = SC.roll_motion_step(pb0, H)
        out[f"loc_xm{H:g}"] = pr.tx
        out[f"loc_sm{H:g}"] = mix(pr.ts2)
        out[f"loc_so{H:g}"] = mix(pb0.ts2 + pb0.tvv * H * H / params.n_pts)
    return out


def loc_rows(epochs, seeds, d0, epoch_s=4.0):
    """Per (epoch, confirmed track r > 0.5 matched to a true target within d0, horizon): the planned per-axis variance
    (roll_motion / old) and the realised per-axis squared error |truth(t + H) - mean|^2 / 2 of the roll_motion mean and
    of the fixed mean."""
    rows = []
    n_ep = len(epochs)
    for ep in range(n_ep):
        pr = epochs[ep]
        for e in range(pr["q0"].shape[0]):
            d = np.linalg.norm(pr["loc_x0"][e][:, None] - pr["loc_pts"][e][None], axis=-1)
            d = np.where(pr["loc_alive"][e][None], d, np.inf)
            for i in np.nonzero(pr["loc_r"][e] > 0.5)[0]:
                j = int(np.argmin(d[i]))
                if not np.isfinite(d[i, j]) or d[i, j] > d0:
                    continue
                for H in LOC_H:
                    k = ep + int(round(H / epoch_s))
                    if k >= n_ep or not epochs[k]["loc_alive"][e][j]:
                        continue
                    tru = epochs[k]["loc_pts"][e][j]
                    rows.append(dict(seed=seeds[e], epoch=ep, H=H, moving=bool(pr["loc_tv"][e][j] > 0.05),
                                     v_true=float(pr["loc_tv"][e][j]),
                                     var_rm=float(pr[f"loc_sm{H:g}"][e][i]), var_old=float(pr[f"loc_so{H:g}"][e][i]),
                                     err2_rm=float(np.sum((tru - pr[f"loc_xm{H:g}"][e][i]) ** 2) / 2),
                                     err2_fix=float(np.sum((tru - pr["loc_x0"][e][i]) ** 2) / 2)))
    return rows


def loc_summary(rows, d0, out=print):
    if not rows:
        return
    out("localisation forecast (confirmed tracks, per-axis m^2; planned variance vs realised squared error; "
        "P(within d0/2) planned vs realised):")
    for H in LOC_H:
        for mv in (False, True):
            sub = [r for r in rows if r["H"] == H and r["moving"] == mv]
            if not sub:
                continue
            a = lambda k: np.array([r[k] for r in sub])
            q = lambda s2: np.mean(1 - np.exp(-(0.5 * d0) ** 2 / (2 * np.maximum(s2, 1e-4))))
            hit = lambda e2: np.mean(2 * e2 <= (0.5 * d0) ** 2)
            out(f"  H {H:4.0f} s {'moving' if mv else 'static'} n {len(sub):5d}: var roll_motion {a('var_rm').mean():8.3f} "
                f"old {a('var_old').mean():8.3f} | err2 moved mean {a('err2_rm').mean():8.3f} fixed mean "
                f"{a('err2_fix').mean():8.3f} | q_loc rm {q(a('var_rm')):.3f} old {q(a('var_old')):.3f} "
                f"realised moved {hit(a('err2_rm')):.3f} fixed {hit(a('err2_fix')):.3f}")


# ------------------------------------------------------------------------------------------------ host analysis
def calibration_rows(steps, suite, domain, seeds):
    """Long table of samples -> calibration rows (sensor x group x range bin x predicted-pD bin)."""
    from ..world import catalog as C
    shape_names = dict(enumerate(C.SHAPES))
    rows = []
    re_ = np.asarray(R_EDGES[domain], float)
    pe = np.asarray(P_EDGES)
    for si, slot in enumerate(suite):
        cat = {k: np.concatenate([s[si]["smp"][k] for s in steps]) for k in steps[0][si]["smp"]}
        if cat["pred_pd"].size == 0:
            continue
        rb = np.clip(np.digitize(cat["r_horiz"], re_) - 1, 0, len(re_) - 2)
        pb = np.clip(np.digitize(cat["pred_pd"], pe) - 1, 0, len(pe) - 2)
        ab = np.clip(np.digitize(cat["alt_r"], ALT_EDGES) - 1, 0, len(ALT_EDGES) - 2)
        groups = [("all", "all", np.ones_like(rb, bool))]
        for s in np.unique(cat["shape"]):
            groups.append(("class", shape_names.get(int(s), str(int(s))), cat["shape"] == s))
        for c in np.unique(cat["colour"]):
            groups.append(("colour", C.COLOURS[int(c)] if 0 <= int(c) < C.N_COLOUR else str(int(c)), cat["colour"] == c))
        for s in np.unique(cat["shape"]):
            for c in np.unique(cat["colour"][cat["shape"] == s]):
                groups.append(("class_colour", f"{shape_names.get(int(s), s)}/{C.COLOURS[int(c)]}",
                               (cat["shape"] == s) & (cat["colour"] == c)))
        for lo, hi, name in ((0.0, 0.02, "dark<0.02lx"), (0.02, 0.3, "moon"), (0.3, 1e9, "lit>=0.3lx")):
            groups.append(("lux", name, (cat["lux"] >= lo) & (cat["lux"] < hi)))
        if "w_ex" in cat:        # camera rotation rate beyond the table's nominal (turns, slew): blur calibration
            for lo, hi in ((0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 99.0)):
                groups.append(("w_ex", f"{lo:g}-{hi:g}", (cat["w_ex"] >= lo) & (cat["w_ex"] < hi)))
        if domain == "rov":
            for a in range(len(ALT_EDGES) - 1):
                groups.append(("alt", f"{ALT_EDGES[a]:g}-{ALT_EDGES[a + 1]:g}", ab == a))
            groups.append(("midwater", "dz>0.8m", cat["dz_t"] > 0.8))
            groups.append(("midwater", "seabed", cat["dz_t"] <= 0.8))
            groups.append(("stir", "c_stir>0.3", cat["c_stir_r"] > 0.3))
        for gk, gv, gm in groups:
            for i in range(len(re_) - 1):
                for j in range(len(pe) - 1):
                    m = gm & (rb == i) & (pb == j)
                    n = int(m.sum())
                    if n == 0:
                        continue
                    rows.append(dict(domain=domain, sensor=slot.name, group=gk, value=gv,
                                     r_lo=re_[i], r_hi=re_[i + 1], p_lo=pe[j], p_hi=min(pe[j + 1], 1.0), n=n,
                                     pred=float(cat["pred_pd"][m].mean()), truth=float(cat["truth_pd"][m].mean()),
                                     realised=float(cat["det"][m].mean()), pred_tab=float(cat["pred_tab"][m].mean()),
                                     los_b=float(cat["los_b"][m].mean()), vf=float(cat["vf"][m].mean()),
                                     clear=float(cat["clear"][m].mean()), cap=float(cat["cap_pd"][m].mean()),
                                     cap_aim=float(cat["cap_aim"][m].mean()), cap_aim_nom=float(cat["cap_aim_nom"][m].mean()),
                                     alt=float(cat["alt_r"][m].mean()), c_path=float(cat["c_path"][m].mean()),
                                     c_bel=float(cat["c_bel"][m].mean())))
    return rows


def shape_rows(steps, suite, domain):
    """Shape-attribute calibration on detections that carried a shape report: per sensor x class x range bin, the
    filter's believed P(report correct) (table p_shape for a BALL, as pmb.update_sensor reads it; ps_true: the table
    for the target's true shape) against the world's (cap.p_attr shape, measure.look draws the report from it) and the
    realised correct-report rate. Subsets: every reported detection, and each target's first reported detection per
    sensor (the report that seeds a track's class belief: its posterior for the reported class is about ps_ball).
    The filter's floor is 1/N_SHAPE (_attr_lik clamps p to >= 1/7); the camera's own floor is 1/spec.n_shape."""
    rows = []
    re_ = np.asarray(R_EDGES[domain], float)
    names = dict(enumerate(C.SHAPES))
    keys = ("ps_rep", "ps_ok", "ps_truth", "ps_ball", "ps_true", "r_horiz", "shape", "env", "tid", "pred_pd",
            "truth_pd", "ps_aim", "ps_aim_nom", "colour", "c_bel", "c_path")
    for si, slot in enumerate(suite):
        cat = {k: np.concatenate([s[si]["smp"][k] for s in steps]) for k in keys}
        m = cat["ps_rep"].astype(bool)
        if not m.any():
            continue
        first = np.zeros_like(m)
        seen = set()
        for i in np.nonzero(m)[0]:
            k = (int(cat["env"][i]), int(cat["tid"][i]))
            if k not in seen:
                seen.add(k)
                first[i] = True
        rb = np.clip(np.digitize(cat["r_horiz"], re_) - 1, 0, len(re_) - 2)
        for subset, sm in (("all_reports", m), ("first_report", first)):
            for cls in ["all"] + [int(x) for x in np.unique(cat["shape"][sm])]:
                cm = sm & ((cat["shape"] == cls) if cls != "all" else True)
                for i in [-1] + list(range(len(re_) - 1)):
                    mm = cm & ((rb == i) if i >= 0 else True)
                    n = int(mm.sum())
                    if n == 0:
                        continue
                    rows.append(dict(domain=domain, sensor=slot.name, subset=subset,
                                     cls=names.get(cls, cls) if cls != "all" else "all",
                                     r_lo=re_[i] if i >= 0 else 0.0, r_hi=re_[i + 1] if i >= 0 else re_[-1], n=n,
                                     ps_bel_ball=float(cat["ps_ball"][mm].mean()),
                                     ps_bel_true=float(cat["ps_true"][mm].mean()),
                                     ps_truth=float(cat["ps_truth"][mm].mean()),
                                     ps_aim=float(cat["ps_aim"][mm].mean()),
                                     ps_aim_nom=float(cat["ps_aim_nom"][mm].mean()),
                                     c_bel=float(cat["c_bel"][mm].mean()), c_path=float(cat["c_path"][mm].mean()),
                                     ps_real=float(cat["ps_ok"][mm].mean()),
                                     r_mean=float(cat["r_horiz"][mm].mean()),
                                     pd_pred=float(cat["pred_pd"][mm].mean()), pd_truth=float(cat["truth_pd"][mm].mean())))
    return rows


def epoch_rows(epochs, steps, suite, ec, seeds, domain):
    rows = []
    n_ep = len(epochs)
    ever = None                      # per env: true targets detected (by any sensor) at least once so far
    for ep in range(n_ep):
        pr = epochs[ep]
        st = [s for s in steps if s[0]["ep"] == ep]
        E = pr["q0"].shape[0]
        for e in range(E):
            tracked0 = pr["tracked0"][e]
            det_any = np.zeros_like(tracked0)
            real_trk = 0
            exp_trk = exp_new = n_fa = 0.0
            for s in st:
                for si in range(len(suite)):
                    d = s[si]["sums"]["det_all"][e]
                    det_any |= d
                    real_trk += int((d & tracked0).sum())
                    exp_trk += float(s[si]["sums"]["exp_trk"][e])
                    exp_new += float(s[si]["sums"]["exp_new"][e])
                    n_fa += float(s[si]["sums"]["n_fa"][e])
            real_new = int((det_any & ~tracked0).sum())
            if ever is None:
                ever = np.zeros((E,) + det_any.shape, bool)
            real_first = int((det_any & ~ever[e]).sum())
            ever[e] |= det_any
            q_next = epochs[ep + 1]["q0"][e] if ep + 1 < n_ep else np.nan
            rows.append(dict(domain=domain, seed=seeds[e], epoch=ep, t=ep * ec.epoch_steps * 0.5,
                             goal_kind=["frontier", "lam", "track", "hold", "prev", "view"][int(pr["goal_kind"][e])],
                             hold=bool(pr["hold"][e]), gaze=int(pr["gaze_mode"][e]), level=float(pr["level"][e]),
                             alt=float(pr["alt"][e]), n_trk=int(pr["n_trk"][e]), lam_sum=float(pr["lam_sum"][e]),
                             pred_trk=float(pr["pred_trk"][e]), filt_trk=exp_trk, real_trk=real_trk,
                             pred_new=float(pr["pred_new"][e]), filt_new=exp_new, real_new=real_new, real_first=real_first,
                             n_fa=n_fa,
                             q0=float(pr["q0"][e]), pred_dq=float(pr["pred_dq"][e]), real_dq=float(q_next - pr["q0"][e]),
                             score=float(pr["score"][e]),
                             **({f"sc_{n}": float(pr["sc_kind"][e][k]) for k, n in
                                 enumerate(("frontier", "lam", "track", "hold", "prev"))} if "sc_kind" in pr else {}),
                             **({"TP0": float(pr["q0_terms"][e][0]), "FP0": float(pr["q0_terms"][e][1]),
                                 "FN0": float(pr["q0_terms"][e][2]), "n_rep": int(pr["n_rep"][e]),
                                 "r_max": float(pr["r_max"][e]), "q_max": float(pr["q_max"][e]),
                                 "c_bel": float(pr["c_bel"][e])} if "q0_terms" in pr else {}),
                             goal_match=bool(np.allclose(pr["goal_pred"][e], pr["goal_exec"][e], atol=1e-3)),
                             pred_move=float(np.linalg.norm(pr["pred_end"][e] - pr["me"][e])),
                             real_move=float(np.linalg.norm(epochs[ep + 1]["me"][e] - pr["me"][e])) if ep + 1 < n_ep else np.nan))
    return rows


def summarize(cal, ep_rows, out=print):
    out("calibration (group=all): sensor, range bin, predicted-pD bin -> pred / truth / realised (n)")
    flags = []
    for r in cal:
        bad = abs(r["pred"] - r["realised"]) > FLAG_DP and r["n"] >= FLAG_N
        if r["group"] == "all":
            out(f"  {r['sensor']:6s} r[{r['r_lo']:g},{r['r_hi']:g}) p[{r['p_lo']:.2f},{r['p_hi']:.2f}) "
                f"pred {r['pred']:.3f} truth {r['truth']:.3f} real {r['realised']:.3f} n {r['n']}" + ("  <-- FLAG" if bad else ""))
        if bad:
            flags.append(r)
    out(f"flagged bins (|pred - realised| > {FLAG_DP}, n >= {FLAG_N}): {len(flags)}")
    for r in flags:
        if r["group"] != "all":
            out(f"  [{r['group']}={r['value']}] {r['sensor']:6s} r[{r['r_lo']:g},{r['r_hi']:g}) p[{r['p_lo']:.2f},"
                f"{r['p_hi']:.2f}) pred {r['pred']:.3f} truth {r['truth']:.3f} real {r['realised']:.3f} n {r['n']} "
                f"(tab {r['pred_tab']:.2f} los {r['los_b']:.2f} vf {r['vf']:.2f} | cap {r['cap']:.2f} aimed {r['cap_aim']:.2f} "
                f"aimed+nominal {r['cap_aim_nom']:.2f} clear {r['clear']:.2f} c_path {r['c_path']:.2f} c_bel {r['c_bel']:.2f})")
    if ep_rows:
        a = lambda k: np.array([r[k] for r in ep_rows], float)
        out(f"per epoch (n={len(ep_rows)}): existing-track dets  planner {a('pred_trk').mean():.3f}  filter-at-pose "
            f"{a('filt_trk').mean():.3f}  realised {a('real_trk').mean():.3f}")
        out(f"                  new targets            planner {a('pred_new').mean():.4f}  filter-at-pose "
            f"{a('filt_new').mean():.4f}  realised {a('real_new').mean():.4f} (untracked)  {a('real_first').mean():.4f} (first ever)")
        ok = np.isfinite(a("real_dq"))
        out(f"                  Q-hat change           planner {a('pred_dq')[ok].mean():+.4f}  realised {a('real_dq')[ok].mean():+.4f}")
        out(f"                  move (m)               planner {np.nanmean(a('pred_move')):.2f}  realised {np.nanmean(a('real_move')):.2f}"
            f"  goal_match {a('goal_match').mean():.2f}")
        for kind in ("frontier", "lam", "track", "hold", "prev", "view"):
            sub = [r for r in ep_rows if r["goal_kind"] == kind]
            if sub:
                b_ = lambda k: np.mean([r[k] for r in sub])
                okk = [r for r in sub if np.isfinite(r["real_dq"])]
                dq = (f"  dQ {np.mean([r['pred_dq'] for r in okk]):+.4f}/{np.mean([r['real_dq'] for r in okk]):+.4f}"
                      if okk else "")
                out(f"    {kind:8s} n {len(sub):4d}  trk {b_('pred_trk'):.3f}/{b_('real_trk'):.3f}  new {b_('pred_new'):.4f}/"
                    f"{b_('real_new'):.4f}{dq}  (planner/realised)")
    return flags


def _write(path, rows):
    if not rows:
        return
    env = M.model_env()                      # the robot-model switches this run used (LUMEN_MODEL_OLD, ...)
    rows = [{**r, **env} for r in rows]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run(domain, seeds, t_max, method, tag, tuned=False, knobs_json="", world_kw=None, chunk=8, robot_kw=None,
        stress=""):
    """stress: an adversary family name (run/stress.py): seeds are its stress seeds, mapped to the family's generator
    seeds and world overrides, keys = generator seed + 1000 (as stress.run), so an episode is the stress run's one."""
    from . import suites
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    suite = suites.real_suite(domain)
    robot = suites.real_robot(domain, **(robot_kw or {}))
    bc = BeliefCfg()
    knobs = CP.load_tuned(domain).get(method, {}) if tuned else {}
    knobs = {**knobs, **(json.loads(knobs_json) if knobs_json else {})}
    pol, params, pinit = CP.method(method, domain, suite, bc, cfg, robot, t_max)
    params = CP.apply_knobs(params, knobs)
    ec = CP.episode_cfg(method, domain, t_max, knobs)
    sched = None
    if isinstance(params, SC.SchedParams):
        sched = (robot.hull.hotel_w + _device_w(suite, robot), t_max)
    f = make_diag_runner(cfg, bc, ec, suite, pol, params, pinit, sched)
    steps, epochs, used = [], [], []
    if stress:
        from . import stress as ST
        fam = ST.FAMILIES[domain][stress]
        world_kw = {**fam.world_ov, **(world_kw or {})}
        seeds = [fam.gen_seed(s, cfg) for s in seeds]
    for c0 in range(0, len(seeds), chunk):
        sd = seeds[c0:c0 + chunk]
        worlds = gen.stack([gen.make_world(cfg, s, t_max=t_max, **(world_kw or {})) for s in sd])
        keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(sd) + 1000)
        out = f(worlds, robot, keys)
        for s in out["steps"]:
            for d in s:
                d["smp"]["env"] = d["smp"]["env"] + c0
        steps += out["steps"]
        epochs.append((sd, out["epochs"], out["steps"]))
        used += sd
    cal = calibration_rows(steps, suite, domain, used)
    ep_rows, lrows = [], []
    for sd, eps, st in epochs:
        if eps:
            ep_rows += epoch_rows(eps, st, suite, ec, sd, domain)
            lrows += loc_rows(eps, sd, B.D0[domain], ec.epoch_steps * cfg.dt)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    p1 = os.path.join(ROOT, "results", f"predcheck_{domain}_{tag}.csv")
    p2 = os.path.join(ROOT, "results", f"predcheck_{domain}_{tag}_epochs.csv")
    _write(p1, cal)
    _write(p2, ep_rows)
    sh = shape_rows(steps, suite, domain)
    if sh:
        _write(os.path.join(ROOT, "results", f"predcheck_{domain}_{tag}_shape.csv"), sh)
        for r in sh:
            if r["cls"] == "all" and r["r_lo"] == 0.0 and r["r_hi"] == R_EDGES[domain][-1]:
                print(f"shape {r['sensor']} {r['subset']}: believed (ball) {r['ps_bel_ball']:.3f} (true class "
                      f"{r['ps_bel_true']:.3f}) truth {r['ps_truth']:.3f} realised {r['ps_real']:.3f} "
                      f"at mean range {r['r_mean']:.1f} m (n {r['n']})")
    print(f"predcheck {domain} {method} seeds {seeds[0]}..{seeds[-1]} t {t_max:g}: wrote {p1}" + (f", {p2}" if ep_rows else ""))
    flags = summarize(cal, ep_rows)
    if lrows:
        _write(os.path.join(ROOT, "results", f"predcheck_{domain}_{tag}_loc.csv"), lrows)
        loc_summary(lrows, B.D0[domain])
    return cal, ep_rows, flags


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="rov")
    ap.add_argument("--seeds", default="0:4")
    ap.add_argument("--t", type=float, default=300.0)
    ap.add_argument("--method", default="lumen")
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--tuned", action="store_true")
    ap.add_argument("--knobs", default="", help="JSON {param: value} for the method")
    ap.add_argument("--world", default="", help="JSON world overrides for gen.make_world")
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--robot", default="", help='JSON robot overrides, e.g. {"sonar": false} (camera-only ROV)')
    ap.add_argument("--stress", default="", help="adversary family (run/stress.py); --seeds are its stress seeds")
    a = ap.parse_args()
    s0, s1 = map(int, a.seeds.split(":"))
    run(a.domain, list(range(s0, s1)), a.t, a.method, a.tag, a.tuned, a.knobs,
        json.loads(a.world) if a.world else None, a.chunk, json.loads(a.robot) if a.robot else None, a.stress)
