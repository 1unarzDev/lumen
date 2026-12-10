"""Split-jit episode runner (SYSTEM.md D3): same semantics as episode.make_episode, compiled as four cached pieces.

    truth step   world motion, robot dynamics, full-physics sensing (detections + map rays)   [phys/ changes]
    belief step  predict, per-sensor updates on capability tables, merge, medium estimate, trace [belief/ changes]
    tables       per-slot capability tables from the believed medium (once per epoch)           [phys/ changes]
    policy       the method's decision (once per epoch)                                         [plan/ changes]

A host loop drives epochs and steps over a vmapped batch of environments. Each piece goes through JAX's persistent
compilation cache separately, so editing the planner or the belief does not recompile the optics (GPU compile of the
full-physics graph takes minutes). Host dispatch costs ~4 calls per step, negligible at batch sizes >= 16.
"""
from __future__ import annotations

import functools
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..belief import model as M
from ..belief import pmb
from ..plan import nav
from ..plan import tables as TB
from ..platform import robot as R
from ..sense import measure as S
from ..world import sediment as SD
from ..world import targets as TG
from .episode import Ctx, EpisodeCfg, Trace, _device_w, _local_fields

# Filter tables at the commanded altitude (LUMEN_TABS_CMD_ALT=1; 0 = old behaviour): when a policy sets its own ROV
# altitude (cmd.alt < 0, e.g. field-practice stack's id_alt descent to identify), the belief update for that epoch uses
# capability tables built at the altitude the robot is commanded to, not at the transit altitude ctx.alt; envs whose
# commanded altitude equals ctx.alt keep the epoch's tables unchanged. Plan audit 2026-12-07.
TABS_CMD_ALT = os.environ.get("LUMEN_TABS_CMD_ALT", "0") == "1"


def belief_tables(tabs, tabs_cmd, own):
    """Per env: tables at the commanded altitude where the policy set its own altitude (own [E] bool), else tabs."""
    return jax.tree.map(lambda a, c: jnp.where(own.reshape((-1,) + (1,) * (a.ndim - 1)), c, a), tabs, tabs_cmd)


class Sensed(NamedTuple):
    dets: tuple        # per slot Dets
    rays: tuple        # per mapping slot MapRays (others: None placeholders removed)
    c_loc: jnp.ndarray
    iv_loc: jnp.ndarray


def make_runner(cfg_w, bc: pmb.BeliefCfg, ec: EpisodeCfg, suite, policy, params, pstate_init=None, step_hook=None):
    """Returns run(worlds, robot, keys) -> (belief, robot state, Trace [E, T, ...] as numpy).
    step_hook: optional read-only diagnostic f(world, rs, sensed, cmd, b) -> pytree, evaluated every env step (not only
    at trace steps); run() then returns a 4th value, the hook outputs stacked [E, steps, ...] (run/cuetrace.py)."""
    is_asv = cfg_w.domain == "asv"
    is_water = 0.0 if is_asv else 1.0
    dt = cfg_w.dt
    n_epochs = int(round(ec.t_max / (dt * ec.epoch_steps)))
    ns = len(suite)

    # ---------------------------------------------------------------- pieces (single env; vmapped below)
    def truth_step(world, rs, cmd, robot, key):
        k = jax.random.split(key, 2 + 2 * ns)
        world = TG.step(world, k[0], cfg_w)
        c_loc, iv_loc, floor_loc = _local_fields(world, rs.pos, cfg_w.h)
        if not is_asv:
            cmd = cmd._replace(goal=cmd.goal.at[2].set(floor_loc + cmd.alt + rs.nav_err[2]))
        rs = R.step(rs, cmd, robot.hull, robot.cam, robot.lamps, _device_w(suite, robot), robot.lamp_w, world.geom,
                    cfg_w.h, world.medium.current, world.medium.sea_state, world.t, dt, k[1])
        world = SD.stir(world, rs.pos, cfg_w, rs.vel)   # thruster-stirred sediment (ROV; no-op in air)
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
            # visible guard: a non-finite existence (seen twice, cause open, LOG 2026-12-06) is counted in the trace
            # and zeroed so it cannot poison lam and the learned density through update_density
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
                   goal=cmd.goal, goal_m=goal_m, bump=rs.bump, nav_err=rs.nav_err, n_bad=n_bad,
                   lamp=jnp.sum(rs.lamp_level * rs.lamp_duty) / jnp.maximum(jnp.sum(robot.lamps.present > 0), 1),
                   spd=cmd.speed)
        return b, tr

    def tables(rs, med, robot, alt):
        return TB.build_suite(suite, robot, rs, med, is_water, is_asv, alt)

    def decide(b, rs, ps, key, ctx, robot):
        ctx = ctx._replace(h=cfg_w.h, is_asv=is_asv)        # static fields (carried as dummies across vmap)
        cmd, ps = policy(params, b, rs, robot, ps, key, ctx)
        # a policy may set its own ROV altitude by returning alt < 0 (|alt|; field-practice stack descends to identify)
        cmd = cmd._replace(alt=jnp.where(cmd.alt < 0, -cmd.alt, jnp.asarray(ctx.alt, jnp.float32)).astype(jnp.float32))
        return nav.autopilot(cmd, b, cfg_w.h, rs), ps, cmd.goal

    def init(world, robot, key):
        pstate = jnp.zeros(()) if pstate_init is None else pstate_init(world)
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

    # outputs in strong dtypes: a weak-typed leaf (rs.lamp_level after R.step; belief grids at init) differs in type from
    # the same leaf in the previous call, so every piece was traced and compiled twice per run (the slow GPU table graph
    # included). Same values.
    def strong(f):
        @functools.wraps(f)
        def g(*a):
            return jax.tree.map(lambda x: x.astype(x.dtype), f(*a))
        return g

    V = lambda f, ax: jax.jit(jax.vmap(strong(f), in_axes=ax))
    j_truth = V(truth_step, (0, 0, 0, None, 0))
    j_belief = V(belief_step, (0, 0, 0, 0, 0, None, 0, 0, 0))
    j_tables0 = V(tables, (0, 0, None, 0))
    # Tables are built on the default device (GPU: 10 ms vs 270 ms on a 30-core CPU at 16 envs, ROV; the CPU build
    # grows linearly with the batch and dominated large batches, speed brief 2026-12-06). The GPU table compile takes
    # 30-50 s (A4000, E=32) since the grid became one flat batch axis (tables.build; nested vmaps took > 1 h on the
    # ASV) and is paid once per (domain, batch size) through the persistent compilation cache (run/__init__.py).
    # LUMEN_TABLES_CPU=1 restores the CPU build.
    import os as _os
    on_gpu = jax.default_backend() != "cpu"
    if on_gpu and _os.environ.get("LUMEN_TABLES_CPU", "0") == "1":
        cpu = jax.devices("cpu")[0]
        dflt = jax.devices()[0]

        def j_tables(rs, med, robot, alt):
            out = j_tables0(jax.device_put(rs, cpu), jax.device_put(med, cpu), jax.device_put(robot, cpu),
                            jax.device_put(alt, cpu))
            return jax.device_put(out, dflt)
    else:
        j_tables = j_tables0
    j_decide = V(decide, (0, 0, 0, 0, 0, None))
    j_cov = jax.jit(jax.vmap(lambda t: TB.coverage_score(t, cue_id=ec.alt_mode == 2)))
    pval = getattr(policy, "plan_value", None)
    if ec.alt_mode == 1 and pval is not None:
        def plan_val(b, rs, ps, key, ctx, robot):
            ctx = ctx._replace(h=cfg_w.h, is_asv=is_asv)
            return pval(params, b, rs, robot, ps, key, ctx)
        j_pval = V(plan_val, (0, 0, 0, 0, 0, None))
    else:
        j_pval = None
    j_init = V(init, (0, None, 0))
    # built once per runner, not per run() call (a jit defined inside run() recompiled on every batch)
    split = jax.jit(jax.vmap(lambda k: jax.random.split(k, 4)))
    split2 = jax.jit(jax.vmap(lambda k: jax.random.split(k, 2)))
    j_hook = V(step_hook, (0, 0, 0, 0, 0)) if step_hook is not None else None

    def run(worlds, robot, keys, prof=None, hook=None):
        """prof: optional dict; when given, every piece is blocked on and its wall time accumulated per stage
        (profiling only: blocking removes host/device overlap). hook: optional f(epoch, b, rs, ctx, pstate) called before each
        decision (diagnostics: planner inspection on the live belief; no effect on the run)."""
        import time as _time

        def T(name, f, *a):
            if prof is None:
                return f(*a)
            t0 = _time.perf_counter()
            out = jax.block_until_ready(f(*a))
            prof[name] = prof.get(name, 0.0) + _time.perf_counter() - t0
            prof["n_" + name] = prof.get("n_" + name, 0) + 1
            return out
        E = keys.shape[0]
        kk = split2(keys)
        rs, b, ctx, cmd, ps = j_init(worlds, robot, kk[:, 0])
        key = kk[:, 1]
        world = worlds
        traces, hooks = [], []
        tabs = None
        for ep in range(n_epochs):
            if ep % ec.tables_every == 0:         # tables depend on the slowly varying medium estimate and depth
                if ec.alt_auto and not is_asv and (ep // ec.tables_every) % 4 == 0:
                    # capability-optimal altitude: tables at each option, keep the best seabed coverage per env
                    opts = [T("tables", j_tables, rs, b.med, robot, jnp.full(E, a, jnp.float32)) for a in TB.ALT_OPTIONS]
                    if j_pval is not None:        # alt_mode 1: the objective's value of each option (same key)
                        kp = split(key)[:, 3]
                        sc = jnp.stack([T("decide", j_pval, b, rs, ps, kp, ctx._replace(tabs=t, alt=jnp.full(E, a, jnp.float32)),
                                          robot) for t, a in zip(opts, TB.ALT_OPTIONS)])
                    else:
                        sc = jnp.stack([T("tables", j_cov, t) for t in opts])                   # [n_alt, E]
                    k = jnp.argmax(sc, axis=0)
                    alt = jnp.asarray(TB.ALT_OPTIONS, jnp.float32)[k]
                    tabs = jax.tree.map(lambda *xs: jnp.stack(xs)[k, jnp.arange(E)], *opts)
                else:                             # fixed altitude, or keep the last chosen one between re-choices
                    alt = jnp.full(E, ec.altitude, jnp.float32) if not (ec.alt_auto and not is_asv) else alt
                    tabs = T("tables", j_tables, rs, b.med, robot, alt)
            ctx = ctx._replace(tabs=tabs, alt=alt)
            if hook is not None:
                hook(ep, b, rs, ctx, ps)
            ks = split(key)
            key = ks[:, 0]
            cmd, ps, goal_m = T("decide", j_decide, b, rs, ps, ks[:, 1], ctx, robot)
            btabs = tabs
            if TABS_CMD_ALT and not is_asv:
                own = jnp.abs(cmd.alt - alt) > 1e-3                     # the policy set its own altitude this epoch
                if bool(jnp.any(own)):
                    btabs = belief_tables(tabs, T("tables", j_tables, rs, b.med, robot, cmd.alt), own)
            for st in range(ec.epoch_steps):
                ks = split(key)
                key = ks[:, 0]
                world, rs, cmd, sensed = T("truth", j_truth, world, rs, cmd, robot, ks[:, 1])
                b, tr = T("belief", j_belief, b, rs, world, sensed, btabs, robot, ks[:, 2], cmd, goal_m)
                if j_hook is not None:
                    hooks.append(j_hook(world, rs, sensed, cmd, b))
                    if len(hooks) % 8 == 0:       # bring hook outputs to host in blocks: thousands of pending small
                        hooks[-8:] = jax.device_get(hooks[-8:])       # device buffers grew the thread count past the
                                                                      # container's pids limit (cuetrace only)
                if (st + 1) % ec.trace_every == 0:
                    traces.append(tr)
        t0 = _time.perf_counter()
        # stack each trace leaf on the device, then one device->host copy per leaf; same values. A device_get over the
        # whole list started one async copy per leaf per step (~30k for an ROV mission); PJRT keeps a thread per
        # concurrent copy, which hit vast containers' pids.max 7680 (method + model workers, 2026-12-07)
        trs = jax.tree.map(lambda *a: np.asarray(jnp.stack(a, axis=1)), *traces)
        if prof is not None:
            prof["trace_copy"] = prof.get("trace_copy", 0.0) + _time.perf_counter() - t0
        if j_hook is not None:
            hk = jax.tree.map(lambda *a: np.stack([np.asarray(x) for x in a], axis=1), *hooks)
            return b, rs, trs, hk
        return b, rs, trs

    return run
