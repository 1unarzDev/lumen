"""Batch runner: build rosters and suites, run vmapped episodes, score traces on the host (SYSTEM.md D11).

score(trace_env, d0) -> dict with the anytime curve Q(t) (snapshot class-aware HOTA, SYSTEM.md D11 / SCOUT §4),
its normalized area (AUC over mission time), the class-agnostic curve (found-but-not-identified diagnostic),
whole-mission HOTA/DetA/AssA/LocA, ID-F1, time-mean GOSPA (+ mean-square and end GOSPA), energy at end, and Q against cumulative energy.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from ..metrics.hota import Hota, gospa, idf1, snapshot
from ..platform import specs as P
from ..platform.robot import NL, Robot
from ..sense.measure import SensorSlot

R_BLIND = 0.5    # class-blind picture: every track with existence r >= 0.5, whatever its identity (hernandez reports on r)
D0 = {"asv": 3.0, "rov": 1.5}     # HOTA point-similarity scale (m) per platform; SOURCES metrics.d0 (swept)


def robot_from(hull, layout, lamp_flux, lamp_half_deg, lamp_w):
    return Robot(hull=hull, cam=layout["cam"], lidar=layout["lidar"], sonar=layout["sonar"],
                 thermal=layout["thermal"], lamps=layout["lamps"],
                 lamp_flux=jnp.asarray(lamp_flux, jnp.float32), lamp_half=jnp.deg2rad(jnp.asarray(lamp_half_deg, jnp.float32)),
                 lamp_w=jnp.asarray(lamp_w, jnp.float32))


def stub_suite(domain):
    from ..phys import stub
    if domain == "asv":
        return (SensorSlot("cam", stub, stub.CAM, "cam", "cam", False),
                SensorSlot("lidar", stub, stub.LIDAR, "lidar", "fixed", True))
    return (SensorSlot("cam", stub, stub.CAM, "cam", "cam", False),
            SensorSlot("sonar", stub, stub.SONAR, "sonar", "fixed", True))


def default_robot(domain, **kw):
    if domain == "asv":
        return robot_from(P.hull_asv(), P.layout_asv(**kw), [20000.0, 0.0], [5.0, 5.0], [50.0, 0.0])
    return robot_from(P.hull_rov(), P.layout_rov(**kw), [1500.0, 1500.0], [67.0, 67.0], [15.0, 15.0])


E_BUDGET = {"asv": 20.0, "rov": 30.0}    # Wh: common energy axis for auc_e (≈ the largest dev use of any method)


def score(tr, d0, domain):
    """tr: Trace of ONE env as numpy arrays [T, ...]."""
    Tn = tr.t.shape[0]
    q, q_any, gos = np.zeros(Tn), np.zeros(Tn), np.zeros(Tn)
    # class-blind picture (tracks with pr_r >= R_BLIND, no class gate): the reported set is class-gated
    # (pmb report: r * max(ps) * max(pc) >= 0.2), so lidar/sonar-only tracks count as missed in GOSPA; a class-blind
    # planner (hernandez, objective on r) is also scored on its own picture. NaN where the trace has no pr_r (team fusion)
    has_r = getattr(tr, "pr_r", None) is not None and np.ndim(getattr(tr, "pr_r", 0)) == 2
    q_bl, gos_bl = np.full(Tn, np.nan), np.full(Tn, np.nan)
    hota = Hota(d0)
    frames = []
    for k in range(Tn):
        ga = tr.gt_alive[k]
        pr = tr.pr_rep[k]
        gp, gc, gi = tr.gt_pos[k][ga], tr.gt_cls[k][ga], tr.gt_id[k][ga]
        pp, pc, pi = tr.pr_pos[k][pr], tr.pr_cls[k][pr], tr.pr_id[k][pr]
        q[k] = snapshot(gp, gc, pp, pc, d0)[0]
        q_any[k] = snapshot(gp, gc, pp, pc, d0, class_aware=False)[0]
        gos[k] = gospa(gp, pp, c=d0)
        if has_r:
            bl = tr.pr_r[k] >= R_BLIND
            pb = tr.pr_pos[k][bl]
            q_bl[k] = snapshot(gp, gc, pb, tr.pr_cls[k][bl], d0, class_aware=False)[0]
            gos_bl[k] = gospa(gp, pb, c=d0)
        hota.add(gi, gp, gc, pi, pp, pc)
        frames.append((gi, gp, gc, pi, pp, pc))
    h = hota.result()
    E = tr.energy
    e_grid = np.linspace(0, max(E[-1], 1e-6), 21)
    q_e = np.interp(e_grid, E, q)
    # area under Q vs cumulative energy on a common per-platform budget (comparable across methods); after the
    # mission ends the final picture is held, so the same picture for fewer Wh scores higher
    eb = np.linspace(0.0, E_BUDGET[domain], 201)
    Em = np.maximum.accumulate(np.asarray(E, np.float64))
    auc_e = float(np.interp(eb, Em, q, left=0.0, right=q[-1]).mean())
    return dict(auc=float(q.mean()), auc_e=auc_e, auc_any=float(q_any.mean()), q_end=float(q[-1]), HOTA=h["HOTA"],
                DetA=h["DetA"], AssA=h["AssA"], LocA=h["LocA"], IDF1=idf1(frames, d0), GOSPA=float(gos.mean()),
                # GOSPA is already the time-mean of the snapshot GOSPA on auc's snapshots; the Hernandez planner's own
                # objective is the mean-square GOSPA (TAES 2023), so its home metric is also written, plus the end value
                gospa_ms=float((gos ** 2).mean()), gospa_end=float(gos[-1]),
                gospa_blind=float(gos_bl.mean()), gospa_ms_blind=float((gos_bl ** 2).mean()),
                auc_any_blind=float(q_bl.mean()),
                energy_wh=float(E[-1]), fa_per_min=float(tr.n_fa.sum() / (Tn / 60.0)),
                n_gt_end=int(tr.gt_alive[-1].sum()), n_pr_end=int(tr.pr_rep[-1].sum()),
                curve_q=q, curve_any=q_any, curve_e=q_e, e_grid=e_grid)


def run_batch(run_fn, worlds, robot, seeds):
    t0 = time.time()
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds))
    f = jax.jit(jax.vmap(run_fn, in_axes=(0, None, 0)))
    b, rs, trs = f(worlds, robot, keys)
    jax.block_until_ready(trs)
    return b, rs, jax.tree.map(np.asarray, trs), time.time() - t0
