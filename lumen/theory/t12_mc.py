r"""Self-contained Monte Carlo for T12 (detect -> confirm). NOT the F0 simulator.

Geometry: square of side L; K targets and Poisson clutter uniform. Detectors run boustrophedon lanes of width
W_S (cookie-cutter, p_S = 1); a clutter object becomes a false cue with prob p_fa when its lane is swept.
Cue = true position + N(0, eps^2 I). Confirmers start at (0,0), are dispatched greedily to the nearest
released pending cue (nearest-neighbour DTRP policy), travel at v, run a spiral whose time is
pi (|offset| - r_C)_+^2 / (2 r_C v) (exact for the spiral model) plus a dwell.  Outputs TTF = time the last
true target is confirmed.  Modes: pipelined split, two-phase split (MCM), combo self-confirm, camera-only.
"""
from __future__ import annotations

import math

import numpy as np

from .t12_detect_confirm import DCParams


def _scene(p: DCParams, p_fa: float, rng):
    L = math.sqrt(p.A)
    tgt = rng.uniform(0, L, size=(p.K, 2))
    lam_c = p.lam_fa / p_fa if p_fa > 0 else 0.0
    m = rng.poisson(lam_c * p.A)
    clu = rng.uniform(0, L, size=(m, 2))
    if m:
        clu = clu[rng.random(m) < p_fa]       # clutter that will give a cue when swept
    return L, tgt, clu


def _lane_times(objs, L, W, n_rob, v):
    """Pass time of each object under boustrophedon lanes split in contiguous blocks over n_rob robots.
    Returns (t_pass, lane_x_center)."""
    lanes = math.ceil(L / W)
    per = math.ceil(lanes / n_rob)
    li = np.minimum((objs[:, 0] // W).astype(int), lanes - 1)
    k = li % per                        # index of lane within its robot's block
    y = objs[:, 1]
    t = k * (L + W) / v + np.where(k % 2 == 0, y, L - y) / v
    return t, (li + 0.5) * W, li // per


def _spiral(offset, r_c, v):
    return math.pi * max(offset - r_c, 0.0) ** 2 / (2 * r_c * v)


def sim_split(p: DCParams, n_S: int, n_C: int, rng, p_fa: float = 0.5, two_phase: bool = False):
    L, tgt, clu = _scene(p, p_fa, rng)
    objs = np.vstack([tgt, clu]) if len(clu) else tgt
    is_t = np.zeros(len(objs), bool)
    is_t[:p.K] = True
    t_rel, _, _ = _lane_times(objs, L, p.W_S, n_S, p.vs())
    if two_phase:
        lanes = math.ceil(L / p.W_S)
        per = math.ceil(lanes / n_S)
        t_rel = np.full(len(objs), (per * L + (per - 1) * p.W_S) / p.vs())
    cue = objs + rng.normal(0, p.eps, size=objs.shape) if p.eps > 0 else objs.copy()
    pending = np.ones(len(objs), bool)
    free_t = np.zeros(n_C)
    pos = np.zeros((n_C, 2))
    ttf = 0.0
    left_t = p.K
    vc = p.vc()
    while left_t > 0:
        j = int(np.argmin(free_t))
        t = free_t[j]
        avail = pending & (t_rel <= t)
        if not avail.any():
            free_t[j] = t_rel[pending].min()
            continue
        idx = np.flatnonzero(avail)
        d = np.hypot(cue[idx, 0] - pos[j, 0], cue[idx, 1] - pos[j, 1])
        i = idx[int(np.argmin(d))]
        pending[i] = False
        off = math.hypot(objs[i, 0] - cue[i, 0], objs[i, 1] - cue[i, 1])
        done = t + d.min() / vc + _spiral(off, p.r_C, vc) + p.tau_dwell
        free_t[j] = done
        pos[j] = objs[i]
        if is_t[i]:
            left_t -= 1
            ttf = max(ttf, done)
    return ttf


def sim_combo(p: DCParams, n: int, rng, p_fa: float = 0.5):
    L, tgt, clu = _scene(p, p_fa, rng)
    objs = np.vstack([tgt, clu]) if len(clu) else tgt
    is_t = np.zeros(len(objs), bool)
    is_t[:p.K] = True
    t_pass, xc, rob = _lane_times(objs, L, p.W_S, n, p.vs())
    cue = objs + rng.normal(0, p.eps, size=objs.shape) if p.eps > 0 else objs.copy()
    ttf = 0.0
    for r in range(n):
        ids = np.flatnonzero(rob == r)
        ids = ids[np.argsort(t_pass[ids])]
        delay = 0.0
        for i in ids:
            track = np.array([xc[i], objs[i, 1]])
            d = math.hypot(*(cue[i] - track))
            off = math.hypot(*(objs[i] - cue[i]))
            svc = 2 * d / p.vc() + _spiral(off, p.r_C, p.vc()) + p.tau_dwell
            done = t_pass[i] + delay + d / p.vc() + _spiral(off, p.r_C, p.vc()) + p.tau_dwell
            delay += svc
            if is_t[i]:
                ttf = max(ttf, done)
    return ttf


def sim_conly(p: DCParams, n: int, rng):
    L = math.sqrt(p.A)
    tgt = rng.uniform(0, L, size=(p.K, 2))
    t, _, _ = _lane_times(tgt, L, 2 * p.r_C, n, p.vc())
    return float(t.max())


def mc_mean(fn, reps: int, seed: int, *args, **kw):
    rng = np.random.default_rng(seed)
    x = np.array([fn(*args, rng=rng, **kw) for _ in range(reps)])
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(reps))


def mc_best_split(p: DCParams, reps: int = 200, seed: int = 0, p_fa: float = 0.5):
    """MC TTF for every integer equal-$ split team. Returns list of (n_S, n_C, mean, se)."""
    rows = []
    for nS in range(1, int(p.B // p.c_S) + 1):
        nC = int((p.B - nS * p.c_S) // p.c_C)
        if nC < 1:
            continue
        m, se = mc_mean(sim_split, reps, seed, p, nS, nC, p_fa=p_fa)
        rows.append((nS, nC, m, se))
    return rows


def check_grid(reps: int = 60, seed: int = 0, large: bool = True):
    """Numerical check of T12 predictions over a grid. Returns list of dict rows.

    For each cell: MC-best integer split team vs (a) finite-size predictor argmin, (b) fluid Lambda team
    (rounded on the budget line); regret = MC TTF(predicted team) / MC TTF(MC-best team) - 1; finite
    predictor level error; class (split / combo / c_only) predicted vs MC; two-phase / pipelined ratio.
    """
    from .t12_detect_confirm import (finite_split_time, fluid_optimum, t12_best_team)
    out = []
    A = 200.0**2 if large else 40.0**2
    B = 60000.0 if large else 30000.0
    for lam in (0.0, 0.002, 0.008):
        for r_C in (0.7, 1.5, 4.0):
            for c_S in (2500.0, 5000.0):
                p = DCParams(A=A, K=40 if large else 5, lam_fa=lam, W_S=20.0, eps=1.0, r_C=r_C,
                             tau_dwell=5.0, c_S=c_S, c_C=4500.0, c_SC=c_S + 4500.0 - 3000.0, B=B)
                rows = mc_best_split(p, reps=reps, seed=seed)
                mcbest = min(rows, key=lambda r: r[2])
                pred = min(rows, key=lambda r: finite_split_time(p, r[0], r[1]))
                fo = fluid_optimum(p)
                # fluid Lambda team: closest integer point on budget line to n_C/n_S = Lambda
                from .t12_detect_confirm import load_ratio
                Lam = load_ratio(p)
                flu = min(rows, key=lambda r: abs(math.log(r[1] / r[0]) - math.log(Lam)))
                lvl = finite_split_time(p, mcbest[0], mcbest[1]) / mcbest[2] - 1
                n_combo = int(B // p.c_SC)
                n_conly = int(B // p.c_C)
                mc_combo = mc_mean(sim_combo, reps, seed, p, n_combo)[0]
                mc_conly = mc_mean(sim_conly, reps, seed, p, n_conly)[0]
                mcs = {"split": mcbest[2], "combo": mc_combo, "c_only": mc_conly}
                tp = mc_mean(sim_split, reps, seed, p, mcbest[0], mcbest[1], two_phase=True)[0]
                out.append(dict(lam=lam, r_C=r_C, c_S=c_S, Lambda=Lam,
                                mc_best=(mcbest[0], mcbest[1]), pred_finite=(pred[0], pred[1]),
                                pred_fluid=(flu[0], flu[1]),
                                regret_finite=pred[2] / mcbest[2] - 1, regret_fluid=flu[2] / mcbest[2] - 1,
                                level_err=lvl, fluid_T=fo["T"], mc_T=mcbest[2],
                                class_pred_fluid=fo["class"], class_pred_finite=t12_best_team(p)["class"],
                                class_mc=min(mcs, key=mcs.get), mc_by_class=mcs,
                                twophase_ratio=tp / mcbest[2]))
    return out
