r"""Self-contained Monte Carlo checks for T11 / T0 geometry (continuous Boolean disk fields and small grids).
NOT the F0 simulator."""
from __future__ import annotations

import math

import numpy as np

from .t11_occlusion import (boolean_los_prob, boolean_mu, sweep_width, occlusion_index_mu,
                            local_hiddenness_index, los_extinction, _los)


def _field(rng, lam, a, box):
    (x0, x1), (y0, y1) = box
    n = rng.poisson(lam * (x1 - x0 + 2 * a) * (y1 - y0 + 2 * a))
    return np.column_stack([rng.uniform(x0 - a, x1 + a, n), rng.uniform(y0 - a, y1 + a, n)])


def _seg_blocked(P, Q, C, a):
    """Q: (m,2) endpoints; P: (2,) single start. Returns (m,) bool blocked by any disk."""
    d = Q - P
    L2 = (d ** 2).sum(1)
    out = np.zeros(len(Q), bool)
    if len(C) == 0:
        return out
    # (m, n) projections
    w = C[None, :, :] - P[None, None, :]
    t = np.clip((w * d[:, None, :]).sum(2) / np.maximum(L2[:, None], 1e-12), 0, 1)
    proj = P[None, None, :] + t[:, :, None] * d[:, None, :]
    dist2 = ((C[None, :, :] - proj) ** 2).sum(2)
    return (dist2 < a * a).any(1)


def check_los_law(lam=0.05, a=0.5, rhos=(1, 2, 4, 6, 8, 12), n=4000, seed=0):
    """MC P(LOS | free endpoints) vs boolean_los_prob. Returns list of (rho, mc, pred)."""
    rng = np.random.default_rng(seed)
    out = []
    for rho in rhos:
        hits = tot = 0
        while tot < n:
            C = _field(rng, lam, a, ((-a, rho + a), (-2 * a, 2 * a)))
            P, Q = np.array([0.0, 0.0]), np.array([[rho, 0.0]])
            if len(C) and ((((C - P) ** 2).sum(1) < a * a).any() or (((C - Q[0]) ** 2).sum(1) < a * a).any()):
                continue
            tot += 1
            hits += not _seg_blocked(P, Q, C, a)[0]
        out.append((rho, hits / tot, float(boolean_los_prob(rho, lam, a))))
    return out


def moving_sweep_width(r, lam, a, n_targets=1500, step=0.25, seed=0):
    """MC effective sweep width of a sensor moving along a straight line through a Boolean field.
    A target at lateral offset y is detected if any free path point within range r has LOS to it."""
    rng = np.random.default_rng(seed)
    half = r + 2.0
    seen = np.zeros(n_targets, bool)
    ys = rng.uniform(-r, r, n_targets)
    for k in range(n_targets):
        y = ys[k]
        C = _field(rng, lam, a, ((-half, half), (min(y, 0) - a, max(y, 0) + a)))
        T = np.array([0.0, y])
        if len(C) and (((C - T) ** 2).sum(1) < a * a).any():
            seen[k] = False  # target inside occluder: resample-free equivalent; exclude
            ys[k] = np.nan
            continue
        dx = math.sqrt(max(r * r - y * y, 0.0))
        xs = np.arange(-dx, dx + 1e-9, step)
        Pth = np.column_stack([xs, np.zeros_like(xs)])
        if len(C):
            inside = (((Pth[:, None, :] - C[None, :, :]) ** 2).sum(2) < a * a).any(1)
            Pth = Pth[~inside]
        if len(Pth) == 0:
            continue
        seen[k] = (~_seg_blocked(T, Pth, C, a)).any()
    ok = ~np.isnan(ys)
    return 2 * r * seen[ok].mean()


def fit_alpha(rs=(2.0, 5.0, 10.0), lams=(0.05, 0.2, 0.5, 1.0, 2.0), a=0.5, n_targets=300, seed=0):
    """Fit (alpha, gamma) in W_move = 2(1-e^{-m r})/m, m = alpha mu (mu a)^(gamma-1).
    Returns (alpha, gamma, rows, rel_errors)."""
    rows = []
    for lam in lams:
        mu = boolean_mu(lam, a)
        for r in rs:
            rows.append((r, lam, mu, moving_sweep_width(r, lam, a, n_targets, seed=seed)))
    best = (np.inf, None, None)
    for al in np.linspace(0.05, 1.5, 59):
        for ga in np.linspace(0.8, 2.5, 35):
            e = np.mean([(sweep_width(r, mu, True, a, al, ga) / w - 1) ** 2 for r, _, mu, w in rows])
            if e < best[0]:
                best = (e, float(al), float(ga))
    _, al, ga = best
    rel = [sweep_width(r, mu, True, a, al, ga) / w - 1 for r, _, mu, w in rows]
    return al, ga, rows, rel


def raster_boolean(L=40, h=0.5, lam=0.05, a=0.6, seed=0):
    rng = np.random.default_rng(seed)
    C = _field(rng, lam, a, ((0, L), (0, L)))
    n = int(L / h)
    g = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(g, g, indexing="ij")
    occ = np.zeros((n, n), bool)
    for c in C:
        occ |= (X - c[0]) ** 2 + (Y - c[1]) ** 2 < a * a
    return occ


def check_index_mapping(lams=(0.02, 0.05, 0.1), r=6.0, h=0.5, a=0.6, seed=0):
    """Grid local-hiddenness index vs closed form OI(r, mu-hat) with mu-hat fitted on the same grid, and
    mu-hat vs the Boolean mu = 2 a lam."""
    out = []
    for lam in lams:
        occ = raster_boolean(L=30, h=h, lam=lam, a=a, seed=seed)
        prior = np.ones(occ.shape)
        oi = local_hiddenness_index(occ, prior, r, h)
        muh, c = los_extinction(occ, h, n_pairs=15000, r_max=12.0, seed=seed, return_intercept=True)
        out.append(dict(lam=lam, mu_bool=boolean_mu(lam, a), mu_hat=muh, c_hat=c, OI_grid=oi,
                        OI_closed=occlusion_index_mu(r, muh, c),
                        OI_boolean=occlusion_index_mu(r, boolean_mu(lam, a), lam * math.pi * a * a)))
    return out


def check_domination(n_worlds=30, n=24, n_trials=400, seed=0, backscatter=False):
    """Grid check of T0(b) and the E2 bound.

    SNR = S / sqrt(S + B + N0) (shot-limited), S = e^{-s(rl+rc)}/(rl^2 rc^2) ('shot', unresolved) or
    e^{-s(rl+rc)}/rl^2 ('resolved'). backscatter=True adds B = k s/(1 + 4 sep) (largest when light and camera
    are co-located), which violates hardware-monotonicity.  Threshold tau = combo SNR at 3 cells in the same
    medium without occluders.  Returns per law (events, violations of T0(b), violations of the E2 bound, i.e.
    pair detects but a backscatter-FREE combo at the nearer position does not).
    """
    rng = np.random.default_rng(seed)
    N0 = 1e-6
    res = {}
    for law in ("shot", "resolved"):
        ev = viol = viol_bound = 0
        for _w in range(n_worlds):
            occ = rng.random((n, n)) < 0.12
            free = np.argwhere(~occ)
            s = rng.uniform(0, 0.3)

            def S(rl, rc):
                rl, rc = max(rl, 0.5), max(rc, 0.5)
                return math.exp(-s * (rl + rc)) / rl ** 2 / (rc ** 2 if law == "shot" else 1.0)

            def snr(xl, xc, y, bs=backscatter):
                sig = S(math.dist(xl, y), math.dist(xc, y))
                B = 0.05 * s / (1.0 + 4.0 * math.dist(xl, xc)) if bs else 0.0
                return sig / math.sqrt(sig + B + N0)
            for _ in range(n_trials):
                xl, xc, y = (tuple(free[rng.integers(len(free))]) for _ in range(3))
                if not (_los(occ, *xl, *y) and _los(occ, *xc, *y)):
                    continue
                tau = snr(xc, xc, tuple(np.array(xc) + [3, 0]))
                if snr(xl, xc, y) < tau:
                    continue
                ev += 1
                near = xl if math.dist(xl, y) <= math.dist(xc, y) else xc
                if snr(near, near, y) < tau:
                    viol += 1
                if snr(near, near, y, bs=False) < tau:
                    viol_bound += 1
        res[law] = (ev, viol, viol_bound)
    return res
