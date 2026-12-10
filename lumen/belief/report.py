"""Reporting as a decision from the objective (SYSTEM D8, owner trade-off (b): report early vs wait for identity).

The scored picture quality is class-aware DetA = TP / (G + P - TP) per frame (metrics/hota.snapshot, averaged over
the similarity thresholds alpha). Reporting a track i adds one prediction that is a true positive with probability
p_i = r_i x P(MAP shape and colour correct) x q_loc,i (q_loc = P(reported position within the alpha threshold),
averaged over alpha), and a false positive otherwise. With E[G] = N (expected number of real targets: sum of track
existences + expected undetected count), the expected DetA of a reported set S is approximately
    F(S) = sum_S p / (N + |S| - sum_S p),
and adding track i raises F iff p_i > F / (1 + F). The F-maximising set is therefore a top-k set by p (Dinkelbach):
sort p, F_k from cumulative sums, report the best k. No hand threshold: the bar rises as the picture improves, so
early in a mission a half-identified track is worth reporting and later it is not. Class-unknown tracks
(p ~ r / (n_shape x n_colour)) are reported only while the picture is very poor, which is the class-aware metric's
own answer to "report as object, class unknown".
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

ALPHAS = np.arange(0.05, 0.96, 0.05)


def q_loc(ps, var_pos, d0):
    """P(2-D position error <= (1 - alpha) d0), averaged over alpha, as a mixture over class hypotheses.
    ps [N, K] class probabilities, var_pos [N, K] per-axis position variance per class. Rayleigh radial error."""
    a = jnp.asarray(ALPHAS)
    rho2 = ((1.0 - a) * d0) ** 2                                             # [A]
    pin = 1.0 - jnp.exp(-rho2[None, None, :] / (2.0 * jnp.maximum(var_pos, 1e-6))[..., None])   # [N, K, A]
    return jnp.sum(ps * pin.mean(-1), axis=1)


def best_set(p, n_exp):
    """Mask of the expected-DetA-maximising reported set for success probabilities p [N] (0 for empty slots)."""
    order = jnp.argsort(-p)
    ps = p[order]
    P = jnp.cumsum(ps)
    k = jnp.arange(1, p.shape[0] + 1)
    F = P / jnp.maximum(n_exp + k - P, 1e-9)
    F = jnp.where(ps > 0, F, -1.0)
    kb = jnp.where(jnp.max(F) > 0, jnp.argmax(F) + 1, 0)
    rank = jnp.empty_like(order).at[order].set(jnp.arange(p.shape[0]))
    return rank < kb


def decide(b, bc, lam_free_sum):
    """Report mask [NB] for the belief b (pmb.Belief): expected-DetA-optimal set."""
    tr = b.tr
    qc = jnp.max(tr.ps, 1) * jnp.max(tr.pc, 1)
    ql = jnp.where(bc.rep_d0 > 0, q_loc(tr.ps, tr.ck[..., 0], jnp.maximum(bc.rep_d0, 1e-3)), 1.0)
    live = tr.r > bc.r_prune
    p = jnp.where(live, tr.r * qc * ql, 0.0)
    n_exp = jnp.sum(jnp.where(live, tr.r, 0.0)) + lam_free_sum
    return best_set(p, n_exp)


def best_set_np(p, n_exp):
    """numpy twin of best_set (trace rescoring)."""
    order = np.argsort(-p)
    ps = p[order]
    P = np.cumsum(ps)
    k = np.arange(1, len(p) + 1)
    F = np.where(ps > 0, P / np.maximum(n_exp + k - P, 1e-9), -1.0)
    kb = int(np.argmax(F) + 1) if len(F) and F.max() > 0 else 0
    m = np.zeros(len(p), bool)
    m[order[:kb]] = True
    return m
