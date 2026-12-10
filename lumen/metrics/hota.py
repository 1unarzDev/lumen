"""HOTA for point targets with class identity (SYSTEM.md D11), host-side numpy.

Similarity between a ground-truth target g and a reported track p: S = max(0, 1 - d/d0) if the reported class
(shape, colour) equals the truth class, else 0 (class-aware: a found-but-misidentified target counts as a miss
plus a false positive). d is 3-D Euclidean distance; d0 is per platform (SOURCES metrics.d0).

`Hota` accumulates TrackEval's algorithm (Luiten et al., IJCV 2021; TrackEval hota.py): pass 1 collects the
global alignment score over the whole sequence, pass 2 matches each frame by Hungarian on (alignment * S) and
counts per alpha in {0.05, ..., 0.95}. Because pass 1 needs the whole sequence, frames are buffered.
`snapshot(...)` is the single-frame score used for the anytime curve: mean over alpha of DetA_alpha
(association is trivially perfect within one frame).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

ALPHAS = np.arange(0.05, 0.96, 0.05)
EPS = np.finfo(float).eps


def similarity(gt_pos, gt_cls, pr_pos, pr_cls, d0):
    if len(gt_pos) == 0 or len(pr_pos) == 0:
        return np.zeros((len(gt_pos), len(pr_pos)))
    d = np.linalg.norm(gt_pos[:, None, :] - pr_pos[None, :, :], axis=-1)
    same = np.all(gt_cls[:, None, :] == pr_cls[None, :, :], axis=-1)
    return np.where(same, np.maximum(0.0, 1.0 - d / d0), 0.0)


def snapshot(gt_pos, gt_cls, pr_pos, pr_cls, d0, class_aware=True):
    """Single-frame HOTA (= mean_alpha DetA_alpha) and LocA. Returns (score, loca, n_tp_at_0.5)."""
    G, P = len(gt_pos), len(pr_pos)
    if G == 0 and P == 0:
        return 1.0, 1.0, 0
    if G == 0 or P == 0:
        return 0.0, 1.0, 0
    cls_g = gt_cls if class_aware else np.zeros_like(gt_cls)
    cls_p = pr_cls if class_aware else np.zeros_like(pr_cls)
    S = similarity(gt_pos, cls_g, pr_pos, cls_p, d0)
    r, c = linear_sum_assignment(-S)
    s = S[r, c]
    tp = np.array([(s >= a - EPS).sum() for a in ALPHAS])
    det = tp / (G + P - tp)
    loca = s[s > 0].mean() if np.any(s > 0) else 1.0
    return float(det.mean()), float(loca), int((s >= 0.5).sum())


class Hota:
    def __init__(self, d0):
        self.d0 = d0
        self.frames = []

    def add(self, gt_ids, gt_pos, gt_cls, pr_ids, pr_pos, pr_cls):
        self.frames.append((np.asarray(gt_ids), np.asarray(gt_pos, float), np.asarray(gt_cls),
                            np.asarray(pr_ids), np.asarray(pr_pos, float), np.asarray(pr_cls)))

    def result(self):
        gmap, pmap = {}, {}
        for g, _, _, p, _, _ in self.frames:
            for i in g:
                gmap.setdefault(int(i), len(gmap))
            for i in p:
                pmap.setdefault(int(i), len(pmap))
        NG, NP = max(1, len(gmap)), max(1, len(pmap))
        pot = np.zeros((NG, NP))
        gcount = np.zeros((NG, 1))
        pcount = np.zeros((1, NP))
        sims = []
        for g, gp, gc, p, pp, pc in self.frames:
            gi = np.array([gmap[int(i)] for i in g], int)
            pi = np.array([pmap[int(i)] for i in p], int)
            S = similarity(gp, gc, pp, pc, self.d0)
            sims.append((gi, pi, S))
            if len(gi) and len(pi):
                den = S.sum(0)[None, :] + S.sum(1)[:, None] - S
                iou = np.where(den > EPS, S / np.maximum(den, EPS), 0.0)
                pot[gi[:, None], pi[None, :]] += iou
            gcount[gi] += 1
            pcount[0, pi] += 1
        gas = pot / np.maximum(gcount + pcount - pot, EPS)
        A = len(ALPHAS)
        TP, FN, FP, LOC = np.zeros(A), np.zeros(A), np.zeros(A), np.zeros(A)
        mc = np.zeros((A, NG, NP))
        for gi, pi, S in sims:
            if len(gi) == 0:
                FP += len(pi)
                continue
            if len(pi) == 0:
                FN += len(gi)
                continue
            score = gas[gi[:, None], pi[None, :]] * S
            r, c = linear_sum_assignment(-score)
            s = S[r, c]
            for a, al in enumerate(ALPHAS):
                ok = s >= al - EPS
                n = ok.sum()
                TP[a] += n
                FN[a] += len(gi) - n
                FP[a] += len(pi) - n
                LOC[a] += s[ok].sum()
                mc[a, gi[r[ok]], pi[c[ok]]] += 1
        assa = np.zeros(A)
        for a in range(A):
            ass = mc[a] / np.maximum(gcount + pcount - mc[a], EPS)
            assa[a] = (mc[a] * ass).sum() / max(1.0, TP[a])
        deta = TP / np.maximum(TP + FN + FP, 1.0)
        hota = np.sqrt(deta * assa)
        loca = LOC / np.maximum(TP, 1.0)
        return dict(HOTA=float(hota.mean()), DetA=float(deta.mean()), AssA=float(assa.mean()),
                    LocA=float(loca.mean()))


def idf1(frames, d0):
    """ID-F1 (Ristani et al. 2016): global one-to-one gt<->track assignment maximizing identity true positives.
    A frame counts for a pair when both are present, classes match and distance < d0."""
    gmap, pmap = {}, {}
    for g, _, _, p, _, _ in frames:
        for i in g:
            gmap.setdefault(int(i), len(gmap))
        for i in p:
            pmap.setdefault(int(i), len(pmap))
    NG, NP = len(gmap), len(pmap)
    if NG == 0 or NP == 0:
        return 0.0 if NG + NP else 1.0
    m = np.zeros((NG, NP))
    glen, plen = np.zeros(NG), np.zeros(NP)
    for g, gp, gc, p, pp, pc in frames:
        gi = np.array([gmap[int(i)] for i in g], int)
        pi = np.array([pmap[int(i)] for i in p], int)
        glen[gi] += 1
        plen[pi] += 1
        if len(gi) and len(pi):
            d = np.linalg.norm(np.asarray(gp)[:, None] - np.asarray(pp)[None], axis=-1)
            same = np.all(np.asarray(gc)[:, None] == np.asarray(pc)[None], axis=-1)
            m[gi[:, None], pi[None, :]] += (d < d0) & same
    r, c = linear_sum_assignment(-m)
    idtp = m[r, c].sum()
    return float(2 * idtp / (glen.sum() + plen.sum()))


def gospa(gt_pos, pr_pos, c=2.0, p=2):
    """GOSPA with alpha = 2 (Rahmathullah et al. 2017): localization + c^p/2 per missed or false target."""
    G, P = len(gt_pos), len(pr_pos)
    if G == 0 and P == 0:
        return 0.0
    if G == 0 or P == 0:
        return float((c ** p / 2 * (G + P)) ** (1 / p))
    d = np.minimum(np.linalg.norm(np.asarray(gt_pos)[:, None] - np.asarray(pr_pos)[None], axis=-1), c)
    r, cc = linear_sum_assignment(d ** p)
    dd = d[r, cc]
    ok = dd < c
    return float(((dd[ok] ** p).sum() + c ** p / 2 * (G + P - 2 * ok.sum())) ** (1 / p))
