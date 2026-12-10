"""Measured forward-looking-sonar statistics from UATD (Tritech Gemini 1200ik) for checking lumen's sonar model.

Data: Xie, Yang, Qiu, "A Dataset with Multibeam Forward-Looking Sonar for Underwater Object Detection",
Sci. Data 9:739 (2022), figshare 21331143 (UATD_Training.zip, UATD_Test_1.zip, UATD_Test_2.zip). The zips are read
in place (never extracted, nothing shipped with the data is executed). Run with `python -I`.

Image layout (established from the data, see docs/knowledge/CHECK_sonar_uatd.md): BMP channel 0 is the raw polar
echo-intensity frame from the Gemini SDK, width = beams spanning 120 deg (512 beams at 720 kHz, 1024 at 1200 kHz),
height = range samples, row 0 = FAR range (annotation <range>), last row = sonar. Pixel values behave as linear
amplitude (local std/mean ~ 0.5, the Rayleigh-amplitude value 0.523) but are gain-set by the sonar, so absolute
levels are not calibrated dB.

Stages (all in one run):
  1. per image: CA-CFAR ratio map (two windows), per-box echo statistics, per-box max CFAR ratio (+ empty control box)
  2. every --bg-stride-th image: K-distribution / Rayleigh discrete-ML fits of background cells, CFAR ratio
     histograms over background pixels, false-alarm cluster counts
  3. aggregate -> results/real/sonar_uatd_{background,targets,cfar}.csv (+ *_cells / *_summary) and PNG plots

Usage: .venv/bin/python -I lumen/checks/sonar_uatd.py --data .tmp/data/uatd --out results/real [--workers 3]
"""
import argparse
import os as _os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
import csv
import io
import json
import math
import os
import pickle
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict

import numpy as np
from scipy import ndimage, optimize, special, stats

PARTS = ["UATD_Training", "UATD_Test_1", "UATD_Test_2"]
AZ_DEG = 120.0
ACOUSTIC_BW = {"720k": 1.0, "1200k": 0.6}  # deg, Table 1 of Xie et al. 2022 (Tritech spec)
SECTOR_DEG = 7.5  # K-fit cell width in azimuth
RBIN_K = 1.0  # m, K-fit cell depth in range
MIN_CELL_PX = 1500
NU_RAYLEIGH = 1000.0  # code for 'K fit ran to the Rayleigh limit (nu > 100)'
MIN_FIT_AMP = 4.0  # counts; below this the 8-bit quantisation dominates the shape
# CA-CFAR windows as half-sizes (beams at 1200 kHz, rows). Beams are halved at 720 kHz so the angular window matches.
WINDOWS = {"W_large": dict(gb=16, gr=16, tb=40, tr=40), "W_small": dict(gb=6, gr=3, tb=16, tr=12)}
MEAN_FLOOR = 0.25  # counts^2, floor on the training mean (all-zero water-column patches)
LOW_RMS = 3.0  # counts; training rms below this = "noise" regime (water column, quantised), else "reverb"
DB_EDGES = np.arange(-30.0, 45.01, 0.1)
RB_PFA = [0, 5, 10, 15, 20, 25]
RB_PD = [0, 3, 4, 5, 6, 8, 12, 25]
CLUSTER_ALPHAS = [10, 12, 14, 16, 18, 20, 22, 24]
OPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
DR_CLASSES = [(0, 7), (7, 14), (14, 30)]  # output range-pixel size classes, mm
CLASSES = ["ball", "cube", "cylinder", "human body", "tyre", "circle cage", "square cage", "metal bucket", "plane",
           "rov"]


def scene_of(c):
    """Scene proxy from logged sound speed: <1490 m/s consistent with fresh water (lake), >=1490 with seawater."""
    return "c<1490" if c < 1490 else "c>=1490"


# ----------------------------------------------------------------------------------------------------------- index
def build_index(data):
    recs = []
    for part in PARTS:
        z = zipfile.ZipFile(os.path.join(data, part + ".zip"))
        for n in sorted(z.namelist()):
            if not (n.endswith(".xml") and "/annotations/" in n):
                continue
            t = ET.fromstring(z.read(n))
            s, sz = t.find("sonar"), t.find("size")
            objs = []
            for o in t.findall("object"):
                bb = o.find("bndbox")
                objs.append((o.find("name").text.strip(),
                             [int(float(bb.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")]))
            recs.append(dict(part=part, name=n.split("/")[-1][:-4], R=float(s.find("range").text),
                             freq=s.find("frequency").text.strip(), c=float(s.find("soundspeed").text),
                             W=int(sz.find("width").text), H=int(sz.find("height").text), objs=objs))
    return recs


# -------------------------------------------------------------------------------------------------- distributions
def k_logsf(a, mu, nu):
    """log P(A > a) for K-distributed amplitude, mean intensity mu = E[A^2], shape nu."""
    a = np.asarray(a, float)
    x = a * np.sqrt(nu / mu)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(2.0) - special.gammaln(nu) + nu * np.log(x) + np.log(special.kve(nu, 2 * x)) - 2 * x
    out = np.where(a <= 0, 0.0, out)
    return np.minimum(out, 0.0)


def disc_probs(logsf_fn, k):
    """Bin probabilities for integer amplitudes k with values 0,1 lumped (k<=1) and 255 as saturation."""
    lo = np.where(k <= 1, -1.0, k - 0.5)
    hi = np.where(k >= 255, np.inf, k + 0.5)
    s_lo = np.where(lo < 0, 1.0, np.exp(logsf_fn(np.maximum(lo, 0))))
    s_hi = np.where(np.isinf(hi), 0.0, np.exp(logsf_fn(np.where(np.isinf(hi), 0, hi))))
    return np.maximum(s_lo - s_hi, 1e-300)


def fit_cell(vals):
    """Discrete ML fits of K and Rayleigh to integer amplitudes. Returns dict."""
    cnt = np.bincount(vals, minlength=256).astype(float)
    cnt[1] += cnt[0]
    cnt[0] = 0
    k = np.nonzero(cnt)[0]
    c = cnt[k]
    a = vals.astype(float)
    mu0 = float((a ** 2).mean())
    m2 = float((a ** 4).mean()) / mu0 ** 2  # E[I^2]/E[I]^2 = 2(1+1/nu)
    nu_mom = 1.0 / (m2 / 2 - 1) if m2 > 2.0 else np.inf

    def nll_r(lmu):
        mu = math.exp(lmu)
        return -(c * np.log(disc_probs(lambda x: -(x ** 2) / mu, k))).sum()

    rr = optimize.minimize_scalar(nll_r, bounds=(math.log(mu0) - 2, math.log(mu0) + 2), method="bounded")

    def nll_k(p):
        mu, nu = math.exp(p[0]), math.exp(p[1])
        return -(c * np.log(disc_probs(lambda x: k_logsf(x, mu, nu), k))).sum()

    nu_init = min(max(nu_mom if np.isfinite(nu_mom) else 50.0, 0.1), 100.0)
    lo_b, hi_b = math.log(0.05), math.log(300.0)

    def nll_kb(p):  # bounded via clipping; nu=300 is indistinguishable from Rayleigh at these sample sizes
        return nll_k([p[0], min(max(p[1], lo_b), hi_b)])

    opts = dict(xatol=1e-3, fatol=1e-3, maxfev=400)
    rk = optimize.minimize(nll_kb, [math.log(mu0), math.log(nu_init)], method="Nelder-Mead", options=opts)
    if rk.fun > rr.fun:  # K nests Rayleigh as nu->inf; guard against a poor local optimum
        rk2 = optimize.minimize(nll_kb, [float(rr.x), hi_b], method="Nelder-Mead", options=opts)
        if rk2.fun < rk.fun:
            rk = rk2
    rk.x[1] = min(max(rk.x[1], lo_b), hi_b)

    def nll_w(p):  # Weibull amplitude, shape kw (2 = Rayleigh, <2 heavier tail, >2 sub-Rayleigh)
        lam, kw = math.exp(p[0]), math.exp(p[1])
        return -(c * np.log(disc_probs(lambda x: -(x / lam) ** kw, k))).sum()

    rw = optimize.minimize(nll_w, [0.5 * math.log(mu0), math.log(2.0)], method="Nelder-Mead", options=opts)
    nu_fit = float(math.exp(rk.x[1]))
    return dict(nu=nu_fit if nu_fit <= 100 else NU_RAYLEIGH, mu=float(math.exp(rk.x[0])), nu_mom=float(nu_mom),
                weibull_k=float(math.exp(rw.x[1])), dAIC_weibull_vs_K=float(2 * (rk.fun - rw.fun)),
                cv_amp=float(a.std() / a.mean()),
                dAIC=float(2 * (rr.fun - rk.fun) - 2), n=int(len(vals)), amp_mean=float(a.mean()),
                rms=float(math.sqrt(mu0)))


def k_pfa(alpha, nu):
    """P(I/E[I] > alpha) for K intensity with shape nu (CA-CFAR with infinite training)."""
    x = np.sqrt(alpha * nu)
    return np.exp(np.log(2.0) - special.gammaln(nu) + nu * np.log(x) + np.log(special.kve(nu, 2 * x)) - 2 * x)


# ---------------------------------------------------------------------------------------------------------- CFAR
def box_sum(cs, H, W, hr, hb):
    """Sum over [i-hr, i+hr] x [j-hb, j+hb] (clipped) from a padded cumulative-sum array cs of shape (H+1, W+1)."""
    i = np.arange(H)
    j = np.arange(W)
    r0, r1 = np.clip(i - hr, 0, H), np.clip(i + hr + 1, 0, H)
    c0, c1 = np.clip(j - hb, 0, W), np.clip(j + hb + 1, 0, W)
    s = cs[r1][:, c1] - cs[r0][:, c1] - cs[r1][:, c0] + cs[r0][:, c0]
    n = np.outer(r1 - r0, c1 - c0)
    return s, n


def cfar_ratio(I, win, beam_scale):
    H, W = I.shape
    cs = np.zeros((H + 1, W + 1))
    cs[1:, 1:] = I.cumsum(0).cumsum(1)
    gb, tb = max(1, int(round(win["gb"] * beam_scale))), max(2, int(round(win["tb"] * beam_scale)))
    sb, nb = box_sum(cs, H, W, win["tr"], tb)
    sg, ng = box_sum(cs, H, W, win["gr"], gb)
    m = (sb - sg) / np.maximum(nb - ng, 1)
    m = np.maximum(m, MEAN_FLOOR)
    interior = np.zeros((H, W), bool)
    interior[win["tr"]:H - win["tr"], tb:W - tb] = True
    return (I / m).astype(np.float32), m.astype(np.float32), interior


# ------------------------------------------------------------------------------------------------------- per image
_Z = {}


def load_img(data, rec):
    if rec["part"] not in _Z:
        _Z[rec["part"]] = zipfile.ZipFile(os.path.join(data, rec["part"] + ".zip"))
    from PIL import Image
    b = _Z[rec["part"]].read(f"{rec['part']}/images/{rec['name']}.bmp")
    a = np.asarray(Image.open(io.BytesIO(b)))
    return a[..., 0] if a.ndim == 3 else a


def process(args):
    data, rec, do_bg = args
    a = load_img(data, rec)
    H, W = a.shape
    freq, R = rec["freq"], rec["R"]
    dth = AZ_DEG / W
    bscale = W / 1024.0
    rows_r = R * (H - np.arange(H) - 0.5) / H  # row 0 = far
    dr = R / H
    I = a.astype(np.float32) ** 2
    out = dict(freq=freq, part=rec["part"], name=rec["name"], R=R, scene=scene_of(rec["c"]), H=H, W=W)

    boxes = []
    for cls, (x0, y0, x1, y1) in rec["objs"]:
        x0, x1 = max(0, min(x0, x1)), min(W - 1, max(x0, x1))
        y0, y1 = max(0, min(y0, y1)), min(H - 1, max(y0, y1))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        boxes.append((cls, x0, y0, x1, y1))
    boxmask = np.zeros((H, W), bool)
    for _, x0, y0, x1, y1 in boxes:
        boxmask[max(0, y0 - 4):y1 + 5, max(0, x0 - 4):x1 + 5] = True

    ratios = {}
    for wn, win in WINDOWS.items():
        ratios[wn] = cfar_ratio(I, win, bscale)

    # ---- targets
    trows = []
    gap = max(2, int(round(8 * bscale)))
    for bi, (cls, x0, y0, x1, y1) in enumerate(boxes):
        sub = a[y0:y1 + 1, x0:x1 + 1].astype(float)
        w = x1 - x0 + 1
        bw = max(w, int(round(32 * bscale)))
        band = np.zeros((H, W), bool)
        band[y0:y1 + 1, max(0, x0 - gap - bw):max(0, x0 - gap)] = True
        band[y0:y1 + 1, min(W, x1 + gap + 1):min(W, x1 + gap + 1 + bw)] = True
        band &= ~boxmask
        bg = a[band].astype(float)
        rc = float(rows_r[(y0 + y1) // 2])
        rn = float(rows_r[y1])
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        peak = float(sub[iy, ix])
        row = {"freq": freq, "scene": out["scene"], "part": rec["part"], "image": rec["name"], "R_set_m": R,
               "class": cls, "r_center_m": round(rc, 3), "r_near_m": round(rn, 3),
               "azimuth_deg": round(-60 + (x0 + x1 + 1) / 2 * dth, 2),
               "box_beams": w, "box_rows": y1 - y0 + 1, "box_deg": round(w * dth, 3),
               "box_crossrange_m": round(w * dth * math.pi / 180 * rc, 3), "box_range_m": round((y1 - y0 + 1) * dr, 3),
               "peak_amp": peak, "mean_amp": round(float(sub.mean()), 3),
               "p95_amp": float(np.percentile(sub, 95))}
        if bg.size >= 200:
            bg_rms = math.sqrt(max((bg ** 2).mean(), MEAN_FLOOR))
            bg_mean = max(bg.mean(), 0.5)
            excess = float((sub ** 2).sum() - sub.size * (bg ** 2).mean())
            prof = a[max(0, y0 + iy - 1):y0 + iy + 2, x0:x1 + 1].max(axis=0).astype(float)
            pk = prof[ix]

            def span(level):
                lo = ix
                while lo > 0 and prof[lo - 1] >= level:
                    lo -= 1
                hi = ix
                while hi < len(prof) - 1 and prof[hi + 1] >= level:
                    hi += 1
                return hi - lo + 1

            n3, n6 = span(pk / math.sqrt(2)), span(pk / 2)
            hot = sub > bg_rms * 10 ** (10 / 20)
            row.update({"bg_mean_amp": round(bg_mean, 3), "bg_rms_amp": round(bg_rms, 3),
                        "bg_regime": "noise" if bg_rms < LOW_RMS else "reverb",
                        "sbr_peak_db": round(20 * math.log10(max(peak, 0.5) / bg_rms), 2),
                        "sbr_mean_db": round(20 * math.log10(max(sub.mean(), 0.5) / bg_mean), 2),
                        "excess_int_db": round(10 * math.log10(excess), 2) if excess > 0 else float("nan"),
                        "w3db_beams": n3, "w6db_beams": n6, "w3db_deg": round(n3 * dth, 3),
                        "w6db_deg": round(n6 * dth, 3),
                        "beams_gt10db": int(hot.any(axis=0).sum()), "rows_gt10db": int(hot.any(axis=1).sum()),
                        "crossrange_gt10db_m": round(hot.any(axis=0).sum() * dth * math.pi / 180 * rc, 3)})
        # CFAR: max ratio in box and in an empty control box at the same rows
        for wn, (rat, _, _) in ratios.items():
            row[f"maxratio_db_{wn}"] = round(10 * math.log10(max(float(rat[y0:y1 + 1, x0:x1 + 1].max()), 1e-6)), 2)
        ctrl = None
        for kk in (1, -1, 2, -2, 3, -3):
            cx0 = x0 + kk * (w + gap)
            cx1 = cx0 + w - 1
            if cx0 < 0 or cx1 >= W:
                continue
            if boxmask[y0:y1 + 1, max(0, cx0 - 4):cx1 + 5].any():
                continue
            ctrl = (cx0, cx1)
            break
        for wn, (rat, _, _) in ratios.items():
            row[f"ctrl_maxratio_db_{wn}"] = (round(10 * math.log10(max(float(rat[y0:y1 + 1, ctrl[0]:ctrl[1] + 1].max()),
                                                                          1e-6)), 2) if ctrl else float("nan"))
        trows.append(row)
    out["targets"] = trows

    if not do_bg:
        return out

    # ---- background: K fits on cells (boxes and their far-range shadow sectors excluded)
    shmask = boxmask.copy()
    for _, x0, y0, x1, y1 in boxes:
        shmask[:y0, max(0, x0 - 4):x1 + 5] = True
    sec = int(round(SECTOR_DEG / dth))
    cells = []
    rb = np.floor(rows_r / RBIN_K).astype(int)
    for b in np.unique(rb):
        rr = np.nonzero(rb == b)[0]
        if len(rr) < 20:
            continue
        for s0 in range(0, W - sec + 1, sec):
            blk = a[rr[0]:rr[-1] + 1, s0:s0 + sec]
            m = ~shmask[rr[0]:rr[-1] + 1, s0:s0 + sec]
            v = blk[m]
            if v.size < MIN_CELL_PX:
                continue
            h = blk.shape[0] // 2  # homogeneity: rms of near half vs far half of the cell
            i_far = (blk[:h][m[:h]].astype(float) ** 2).mean() if m[:h].any() else np.nan
            i_near = (blk[h:][m[h:]].astype(float) ** 2).mean() if m[h:].any() else np.nan
            grad_db = 10 * math.log10(max(i_far, MEAN_FLOOR) / max(i_near, MEAN_FLOOR))
            cell = dict(freq=freq, scene=out["scene"], image=f"{rec['part']}/{rec['name']}", R_set_m=R,
                        rbin_m=float(b * RBIN_K), sector_deg=round(-60 + (s0 + sec / 2) * dth, 2),
                        n=int(v.size), amp_mean=float(v.mean()), rms=float(math.sqrt((v.astype(float) ** 2).mean())),
                        grad_db=round(grad_db, 2))
            if cell["amp_mean"] >= MIN_FIT_AMP:
                cell.update(fit_cell(v.astype(np.int64)))
            cells.append(cell)
    out["cells"] = cells

    # ---- CFAR ratio histograms over background pixels, by regime and range bin
    hists = {}
    rbin_pix = np.digitize(rows_r, RB_PFA) - 1  # per row
    for wn, (rat, m, interior) in ratios.items():
        valid = interior & ~boxmask
        reg = (np.sqrt(m) >= LOW_RMS).astype(np.int64)  # 0 noise, 1 reverb
        rbp = np.broadcast_to(np.clip(rbin_pix, 0, len(RB_PFA) - 2)[:, None], (H, W))
        db = 10 * np.log10(np.maximum(rat[valid], 1e-6))
        di = np.clip(np.digitize(db, DB_EDGES) - 1, 0, len(DB_EDGES) - 2)
        key = reg[valid] * (len(RB_PFA) - 1) + rbp[valid]
        hh = np.bincount(key * (len(DB_EDGES) - 1) + di,
                         minlength=2 * (len(RB_PFA) - 1) * (len(DB_EDGES) - 1))
        hists[wn] = hh.reshape(2, len(RB_PFA) - 1, len(DB_EDGES) - 1).astype(np.int64)
        # false-alarm clusters (8-connected) per frame
        rows_valid = valid.any(axis=1)
        area = float((valid.sum(axis=1) * dth * math.pi / 180 * rows_r * dr).sum())
        cl = []
        for al in CLUSTER_ALPHAS:
            lab, ncl = ndimage.label((rat > 10 ** (al / 10)) & valid, structure=np.ones((3, 3)))
            cl.append(ncl)
        out.setdefault("clusters", {})[wn] = dict(alphas=CLUSTER_ALPHAS, n=cl, area_m2=area,
                                                  n_px=int(valid.sum()), rows=int(rows_valid.sum()))
    out["hists"] = hists
    return out


# ------------------------------------------------------------------------------------------------------- aggregate
def cp_ci(k, n, a=0.05):
    if n == 0:
        return (float("nan"), float("nan"))
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def boot_median_ci(values, groups, n_boot=400, seed=0):
    """95% CI of the median, resampling whole groups (images)."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for v, g in zip(values, groups):
        by[g].append(v)
    keys = list(by)
    arrs = [np.array(by[k]) for k in keys]
    if len(keys) < 3:
        return (float("nan"), float("nan"))
    meds = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        meds.append(np.percentile(np.concatenate([arrs[p] for p in pick]), 50, method="lower"))
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def boot_rate_ci(hits, blocks, n_boot=400, seed=0):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for h, b in zip(hits, blocks):
        by[b].append(h)
    arrs = [np.array(v) for v in by.values()]
    if len(arrs) < 3:
        return (float("nan"), float("nan"))
    rs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(arrs), len(arrs))
        cat = np.concatenate([arrs[p] for p in pick])
        rs.append(cat.mean())
    return float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


def write_csv(path, rows, fields=None):
    if not rows:
        return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def aggregate(raw, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    targets = [t for r in raw for t in r["targets"]]
    cells = [c for r in raw if "cells" in r for c in r["cells"]]
    freqs = ["720k", "1200k"]
    # output range-pixel size (m): the Gemini software resamples range to the image height, so this sets how many
    # native range samples (2.4 mm at 1200 kHz, 4 mm at 720 kHz) are merged into one pixel
    drmap = {f"{r['part']}/{r['name']}": r["R"] / r["H"] for r in raw if "H" in r}
    for c in cells:
        c["dr_mm"] = round(1000 * drmap.get(c["image"], float("nan")), 2)

    # ===================================================================== background
    fit = [c for c in cells if "nu" in c and abs(c["grad_db"]) <= 3.0]
    bgrows = []

    def summarize(sel, **key):
        nus = np.array([c["nu"] for c in sel])
        if len(nus) == 0:
            return None
        lo, hi = boot_median_ci(nus, [c["image"] for c in sel])
        pct = lambda q: float(np.percentile(nus, q, method="lower"))
        return dict(key, n_cells=len(sel), n_images=len({c["image"] for c in sel}),
                    nu_median=pct(50), nu_ci95_lo=lo, nu_ci95_hi=hi,
                    nu_q25=pct(25), nu_q75=pct(75),
                    nu_mom_median=float(np.median([min(c["nu_mom"], 1e3) for c in sel])),
                    frac_K_preferred=float(np.mean([c["dAIC"] > 10 for c in sel])),
                    frac_nu_gt_20=float(np.mean(nus > 20)), frac_rayleigh_limit=float(np.mean(nus >= NU_RAYLEIGH)),
                    weibull_k_median=float(np.median([c["weibull_k"] for c in sel])),
                    weibull_k_q25=float(np.percentile([c["weibull_k"] for c in sel], 25)),
                    weibull_k_q75=float(np.percentile([c["weibull_k"] for c in sel], 75)),
                    cv_amp_median=float(np.median([c["cv_amp"] for c in sel])),
                    rms_median_db=float(np.median([20 * math.log10(c["rms"]) for c in sel])))

    for f in freqs:
        for scene in ["all", "c<1490", "c>=1490"]:
            sel0 = [c for c in fit if c["freq"] == f and (scene == "all" or c["scene"] == scene)]
            s = summarize(sel0, level="pooled", freq=f, scene=scene, rbin_m="all")
            if s:
                bgrows.append(s)
            for b in range(0, 26):
                s = summarize([c for c in sel0 if c["rbin_m"] == b], level="range_bin", freq=f, scene=scene,
                              rbin_m=b)
                if s and s["n_cells"] >= 20:
                    bgrows.append(s)
        for lo, hi in [(4, 8), (8, 12), (12, 20), (20, 40), (40, 255)]:
            s = summarize([c for c in fit if c["freq"] == f and lo <= c["rms"] < hi], level="rms_bin", freq=f,
                          scene="all", rbin_m="all", rms_lo=lo, rms_hi=hi)
            if s:
                bgrows.append(s)
        for d0, d1 in DR_CLASSES:
            for r0, r1 in [(0, 25), (0, 4), (4, 8), (8, 12), (12, 16), (16, 25)]:
                s = summarize([c for c in fit if c["freq"] == f and d0 <= c["dr_mm"] < d1 and r0 <= c["rbin_m"] < r1],
                              level="pixel_size", freq=f, scene="all", rbin_m=f"{r0}-{r1}", dr_mm_lo=d0, dr_mm_hi=d1)
                if s and s["n_cells"] >= 50:
                    bgrows.append(s)
        # all cells (fitted or not): background level vs range, both regimes
        for b in range(0, 26):
            sel = [c for c in cells if c["freq"] == f and c["rbin_m"] == b]
            if len(sel) < 20:
                continue
            rms = np.array([c["rms"] for c in sel])
            bgrows.append(dict(level="level_vs_range", freq=f, scene="all", rbin_m=b, n_cells=len(sel),
                               n_images=len({c["image"] for c in sel}),
                               rms_median_db=float(np.median(20 * np.log10(np.maximum(rms, 0.5)))),
                               rms_q10_db=float(np.percentile(20 * np.log10(np.maximum(rms, 0.5)), 10)),
                               rms_q90_db=float(np.percentile(20 * np.log10(np.maximum(rms, 0.5)), 90)),
                               frac_cells_fit=float(np.mean([c["amp_mean"] >= MIN_FIT_AMP for c in sel]))))
        # per image
        byimg = defaultdict(list)
        for c in fit:
            if c["freq"] == f:
                byimg[c["image"]].append(c)
        for im, cs in byimg.items():
            if len(cs) < 5:
                continue
            nus = np.array([c["nu"] for c in cs])
            bgrows.append(dict(level="image", freq=f, scene=cs[0]["scene"], rbin_m="all", image=im,
                               R_set_m=cs[0]["R_set_m"], n_cells=len(cs), n_images=1,
                               nu_median=float(np.median(nus)), nu_q25=float(np.percentile(nus, 25)),
                               nu_q75=float(np.percentile(nus, 75)),
                               frac_K_preferred=float(np.mean([c["dAIC"] > 10 for c in cs]))))
    write_csv(os.path.join(out_dir, "sonar_uatd_background.csv"), bgrows)
    write_csv(os.path.join(out_dir, "sonar_uatd_background_cells.csv"), cells)

    # ===================================================================== targets
    write_csv(os.path.join(out_dir, "sonar_uatd_targets.csv"), targets)
    tsum = []
    for f in freqs:
        for cls in CLASSES:
            for i in range(len(RB_PD) - 1):
                sel = [t for t in targets if t["freq"] == f and t["class"] == cls and "sbr_peak_db" in t
                       and RB_PD[i] <= t["r_center_m"] < RB_PD[i + 1]]
                if len(sel) < 5:
                    continue
                g = lambda k: np.array([t[k] for t in sel], float)
                ex = g("excess_int_db")
                tsum.append(dict(freq=f, cls=cls, r_lo=RB_PD[i], r_hi=RB_PD[i + 1], n=len(sel),
                                 r_median=float(np.median(g("r_center_m"))),
                                 peak_amp_median=float(np.median(g("peak_amp"))),
                                 bg_rms_median_db=float(np.median(20 * np.log10(g("bg_rms_amp")))),
                                 sbr_peak_db_median=float(np.median(g("sbr_peak_db"))),
                                 sbr_peak_db_q25=float(np.percentile(g("sbr_peak_db"), 25)),
                                 sbr_peak_db_q75=float(np.percentile(g("sbr_peak_db"), 75)),
                                 sbr_mean_db_median=float(np.median(g("sbr_mean_db"))),
                                 excess_int_db_median=float(np.nanmedian(ex)) if np.isfinite(ex).any() else np.nan,
                                 w3db_deg_median=float(np.median(g("w3db_deg"))),
                                 w6db_deg_median=float(np.median(g("w6db_deg"))),
                                 beams_gt10db_median=float(np.median(g("beams_gt10db"))),
                                 crossrange_gt10db_m_median=float(np.median(g("crossrange_gt10db_m"))),
                                 box_crossrange_m_median=float(np.median(g("box_crossrange_m")))))
    write_csv(os.path.join(out_dir, "sonar_uatd_targets_summary.csv"), tsum)
    # relative echo level per class vs the ball, paired within the same frame (operator gain cancels)
    byframe = defaultdict(list)
    for t in targets:
        if "excess_int_db" in t and np.isfinite(t["excess_int_db"]):
            byframe[(t["freq"], t["part"], t["image"])].append(t)
    rel = []
    rng = np.random.default_rng(0)
    for f in freqs:
        for cls in CLASSES[1:]:
            d_ex, d_pk, d_r, blk = [], [], [], []
            for (ff, part, im), ts in byframe.items():
                if ff != f:
                    continue
                balls = [t for t in ts if t["class"] == "ball"]
                others = [t for t in ts if t["class"] == cls]
                for o in others:
                    for b in balls:
                        d_ex.append(o["excess_int_db"] - b["excess_int_db"])
                        d_pk.append(20 * math.log10(max(o["peak_amp"], 0.5) / max(b["peak_amp"], 0.5)))
                        d_r.append(o["r_center_m"] - b["r_center_m"])
                        blk.append(f"{part}/{int(im) // 25}")
            if len(d_ex) < 10:
                # unpaired fallback, matched range band 3-6 m (gain NOT cancelled)
                sel = [t for t in targets if t["freq"] == f and "excess_int_db" in t and 3 <= t["r_center_m"] < 6
                       and np.isfinite(t["excess_int_db"])]
                a_ = np.array([t["excess_int_db"] for t in sel if t["class"] == cls])
                b_ = np.array([t["excess_int_db"] for t in sel if t["class"] == "ball"])
                if len(a_) >= 10 and len(b_) >= 10:
                    rel.append(dict(freq=f, cls=cls, method="unpaired_3-6m_gain_not_cancelled", n_pairs=len(a_),
                                    d_excess_db_median=float(np.median(a_) - np.median(b_))))
                continue
            d_ex, d_pk, d_r = map(np.array, (d_ex, d_pk, d_r))
            lo, hi = boot_median_ci(d_ex, blk)
            rel.append(dict(freq=f, cls=cls, method="paired_same_frame", n_pairs=len(d_ex),
                            n_blocks=len(set(blk)), d_excess_db_median=float(np.median(d_ex)),
                            d_excess_ci95_lo=lo, d_excess_ci95_hi=hi, d_peak_db_median=float(np.median(d_pk)),
                            d_range_m_median=float(np.median(d_r))))
    write_csv(os.path.join(out_dir, "sonar_uatd_targets_relative.csv"), rel)

    # ===================================================================== CFAR
    crow = []
    nu_pool = {f: next((r["nu_median"] for r in bgrows if r["level"] == "pooled" and r["freq"] == f
                        and r["scene"] == "all"), np.nan) for f in freqs}
    pfa_curve = {}
    alphas = np.arange(4, 30.01, 1.0)
    for f in freqs:
        for wn in WINDOWS:
            hs = [r["hists"][wn] for r in raw if "hists" in r and r["freq"] == f]
            if not hs:
                continue
            Hh = np.sum(hs, axis=0)  # regime x rbin x dbbin
            for reg_name, regsel in [("all", [0, 1]), ("noise", [0]), ("reverb", [1])]:
                for rbi in ["all"] + list(range(len(RB_PFA) - 1)):
                    hh = Hh[regsel].sum(axis=0)
                    hh = hh.sum(axis=0) if rbi == "all" else hh[rbi]
                    n = int(hh.sum())
                    if n < 10000:
                        continue
                    tail = np.cumsum(hh[::-1])[::-1]
                    for al in alphas:
                        idx = int(np.searchsorted(DB_EDGES, al - 1e-9))  # bins with left edge >= al
                        k = int(tail[idx]) if idx < len(tail) else 0
                        lo, hi = cp_ci(k, n)
                        lin = 10 ** (al / 10)
                        crow.append(dict(kind="pfa", freq=f, window=wn, regime=reg_name,
                                         r_lo=RB_PFA[rbi] if rbi != "all" else 0,
                                         r_hi=RB_PFA[rbi + 1] if rbi != "all" else 25, alpha_db=float(al),
                                         n=n, k=k, rate=k / n, ci_lo=lo, ci_hi=hi,
                                         pfa_rayleigh=math.exp(-lin),
                                         pfa_K_nu_pooled=float(k_pfa(lin, nu_pool[f])) if np.isfinite(nu_pool[f])
                                         else np.nan))
                        if reg_name == "all" and rbi == "all":
                            pfa_curve[(f, wn, float(al))] = k / n
            # effective K shape: nu whose K-intensity tail matches the measured CFAR P_fa over 6..18 dB
            for reg_name, regsel in [("all", [0, 1]), ("noise", [0]), ("reverb", [1])]:
                hh = Hh[regsel].sum(axis=(0, 1))
                n = hh.sum()
                tail = np.cumsum(hh[::-1])[::-1]
                for a0, a1 in [(6, 12), (12, 20), (6, 18)]:
                    al_fit = np.arange(a0, a1 + 0.01, 1.0)
                    pm = np.array([tail[int(np.searchsorted(DB_EDGES, x - 1e-9))] / n for x in al_fit])
                    ok = pm * n >= 20
                    if ok.sum() < 3:
                        continue
                    obj = lambda lnu: float(((np.log10(pm[ok]) - np.log10(
                        k_pfa(10 ** (al_fit[ok] / 10), math.exp(lnu)) + 1e-300)) ** 2).mean())
                    rr = optimize.minimize_scalar(obj, bounds=(math.log(0.05), math.log(1000)), method="bounded")
                    crow.append(dict(kind="nu_eff", freq=f, window=wn, regime=reg_name, r_lo=0, r_hi=25, n=int(n),
                                     nu_eff=float(math.exp(rr.x)), rms_log10_err=float(math.sqrt(rr.fun)),
                                     alpha_fit_db=f"{a0}-{a1}"))
                # power-law tail: dB of threshold per decade of P_fa, 14..26 dB
                al_t = np.arange(14, 26.01, 1.0)
                kt = np.array([tail[int(np.searchsorted(DB_EDGES, x - 1e-9))] for x in al_t])
                ok = kt >= 20
                if ok.sum() >= 3:
                    sl = np.polyfit(al_t[ok], np.log10(kt[ok] / n), 1)[0]
                    crow.append(dict(kind="tail_slope", freq=f, window=wn, regime=reg_name, r_lo=0, r_hi=25,
                                     n=int(n), db_per_decade=float(-1 / sl), alpha_fit_db="14-26"))
            # clusters
            cl = [r["clusters"][wn] for r in raw if "clusters" in r and r["freq"] == f]
            area = np.array([c["area_m2"] for c in cl])
            for j, al in enumerate(CLUSTER_ALPHAS):
                nn = np.array([c["n"][j] for c in cl])
                crow.append(dict(kind="fa_clusters", freq=f, window=wn, regime="all", r_lo=0, r_hi=25,
                                 alpha_db=float(al), n=len(cl), clusters_per_frame_mean=float(nn.mean()),
                                 clusters_per_frame_median=float(np.median(nn)),
                                 clusters_per_100m2=float(100 * nn.sum() / area.sum()),
                                 area_m2_per_frame=float(area.mean()),
                                 res_cells_per_frame=float(np.mean([c["n_px"] for c in cl])
                                                           / (ACOUSTIC_BW[f] / (AZ_DEG / (512 if f == "720k" else 1024)))),
                                 pfa_px=pfa_curve.get((f, wn, float(al)), np.nan)))
    # operating points: alpha (1 dB grid, interpolated in log P_fa) giving measured P_fa = 1e-2, 1e-3, 1e-4
    ops = {}
    for f in freqs:
        for wn in WINDOWS:
            al = np.array([a for a in alphas if (f, wn, float(a)) in pfa_curve])
            if len(al) == 0:
                continue
            p = np.array([max(pfa_curve[(f, wn, float(a))], 1e-12) for a in al])
            for target in OPS:
                ops[(f, wn, target)] = float(np.interp(-math.log10(target), -np.log10(p), al))
    blocks = lambda sel: [f"{t['part']}/{int(t['image']) // 25}" for t in sel]
    for f in freqs:
        for wn in WINDOWS:
            for target in OPS:
                if (f, wn, target) not in ops:
                    continue
                al = ops[(f, wn, target)]
                for cls, reg, i in [(c_, g_, i_) for c_ in CLASSES + ["all"] for g_ in ("all", "noise", "reverb")
                                    for i_ in ["all"] + list(range(len(RB_PD) - 1))]:
                        sel = [t for t in targets if t["freq"] == f and (cls == "all" or t["class"] == cls)
                               and (reg == "all" or t.get("bg_regime") == reg)
                               and (i == "all" or RB_PD[i] <= t["r_center_m"] < RB_PD[i + 1])]
                        if len(sel) < 5:
                            continue
                        hits = [t[f"maxratio_db_{wn}"] > al for t in sel]
                        csel = [t for t in sel if np.isfinite(t[f"ctrl_maxratio_db_{wn}"])]
                        ch = [t[f"ctrl_maxratio_db_{wn}"] > al for t in csel]
                        k, n = int(sum(hits)), len(hits)
                        lo, hi = cp_ci(k, n)
                        blo, bhi = boot_rate_ci(hits, blocks(sel))
                        crow.append(dict(kind="pd", freq=f, window=wn, op_pfa_px=target, alpha_db=round(al, 2),
                                         cls=cls, bg_regime=reg, r_lo=RB_PD[i] if i != "all" else 0,
                                         r_hi=RB_PD[i + 1] if i != "all" else 25, n=n, k=k, rate=k / n,
                                         ci_lo=lo, ci_hi=hi, boot_lo=blo, boot_hi=bhi,
                                         n_blocks=len(set(blocks(sel))),
                                         ctrl_rate=float(np.mean(ch)) if ch else np.nan, ctrl_n=len(ch)))
            # ROC sweep, all ranges per class
            for al in alphas[2::2]:
                if (f, wn, float(al)) not in pfa_curve:
                    continue
                for cls in CLASSES + ["all"]:
                    sel = [t for t in targets if t["freq"] == f and (cls == "all" or t["class"] == cls)]
                    if len(sel) < 5:
                        continue
                    k = int(sum(t[f"maxratio_db_{wn}"] > al for t in sel))
                    lo, hi = cp_ci(k, len(sel))
                    ch = [t[f"ctrl_maxratio_db_{wn}"] > al for t in sel if np.isfinite(t[f"ctrl_maxratio_db_{wn}"])]
                    crow.append(dict(kind="roc", freq=f, window=wn, alpha_db=float(al), cls=cls, r_lo=0, r_hi=25,
                                     pfa_px=pfa_curve[(f, wn, float(al))], n=len(sel), k=k, rate=k / len(sel),
                                     ci_lo=lo, ci_hi=hi, ctrl_rate=float(np.mean(ch)) if ch else np.nan))
    write_csv(os.path.join(out_dir, "sonar_uatd_cfar.csv"), crow)
    return dict(bg=bgrows, tsum=tsum, cfar=crow, targets=targets, cells=cells, ops=ops, nu_pool=nu_pool)


def speckle_acf(data, recs, stride=40, max_lag=12):
    """Mean normalised intensity autocorrelation along beams and along range on bright background patches
    (64 rows x central half of beams, mean amplitude >= 8, boxes excluded by skipping patches that touch one)."""
    out = []
    for f in ["720k", "1200k"]:
        sub = [r for r in recs if r["freq"] == f][::stride]
        acb, acr, n = np.zeros(max_lag), np.zeros(max_lag), 0
        for rec in sub:
            a = load_img(data, rec).astype(float)
            H, W = a.shape
            bm = np.zeros((H, W), bool)
            for _, (x0, y0, x1, y1) in rec["objs"]:
                bm[max(0, y0 - 8):y1 + 9, max(0, x0 - 8):x1 + 9] = True
            for y in range(0, H - 64, 64):
                sl = (slice(y, y + 64), slice(W // 4, 3 * W // 4))
                if a[sl].mean() < 8 or bm[sl].any():
                    continue
                I = a[sl] ** 2
                if (I.mean(axis=1) <= 0).any() or (I.mean(axis=0) <= 0).any():
                    continue
                p = I / I.mean(axis=1, keepdims=True) - 1
                v = (p * p).mean()
                acb += [(p[:, :p.shape[1] - k] * p[:, k:]).mean() / v for k in range(max_lag)]
                q = I / I.mean(axis=0, keepdims=True) - 1
                v = (q * q).mean()
                acr += [(q[:q.shape[0] - k] * q[k:]).mean() / v for k in range(max_lag)]
                n += 1
        if n == 0:
            continue
        acb, acr = acb / n, acr / n
        dth = AZ_DEG / (512 if f == "720k" else 1024)
        k50 = float(np.interp(0.5, acb[::-1], np.arange(max_lag)[::-1]))  # lag where beam ACF falls to 0.5
        row = dict(level="speckle_acf", freq=f, scene="all", rbin_m="all", n_cells=n, n_images=len(sub),
                   acf_beam_half_lag_beams=round(k50, 2), acf_beam_half_lag_deg=round(k50 * dth, 3),
                   acf_beam_fwhm_deg=round(2 * k50 * dth, 3), acf_range_lag1=round(float(acr[1]), 3),
                   acf_beam=" ".join(f"{x:.3f}" for x in acb), acf_range=" ".join(f"{x:.3f}" for x in acr))
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------------------- plots
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"720k": "#257de0", "1200k": "#f47230"}
SCOL = {"c<1490": "#257de0", "c>=1490": "#f47230"}


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def plots(agg, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.titlesize": 10})

    # 1 K shape vs range
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, f in zip(axs, ["720k", "1200k"]):
        for (d0, d1), col in zip(DR_CLASSES, ["#257de0", "#f47230", "#00b894"]):
            rs = [r for r in agg["bg"] if r["level"] == "pixel_size" and r["freq"] == f and r["dr_mm_lo"] == d0
                  and r["rbin_m"] != "0-25"]
            if not rs:
                continue
            x = np.array([np.mean([float(v) for v in r["rbin_m"].split("-")]) for r in rs])
            y = np.array([r["nu_median"] for r in rs])
            ax.fill_between(x, [r["nu_q25"] for r in rs], [r["nu_q75"] for r in rs], color=col, alpha=0.12, lw=0)
            ax.plot(x, y, "-o", color=col, lw=2, ms=5, label=f"range pixel {d0}-{d1} mm (median, IQR)")
        ax.set_yscale("log")
        ax.set_title(f"{f}Hz: K shape ν of background cells vs range")
        ax.set_xlabel("range (m)")
        _style(ax)
    axs[0].set_ylabel("K shape ν (log; 1000 = Rayleigh limit or sub-Rayleigh)")
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "sonar_uatd_nu_vs_range.png"), dpi=130)
    plt.close(fig)

    # 2 measured CFAR P_fa vs threshold vs Rayleigh / K theory
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, f in zip(axs, ["720k", "1200k"]):
        for reg, ls in [("all", "-"), ("reverb", "--"), ("noise", ":")]:
            rs = [r for r in agg["cfar"] if r["kind"] == "pfa" and r["freq"] == f and r["window"] == "W_large"
                  and r["regime"] == reg and r["r_hi"] == 25 and r["r_lo"] == 0 and r["k"] > 0]
            if rs:
                ax.plot([r["alpha_db"] for r in rs], [r["rate"] for r in rs], ls, color=COL[f], lw=2,
                        label=f"measured, {reg} pixels")
        al = np.arange(4, 30.01, 0.5)
        ax.plot(al, np.exp(-10 ** (al / 10)), "-", color=INK2, lw=1.2, label="Rayleigh theory")
        nu = agg["nu_pool"][f]
        if np.isfinite(nu):
            ax.plot(al, k_pfa(10 ** (al / 10), nu), "-.", color=INK, lw=1.2,
                    label=f"K theory, cell-median ν={nu:.3g}" + (" (Rayleigh limit)" if nu >= NU_RAYLEIGH else ""))
        ne = [r for r in agg["cfar"] if r["kind"] == "nu_eff" and r["freq"] == f and r["window"] == "W_large"
              and r["regime"] == "all" and r["alpha_fit_db"] == "6-12"]
        if ne:
            ax.plot(al, k_pfa(10 ** (al / 10), ne[0]["nu_eff"]), "-", color="#00b894", lw=1.2,
                    label=f"K fitted to measured 6-12 dB, ν_eff={ne[0]['nu_eff']:.2f}")
        ax.set_yscale("log")
        ax.set_ylim(1e-8, 1)
        ax.set_xlabel("CA-CFAR threshold α (dB over training mean intensity)")
        ax.set_title(f"{f}Hz: per-pixel P_fa on background (window W_large)")
        _style(ax)
        ax.legend(frameon=False, fontsize=7)
    axs[0].set_ylabel("P_fa per pixel")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "sonar_uatd_pfa_vs_threshold.png"), dpi=130)
    plt.close(fig)

    # 3 SBR vs range per class (small multiples)
    fig, axs = plt.subplots(2, 5, figsize=(14, 5.5), sharex=True, sharey=True)
    for ax, cls in zip(axs.ravel(), CLASSES):
        for f in ["720k", "1200k"]:
            rs = [r for r in agg["tsum"] if r["cls"] == cls and r["freq"] == f]
            if rs:
                ax.errorbar([r["r_median"] for r in rs], [r["sbr_peak_db_median"] for r in rs],
                            yerr=[[r["sbr_peak_db_median"] - r["sbr_peak_db_q25"] for r in rs],
                                  [r["sbr_peak_db_q75"] - r["sbr_peak_db_median"] for r in rs]],
                            fmt="-o", color=COL[f], ms=4, lw=2, capsize=0, label=f"{f}Hz")
        ax.set_title(cls)
        _style(ax)
    for ax in axs[1]:
        ax.set_xlabel("range (m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("peak SBR (dB, median, IQR)")
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Peak echo over local background (lateral bands, same range rows) vs range", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "sonar_uatd_sbr_vs_range.png"), dpi=130)
    plt.close(fig)

    # 4 cross-range spread: -6 dB angular width vs 1/r, ball and cube
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, f in zip(axs, ["720k", "1200k"]):
        for cls, col in [("ball", "#257de0"), ("cube", "#f47230"), ("human body", "#00b894")]:
            sel = [t for t in agg["targets"] if t["freq"] == f and t["class"] == cls and "w6db_deg" in t]
            if len(sel) < 20:
                continue
            r = np.array([t["r_center_m"] for t in sel])
            w = np.array([t["w6db_deg"] for t in sel])
            edges = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25])
            xb, yb = [], []
            for i in range(len(edges) - 1):
                m = (r >= edges[i]) & (r < edges[i + 1])
                if m.sum() >= 10:
                    xb.append(np.median(r[m]))
                    yb.append(np.median(w[m]))
            ax.plot(xb, yb, "o", color=col, ms=6, label=f"{cls} (median per range bin)")
        ax.axhline(ACOUSTIC_BW[f], color=INK2, lw=1, ls="--")
        ax.text(0.98, ACOUSTIC_BW[f], f"spec {ACOUSTIC_BW[f]}° acoustic", ha="right", va="bottom", fontsize=7,
                color=INK2, transform=ax.get_yaxis_transform())
        ax.set_xlabel("range (m)")
        ax.set_ylabel("−6 dB echo width across beams (deg)")
        ax.set_title(f"{f}Hz: angular width of strongest echo vs range")
        ax.set_ylim(bottom=0)
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "sonar_uatd_crossrange.png"), dpi=130)
    plt.close(fig)

    # 5 P_d vs range at P_fa = 1e-3 (small multiples)
    fig, axs = plt.subplots(2, 5, figsize=(14, 5.5), sharex=True, sharey=True)
    for ax, cls in zip(axs.ravel(), CLASSES):
        for f in ["720k", "1200k"]:
            rs = [r for r in agg["cfar"] if r["kind"] == "pd" and r["window"] == "W_large" and r["cls"] == cls
                  and r["freq"] == f and r["op_pfa_px"] == 1e-5 and r["bg_regime"] == "all"
                  and not (r["r_lo"] == 0 and r["r_hi"] == 25)]
            if rs:
                x = [(r["r_lo"] + r["r_hi"]) / 2 for r in rs]
                y = [r["rate"] for r in rs]
                ax.errorbar(x, y, yerr=[[a - r["ci_lo"] for a, r in zip(y, rs)], [r["ci_hi"] - a for a, r in zip(y, rs)]],
                            fmt="-o", color=COL[f], ms=4, lw=2, capsize=0, label=f"{f}Hz")
                ax.plot(x, [r["ctrl_rate"] for r in rs], ":", color=COL[f], lw=1.2)
        ax.set_title(cls)
        ax.set_ylim(0, 1.05)
        _style(ax)
    for ax in axs[1]:
        ax.set_xlabel("range (m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("P_d (CP 95% CI)")
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("CA-CFAR (W_large) P_d vs range at measured per-pixel P_fa = 1e-5; dotted = empty control box",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "sonar_uatd_pd_vs_range.png"), dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".tmp/data/uatd")
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--cache", default=".tmp/w4/uatd_raw.pkl")
    ap.add_argument("--bg-stride", type=int, default=8)
    ap.add_argument("--img-stride", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.cache), exist_ok=True)
    if a.aggregate_only:
        raw = pickle.load(open(a.cache, "rb"))
    else:
        recs = build_index(a.data)
        recs = recs[::a.img_stride]
        if a.limit:
            recs = recs[:a.limit]
        jobs = [(a.data, r, i % a.bg_stride == 0) for i, r in enumerate(recs)]
        raw = []
        hsum = {}
        t0 = time.time()

        def keep(res):  # sum CFAR histograms on the fly to bound memory
            h = res.pop("hists", None)
            if h is not None:
                acc = hsum.setdefault(res["freq"], {k: np.zeros_like(v) for k, v in h.items()})
                for k, v in h.items():
                    acc[k] += v
            raw.append(res)
        if a.workers > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(a.workers, maxtasksperchild=200) as pool:
                for i, res in enumerate(pool.imap(process, jobs, chunksize=4)):
                    keep(res)
                    if i % 200 == 0:
                        print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        else:
            for i, j in enumerate(jobs):
                keep(process(j))
                if i % 50 == 0:
                    print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        for f, h in hsum.items():
            raw.append(dict(freq=f, targets=[], hists=h))
        pickle.dump(raw, open(a.cache, "wb"))
    agg = aggregate(raw, a.out)
    acf_rows = speckle_acf(a.data, build_index(a.data))
    bg_path = os.path.join(a.out, "sonar_uatd_background.csv")
    write_csv(bg_path, agg["bg"] + acf_rows)
    plots(agg, a.out)
    print("ops (alpha dB for measured P_fa):", {k: round(v, 2) for k, v in agg["ops"].items()})


if __name__ == "__main__":
    main()
