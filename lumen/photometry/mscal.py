"""MSCAL: opt-in multiple-scattering (MS) correction of F0 camera photometry, calibrated on GATE-F2 renders.

F0 is single scattering + a forward-scatter (beam-spread / glow) approximation. GATE-F2 (Mitsuba volpath, full
multiple scattering) showed (a) target signal low in F0 by 1.1-3x, growing with optical depth (diffuse light reaching
the target), and (b) veil (backscatter in front of the target) of laterally separated lights low in F0 by up to
1.2-1.5x (multiply-scattered halo that does not fall off with separation as fast as the single-scatter veil), so F0
overstates separation gains. MSCAL multiplies, per light l,
  target irradiance  E_l  by f_s = exp(a . phi_s),  phi_s = [1, tc, tl, u, u^2, tc u, tc u^2]
  veil (backscatter) B_l  by f_v = exp(c . phi_v),  phi_v = [1, tp, tp^2, tp tc, tc, fp, fp tc, u]
  tc = sigma r_cam (camera-target optical depth), tl = sigma r_light (light-target), tp = sigma d_perp (light's
  distance from the camera ray), fp = clip(t_foot / r_cam, 0, 1) (where along the ray the light's foot point is),
  u = ln(theta / 20 deg) (beam half-angle); every input clamped to the fitted range (no extrapolation in shape).
Because E_l scales the target radiance, F0's glow (blurred target light, counted as background natively) scales
with it, so the image-convention signal N_sig + glow scales by f_s exactly (the quantity fitted on F2 rows).
Coefficients are fitted per GATE-F2 band by least squares on log(F2/F0) radiance ratios (fit half of the scenes,
pre-declared split: scene index even = fit, odd = validate). Water bands without F2 rows interpolate log f linearly
in single-scattering albedo omega between the fitted water bands (held at the end bands beyond them: moderate is
interpolated clear-turbid; very_turbid / harbour use murky's coefficients until F2 renders exist - MSCAL plan).

Opt-in only: f0.medium_vec(..., ms=block) / f0.medium_vec_for(m, ms_correction=True) / f0.set_ms_correction(True)
(process-wide default for Env, which builds its medium with medium_vec_for). Default OFF: the medium vector and every
kernel result are bit-identical to the uncorrected F0. 2-D camera kernels only (camera_pd / camera_fov_pd /
objects_pd / _pd_one*); the 3-D (altitude) kernels ignore the block.

  python -m lumen.photometry.mscal fit F2DIR [F2DIR ...] --out lumen/photometry/ms_calib.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

TH_REF = math.radians(20.0)
SIG_FEATS = ("1", "tc", "tl", "u", "u2", "tc_u", "tc_u2")
VEIL_FEATS = ("1", "tp", "tp2", "tp_tc", "tc", "fp", "fp_tc", "u")
NS, NV = len(SIG_FEATS), len(VEIL_FEATS)
# layout of the medium vector tail (after the 7-vector sigma, omega, g, c_q, phi2, beta, g2)
MS_FLAG = 7
MS_S0 = 8
MS_V0 = MS_S0 + NS
MS_TCMAX = MS_V0 + NV
MS_TLMAX = MS_TCMAX + 1
MS_TPMAX = MS_TCMAX + 2
MS_UMIN = MS_TCMAX + 3
MS_UMAX = MS_TCMAX + 4
MS_LEN = MS_UMAX + 1
F_MIN, F_MAX = 0.2, 10.0          # safety clamp on each factor

CALIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ms_calib.json")
SPLIT_RULE = "fit: GATE-F2 scene index (id suffix) even; validate: odd (declared before fitting, 2026-12-02)"


# ---------------------------------------------------------------- features (numpy; the kernel mirrors these)
def sig_features(tc, tl, th, lim):
    tc = np.minimum(np.asarray(tc, float), lim["tc_max"])
    tl = np.minimum(np.asarray(tl, float), lim["tl_max"])
    u = np.clip(np.log(np.asarray(th, float) / TH_REF), lim["u_min"], lim["u_max"])
    one = np.ones_like(tc + tl + u)
    return np.stack([one, tc * one, tl * one, u * one, u * u * one, tc * u, tc * u * u], axis=-1)


def veil_features(tc, tp, fp, th, lim):
    tc = np.minimum(np.asarray(tc, float), lim["tc_max"])
    tp = np.minimum(np.asarray(tp, float), lim["tp_max"])
    fp = np.clip(np.asarray(fp, float), 0.0, 1.0)
    u = np.clip(np.log(np.asarray(th, float) / TH_REF), lim["u_min"], lim["u_max"])
    one = np.ones_like(tc + tp + fp + u)
    return np.stack([one, tp * one, tp * tp * one, tp * tc, tc * one, fp * one, fp * tc, u * one], axis=-1)


def row_geometry(row: dict, sigma: float) -> dict:
    """Per-light optical geometry of a GATE-F2 row (camera at origin looking along +x, target at (r, 0))."""
    r = float(row["r"])
    out = []
    for L in row["geom"]["lights"]:
        rl = max(math.hypot(r - L["x"], L["y"]), 0.1)
        out.append({"tc": sigma * max(r, 0.1), "tl": sigma * rl, "tp": sigma * abs(L["y"]),
                    "fp": min(max(L["x"] / max(r, 0.1), 0.0), 1.0), "th": L["theta"]})
    return out


def factors(block, tc, tl, tp, fp, th):
    """(f_s, f_v) from an MS block (as stored in the medium vector, starting at MS_FLAG) - numpy mirror of the
    kernel; used by tests and the calibration report."""
    b = np.asarray(block, float)
    off = MS_FLAG
    lim = {"tc_max": b[MS_TCMAX - off], "tl_max": b[MS_TLMAX - off], "tp_max": b[MS_TPMAX - off],
           "u_min": b[MS_UMIN - off], "u_max": b[MS_UMAX - off]}
    a = b[MS_S0 - off:MS_S0 - off + NS]
    c = b[MS_V0 - off:MS_V0 - off + NV]
    fs = np.clip(np.exp(sig_features(tc, tl, th, lim) @ a), F_MIN, F_MAX)
    fv = np.clip(np.exp(veil_features(tc, tp, fp, th, lim) @ c), F_MIN, F_MAX)
    return fs, fv


# ---------------------------------------------------------------- calibration table and band lookup
_TABLE = None


def load_table(path: str = CALIB_PATH) -> dict:
    global _TABLE
    if _TABLE is None or path != CALIB_PATH:
        with open(path) as fh:
            t = json.load(fh)
        if path != CALIB_PATH:
            return t
        _TABLE = t
    return _TABLE


def _block(entry: dict) -> np.ndarray:
    lim = entry["limits"]
    return np.array([1.0] + list(entry["sig_coef"]) + list(entry["veil_coef"]) +
                    [lim["tc_max"], lim["tl_max"], lim["tp_max"], lim["u_min"], lim["u_max"]], dtype=np.float64)


def _same(m: dict, e: dict) -> bool:
    bl_m = m.get("back_lobe") or None
    bl_e = e.get("back_lobe") or None
    if (bl_m is None) != (bl_e is None):
        return False
    if bl_m is not None and not np.allclose(bl_m, bl_e, rtol=1e-6):
        return False
    return all(abs(float(m.get(k, 0.9)) - float(e[k])) <= 1e-6 * max(1.0, abs(float(e[k])))
               for k in ("sigma", "omega", "g"))


def ms_block_for(m: dict, table: dict | None = None):
    """MS block (np.ndarray, length MS_LEN - MS_FLAG) for a medium dict, or None (no calibration: sigma = 0 or a
    medium family without F2 rows). Exact match on (sigma, omega, g, back_lobe) to a fitted band first; else
    water-like media (no back lobe, g within .02 of the water bands' g) interpolate log f linearly in omega between
    the fitted water bands, held constant beyond them."""
    t = table or load_table()
    if float(m.get("sigma", 0.0)) <= 0.0:
        return None
    bands = t["bands"]
    for e in bands.values():
        if _same(m, e["medium"]):
            return _block(e)
    if m.get("back_lobe"):
        return None
    water = sorted((e for e in bands.values() if e["medium"].get("back_lobe") is None and
                    abs(float(e["medium"]["g"]) - float(m.get("g", 0.9))) <= 0.02 and e.get("family") == "water"),
                   key=lambda e: e["medium"]["omega"])
    if not water:
        return None
    w = float(m.get("omega", 0.9))
    oms = [e["medium"]["omega"] for e in water]
    if w <= oms[0]:
        return _block(water[0])
    if w >= oms[-1]:
        return _block(water[-1])
    k = int(np.searchsorted(oms, w)) - 1
    f = (w - oms[k]) / (oms[k + 1] - oms[k])
    return (1.0 - f) * _block(water[k]) + f * _block(water[k + 1])


# ---------------------------------------------------------------- fitting / validation on GATE-F2 rows
def _band_sigma(band):
    from ..f2.cells import band_inputs
    return float(band_inputs(band)[0]["sigma"])


def _is_fit(row) -> bool:
    return int(row["id"][-3:]) % 2 == 0


def design(rows, band, lim=None):
    sig = _band_sigma(band)
    G = [row_geometry(r, sig)[0] for r in rows]          # GATE rows carry one light each
    arr = {k: np.array([g[k] for g in G]) for k in ("tc", "tl", "tp", "fp", "th")}
    if lim is None:
        lim = {"tc_max": float(arr["tc"].max()), "tl_max": float(arr["tl"].max()), "tp_max": float(arr["tp"].max()),
               "u_min": float(np.log(arr["th"].min() / TH_REF)), "u_max": float(np.log(arr["th"].max() / TH_REF))}
    Xs = sig_features(arr["tc"], arr["tl"], arr["th"], lim)
    Xv = veil_features(arr["tc"], arr["tp"], arr["fp"], arr["th"], lim)
    ys = np.log([r["f2"]["L_sig"] / r["f0"]["L_sig"] for r in rows])
    yv = np.log([r["f2"]["L_veil"] / r["f0"]["L_veil"] for r in rows])
    return Xs, Xv, ys, yv, lim


def fit(rows: list, ridge: float = 1e-3) -> dict:
    """Fit per-band coefficients on the fit half (main scenes, all configs; rows with non-positive radiance
    dropped). Small ridge (relative to the feature scale) keeps the poorly-determined quadratic terms tame."""
    from ..f2.cells import BANDS, band_inputs
    out = {"split": SPLIT_RULE, "features": {"sig": SIG_FEATS, "veil": VEIL_FEATS}, "th_ref_deg": 20.0,
           "source": "GATE-F2 full set (~/.cache/lumen-runs/f2merged), F2 = Mitsuba volpath max_depth 128",
           "bands": {}}
    for band in BANDS:
        R = [r for r in rows if r["band"] == band and r["kind"] == "main" and _is_fit(r)
             and r["f2"]["L_sig"] > 0 and r["f0"]["L_sig"] > 0 and r["f2"]["L_veil"] > 0 and r["f0"]["L_veil"] > 0]
        if not R:
            continue
        Xs, Xv, ys, yv, lim = design(R, band)

        def ls(X, y):
            A = X.T @ X + ridge * len(y) * np.diag([0.0] + [1.0] * (X.shape[1] - 1))
            return np.linalg.solve(A, X.T @ y)
        a, c = ls(Xs, ys), ls(Xv, yv)
        m = dict(band_inputs(band)[0])
        med = {k: m.get(k) for k in ("sigma", "omega", "g", "back_lobe")}
        out["bands"][band] = {"family": band.split("_")[0] if band.startswith("water") else "air",
                              "medium": med, "sig_coef": a.tolist(), "veil_coef": c.tolist(), "limits": lim,
                              "n_fit_rows": len(R),
                              "fit_rmse_log": {"sig": float(np.sqrt(np.mean((ys - Xs @ a) ** 2))),
                                               "veil": float(np.sqrt(np.mean((yv - Xv @ c) ** 2)))}}
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="lumen.photometry.mscal")
    ap.add_argument("cmd", choices=["fit"])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=CALIB_PATH)
    a = ap.parse_args(argv)
    from ..f2.metrics import load_rows
    res = fit(load_rows(a.dirs))
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    for b, e in res["bands"].items():
        print(b, e["n_fit_rows"], {k: round(v, 3) for k, v in e["fit_rmse_log"].items()})


if __name__ == "__main__":
    main(sys.argv[1:])
