"""Adaptive rendering of one lighting configuration -> target / veil radiances (cd/m^2).

Two renders with identical seeds per pass: the target with its reflectance (L1) and with a black target (L0). The
veil segments in front of the target are then sample-identical, so dL = L1 - L0 (target-borne light on the target
pixels) has only the noise of the target-reflected paths. Passes of `spp` samples are added (seed = pass index)
until the standard error of the target-centre mean of dL and of L0 is below `rel_tol` (or `max_passes`).
"""
from __future__ import annotations

import time

import numpy as np

from . import scene as sc


def _render(mi, scene, spp, seed):
    img = mi.render(scene, spp=int(spp), seed=int(seed))
    return np.asarray(img, dtype=np.float64).reshape(img.shape[0], img.shape[1], -1)[..., 0]


def render_config(geom: dict, medium: dict | None, *, film: int = 16, max_depth: int = 128, spp: int = 32,
                  rel_tol: float = 0.03, min_passes: int = 4, max_passes: int = 512, box_tau: float = 8.0,
                  time_cap_s: float = 120.0) -> dict:
    """Render one configuration. Returns dict with L_sig (target-centre mean of L1 - L0), L_veil (target-centre
    mean of L0 = veil in front of the target, F0's B / k_cam), L_tot (mean of L1), relative standard errors, spp,
    seconds. The film covers only a small patch at the target centre (scene.crop_width)."""
    mi = sc.mi_init()
    t0 = time.time()
    s1 = mi.load_dict(sc.build_scene(geom, medium, film=film, max_depth=max_depth, box_tau=box_tau))
    s0 = mi.load_dict(sc.build_scene(geom, medium, film=film, max_depth=max_depth, box_tau=box_tau, rho=0.0))
    sig, veil, tot = [], [], []
    k = 0
    rs_sig = rs_veil = np.inf
    while k < max_passes:
        a = _render(mi, s1, spp, k)
        b = _render(mi, s0, spp, k)
        sig.append(float((a - b).mean()))
        veil.append(float(b.mean()))
        tot.append(float(a.mean()))
        k += 1
        if k >= min_passes:
            def rse(x):
                x = np.asarray(x)
                m = x.mean()
                return float(x.std(ddof=1) / np.sqrt(len(x)) / abs(m)) if m != 0 else (0.0 if x.std() == 0
                                                                                      else np.inf)
            rs_sig, rs_veil = rse(sig), rse(veil)
            ok_veil = rs_veil < rel_tol or np.mean(veil) == 0.0
            if rs_sig < rel_tol and ok_veil:
                break
            if time.time() - t0 > time_cap_s:
                break
    del s0, s1
    return {"L_sig": float(np.mean(sig)), "L_veil": float(np.mean(veil)), "L_tot": float(np.mean(tot)),
            "rse_sig": float(rs_sig), "rse_veil": float(rs_veil),
            "spp": int(k * spp), "sec": float(time.time() - t0)}
