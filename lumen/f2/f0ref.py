"""F0 quantities on the F2 geometry, and the shared camera/noise model applied to both tiers.

Convention bridge. F0 counts the forward-scattered (blurred) target light that lands on the target's own pixels
("glow") as background; a render cannot separate it from the target signal. So for tier comparison both tiers use
the image convention: signal = all target-borne light on the target pixels (F0: N_sig + glow; F2: L1 - L0), veil =
light scattered by the medium in front of the target (F0: B - glow; F2: L0). `native=True` keeps F0's own split
(what env/planners use).
"""
from __future__ import annotations

import math

import numpy as np

from ..photometry import f0 as ph


def medium_vec(m: dict, forward: bool = True) -> np.ndarray:
    return ph.medium_vec(m["sigma"], m.get("omega", 0.9), m.get("g", 0.9), forward=forward,
                         back_lobe=m.get("back_lobe"))


def f0_radiance(geom: dict, m: dict | None, camp: np.ndarray, *, forward: bool = True, n_quad: int = 16,
                c_inc_mode: str = "one") -> dict:
    """F0 radiances (cd/m^2) on geom: L_sig (target-borne light on target pixels, image convention), L_veil,
    L_glow, L_direct (unscattered target radiance e^{-sigma r}). c_inc_mode: 'one' (F0 default, facet faces the
    light) or 'camera' (camera-facing panel: per-light cosine)."""
    r = float(geom["r"])
    k = float(camp[ph.CK])
    med = medium_vec(m, forward) if m is not None else ph.medium_vec(0.0)
    npx = (float(geom["size"]) * camp[ph.CFPX] / max(r, 0.1)) ** 2
    fill = min(npx, 1.0)
    nsig = b = 0.0
    for L in geom["lights"]:
        lig = ph.make_lights(L["x"], L["y"], L["aim"], L["theta"], L["flux"])
        cinc = 1.0
        if c_inc_mode == "camera":
            d = np.array([L["x"] - r, L["y"]])
            cinc = max(0.0, -d[0] / np.linalg.norm(d))
        tgt = ph.target_params(geom["rho"], geom.get("retro_gain", 0.0),
                               math.radians(geom.get("retro_cone_deg", 1.0)), geom["size"], cinc)
        out = ph.camera_pd((0.0, 0.0), np.array([[r, 0.0]]), lig, med, camp, tgt, n_quad=n_quad, pd_floor=0.0,
                           force_b=True)
        nsig += float(out.n_sig[0])
        b += float(out.b[0])
    s, cq, phi2 = float(med[0]), float(med[3]), float(med[4])
    gfrac = float(ph._glow_frac_np(np.array([r]), float(geom["size"]), s, cq, phi2)[0])
    glow = nsig * gfrac / math.exp(-s * r) if nsig > 0 else 0.0
    return {"L_sig": (nsig + glow) / (k * fill), "L_veil": (b - glow) / k, "L_glow": glow / (k * fill),
            "L_direct": nsig / (k * fill), "N_sig_native": nsig, "B_native": b}


def detect(n_sig: float, b: float, camp: np.ndarray, npx: float) -> dict:
    """F0 camera model on per-pixel signal/background electrons: SNR, contrast C, P_d."""
    amb = float(camp[ph.CAMB])
    noise0 = amb + float(camp[ph.CREAD]) ** 2
    neff = min(max(npx, 1.0), float(camp[ph.CNCAP]))
    den = math.sqrt(max(n_sig + b + noise0, 1e-300))
    snr = n_sig / den * math.sqrt(neff)
    tot = n_sig + b + amb
    c = n_sig / tot if tot > 0 else 0.0
    pd = float(ph._pd_from_snr_np(np.array([snr]), np.array([npx]), camp[ph.CTH], camp[ph.CS], camp[ph.CN50])[0])
    if camp[ph.CCTH] > 0:
        z0 = ph._ncdf_np(-camp[ph.CCTH] / camp[ph.CCS])
        pd *= max(float((ph._ncdf_np((c - camp[ph.CCTH]) / camp[ph.CCS]) - z0) / (1 - z0)), 0.0)
    return {"snr": snr, "contrast": c, "pd": pd}


def electrons(L_sig: float, L_veil: float, geom: dict, camp: np.ndarray, power_scale: float = 1.0):
    """(N_sig, B, N_px) electrons per pixel from radiances; power_scale multiplies all lights' flux (radiance is
    linear in flux)."""
    r = float(geom["r"])
    npx = (float(geom["size"]) * camp[ph.CFPX] / max(r, 0.1)) ** 2
    k = float(camp[ph.CK])
    return k * min(npx, 1.0) * L_sig * power_scale, k * L_veil * power_scale, npx
