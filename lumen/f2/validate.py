"""Checks of the Mitsuba setup itself (no F0 approximations involved):
  inverse_square: sigma = 0, target radiance = rho/pi I0 f(psi/theta)/d^2 (beam profile + 1/r^2 + units);
  beer_lambert:   pure absorber (omega = 0), extra factor e^{-sigma (d_light + r)};
  single_scatter: volpath max_depth = 2 vs F0 forward=False (exact single-scatter quadrature, n_quad 128) for veil
                  and direct signal, HG and two-term HG phase.
Each returns a list of (case, ratio F2/expected, rse)."""
from __future__ import annotations

import math

from . import f0ref, render
from . import scene as sc


def _light(y, r, th, off=0.0, flux=1000.0):
    return {"x": 0.0, "y": y, "aim": math.atan2(-y, r) + off * th, "theta": th, "flux": flux}


def inverse_square(cases=((1.0, 0.0), (3.0, 1.0), (10.0, 2.0)), theta_deg=20.0):
    th = math.radians(theta_deg)
    out = []
    for r, off in cases:
        L = _light(0.3, r, th, off)
        g = {"r": r, "size": 1.0, "rho": 0.5, "lights": [L]}
        q = render.render_config(g, None, spp=8, min_passes=2, max_passes=2)
        exp = 0.5 / math.pi * L["flux"] / sc.beam_omega(th) * math.exp(-sc.LN2 * off ** 2) / (r * r + 0.09)
        out.append((f"r{r}_off{off}", q["L_sig"] / exp, q["rse_sig"]))
    return out


def beer_lambert(sigma=0.5, cases=(1.0, 2.0), theta_deg=20.0, passes=16):
    th = math.radians(theta_deg)
    out = []
    for r in cases:
        L = _light(0.5, r, th)
        g = {"r": r, "size": 1.0, "rho": 0.5, "lights": [L]}
        q = render.render_config(g, {"sigma": sigma, "omega": 0.0, "g": 0.9}, spp=32, min_passes=passes,
                                 max_passes=passes)
        d = math.hypot(r, 0.5)
        exp = 0.5 / math.pi * L["flux"] / sc.beam_omega(th) / d ** 2 * math.exp(-sigma * (d + r))
        out.append((f"r{r}", q["L_sig"] / exp, q["rse_sig"]))
    return out


def single_scatter(camp, media=None, theta_deg=20.0, rel_tol=0.01):
    th = math.radians(theta_deg)
    media = media or [{"sigma": 0.8, "omega": 0.72, "g": 0.92},
                      {"sigma": 0.196, "omega": 0.999, "g": 0.85, "back_lobe": [0.014, 0.68]}]
    out = []
    for m in media:
        for tau, y in ((1.0, 0.25), (2.5, 1.0)):
            r = tau / m["sigma"]
            g = {"r": r, "size": 1.0, "rho": 0.15, "lights": [_light(y, r, th)]}
            q = render.render_config(g, m, max_depth=2, spp=64, rel_tol=rel_tol, max_passes=64)
            f = f0ref.f0_radiance(g, m, camp, forward=False, n_quad=128)
            out.append((f"s{m['sigma']}_tau{tau}_veil", q["L_veil"] / f["L_veil"], q["rse_veil"]))
            out.append((f"s{m['sigma']}_tau{tau}_sig", q["L_sig"] / f["L_sig"], q["rse_sig"]))
    return out
