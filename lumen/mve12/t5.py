"""Generalised T5 prediction (single-scatter, no forward scatter): detection range of one camera + one light as a
function of the light position class, used as the stated model that MVE-1's F0 numbers are compared against.

Detection is declared where all three half-point thresholds hold (each factor of F0's P_d is ~0.5 there):
  pixels    N_px = (a f / R)^2 >= n50                        -> R_pix = a f / sqrt(n50)
  photons   SNR = S sqrt(n_eff) / sqrt(S + B + read^2) >= SNR_th
  contrast  C = S / (S + B) >= C_L
with I0 = Phi / Omega(theta), fill = min(1, N_px), n_eff = min(max(N_px, 1), N_cap), p = phase function.

(1) Light at lateral offset s from the camera, aimed at the target (s0 arm; boom with s = s_max):
      S = k rho I0 Phi_L e^{-2 sigma R} fill / (pi R^2)
      B = k sigma w0 p(pi) I0 J,  J = (theta/s) int_{u_R}^inf exp(-ln2 u^2 - 2 sigma s/(theta u)) du,
          u_R = s/(theta R)   (camera ray enters the beam at t ~ s/theta; the near-camera 1/r_l^2 peak is cut at
          the offset s, which is why any s > 0 removes the singular co-located veil, K9)
    Contrast-limited range solves  e^{-2 sigma R} / R^2 = kappa pi sigma w0 p(pi) J / rho,  kappa = C_L/(1-C_L):
    Phi cancels (power invariance of the optimum separation, K11) and R grows ~ ln(s)/(2 sigma + 2/R) with s.
(2) Separated light at distance d from the target, at angle alpha (target-centred) from the camera direction:
      S = k rho I0 Phi_L(alpha) e^{-sigma (d + R)} fill / (pi d^2)
      B = k sigma w0 p(pi - alpha) I0 e^{-sigma (d + R)} / d^2 * 1.064 d theta / sin(alpha)
    (the beam crosses the camera ray only near the target, over a length 1.064 d theta / sin alpha), so
      S / B = rho Phi_L(alpha) sin(alpha) fill / (1.064 pi sigma w0 p(pi - alpha) theta d)
    is independent of R: the veil no longer grows with camera range. free_far (d = R): contrast-limited range
    R_C = rho Phi_L sin(alpha) / (1.064 pi kappa sigma w0 p(pi - alpha) theta) ~ 1/(sigma w0), not ~ ln(.)/sigma.
    free (d = d_min = max(r_body, w / tan theta)): the camera range is set by photons and pixels only,
      R_free = min(R_pix, R_snr) with S(R) ~ e^{-sigma R} (one-way), i.e. ~ ln(k rho E_patch n_cap / SNR_th^2)/sigma.
Prediction for H1: gain G_arm = R_arm / R_s0; the H1 boundary is the sigma where G = 1.2.
Forward scatter (beam spread, target glow) is omitted on purpose: it is the difference between this model and F0.
"""
from __future__ import annotations

import math

import numpy as np

from lumen.photometry.f0 import omega_cached
from .common import Ctx, lambert_sphere_phase

C_OVERLAP = 0.5 * math.sqrt(math.pi / math.log(2.0))    # int_0^inf exp(-ln2 u^2) du = 1.0645


def phase(cosg, g, beta=0.0, g2=0.0):
    def hg(c, gg):
        d = 1.0 + gg * gg - 2.0 * gg * c
        return (1.0 - gg * gg) / (4.0 * math.pi * d * np.sqrt(d))
    p = hg(cosg, g)
    return (1.0 - beta) * p + beta * hg(cosg, -g2) if beta > 0 else p


def _params(ctx: Ctx):
    sigma, omega, g = ctx.med[0], ctx.med[1], ctx.med[2]
    beta, g2 = (ctx.med[5], ctx.med[6]) if ctx.med.size >= 7 else (0.0, 0.0)
    k, read, snr_th, ncap, cth = ctx.camp[0], ctx.camp[1], ctx.camp[4], ctx.camp[7], ctx.camp[8]
    return sigma, omega, g, beta, g2, k, read, snr_th, ncap, cth, ctx.tgt[0]


def _detect(ctx, R, S, B):
    """Boolean threshold test at ranges R for signal S and background B arrays."""
    sigma, omega, g, beta, g2, k, read, snr_th, ncap, cth, rho = _params(ctx)
    npx = (ctx.size * ctx.f_px / R) ** 2
    neff = np.minimum(np.maximum(npx, 1.0), ncap)
    snr = S * np.sqrt(neff) / np.sqrt(S + B + read ** 2)
    C = S / np.maximum(S + B, 1e-300)
    ok = (npx >= ctx.n50) & (snr >= snr_th)
    if cth > 0:
        ok &= C >= cth
    return ok


def _last_true(R, ok):
    idx = np.nonzero(ok)[0]
    return float(R[idx[-1]]) if idx.size else 0.0


def _J(s, theta, sigma, R):
    u_R = s / (theta * R)
    u = np.geomspace(max(u_R, 1e-4), max(u_R, 1e-4) * 1e4 + 50.0, 4000)
    f = np.exp(-math.log(2.0) * u * u - 2.0 * sigma * s / (theta * u))
    return theta / s * np.trapezoid(f, u)


def range_lateral(ctx: Ctx, s: float, Rs=None) -> float:
    sigma, omega, g, beta, g2, k, read, snr_th, ncap, cth, rho = _params(ctx)
    Rs = np.geomspace(0.1, 1.05 * ctx.r_pix, 600) if Rs is None else Rs
    best = 0.0
    for th in ctx.thetas:
        i0 = ctx.flux / omega_cached(th)
        allowed = Rs * math.tan(th) >= ctx.w - 1e-9
        alpha = np.arctan2(s, Rs)
        fill = np.minimum(1.0, (ctx.size * ctx.f_px / Rs) ** 2)
        S = k * rho * i0 * lambert_sphere_phase(alpha) * np.exp(-2 * sigma * Rs) * fill / (math.pi * Rs ** 2)
        if sigma > 0 and omega > 0:
            J = np.array([_J(s, th, sigma, R) for R in Rs])
            B = k * sigma * omega * phase(-1.0, g, beta, g2) * i0 * J
        else:
            B = np.zeros_like(Rs)
        best = max(best, _last_true(Rs, _detect(ctx, Rs, S, B) & allowed))
    return best


def range_separated(ctx: Ctx, mode: str, Rs=None, alphas_deg=None) -> float:
    """mode 'far' (d = R) or 'near' (d = max(r_body, w / tan theta))."""
    sigma, omega, g, beta, g2, k, read, snr_th, ncap, cth, rho = _params(ctx)
    Rs = np.geomspace(0.1, 1.05 * ctx.r_pix, 600) if Rs is None else Rs
    alphas = np.radians(np.arange(5.0, 176.0, 5.0) if alphas_deg is None else alphas_deg)
    best = 0.0
    for th in ctx.thetas:
        i0 = ctx.flux / omega_cached(th)
        for a in alphas:
            if math.sin(a) < C_OVERLAP * th:      # beam runs along the camera ray: lateral formula applies
                continue
            if mode == "far":
                d = Rs
                allowed = Rs * math.tan(th) >= ctx.w - 1e-9
            else:
                d = np.full_like(Rs, max(ctx.r_body, ctx.w / math.tan(th)))
                allowed = np.ones_like(Rs, bool)
            fill = np.minimum(1.0, (ctx.size * ctx.f_px / Rs) ** 2)
            att = np.exp(-sigma * (d + Rs))
            S = k * rho * i0 * lambert_sphere_phase(a) * att * fill / (math.pi * d ** 2)
            B = (k * sigma * omega * phase(math.cos(math.pi - a), g, beta, g2) * i0 * att / d ** 2
                 * C_OVERLAP * d * th / math.sin(a)) if sigma > 0 else np.zeros_like(Rs)
            best = max(best, _last_true(Rs, _detect(ctx, Rs, S, B) & allowed))
    return best


def predict(ctx: Ctx) -> dict:
    """Predicted r50 per arm and gains over s0 (generalised T5)."""
    r_s0 = range_lateral(ctx, ctx.s0)
    r_boom = max(r_s0, range_lateral(ctx, ctx.s_max))
    r_far = max(r_s0, range_separated(ctx, "far"))
    r_free = max(r_far, r_boom, range_separated(ctx, "near"))
    out = dict(s0=r_s0, boom=r_boom, free_far=r_far, free=r_free)
    for a in ("boom", "free_far", "free"):
        out[f"G_{a}"] = out[a] / r_s0 if r_s0 > 0 else float("nan")
    return out
