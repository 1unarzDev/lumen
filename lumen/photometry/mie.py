"""Lorenz-Mie scattering for homogeneous spheres (Bohren & Huffman 1983, BHMIE) and polydisperse averages.

Used offline by AIRCAL-F0 to derive two medium quantities from first principles instead of assuming them:
  * the LWIR/visible extinction ratio of fog for a stated droplet-size distribution (water optical constants of
    Hale & Querry 1973), and
  * the near-180 deg backscatter of fog droplets relative to the Henyey-Greenstein phase function the F0 kernel
    uses (the Mie glory the HG form misses).
Not used in the simulation hot path.
"""
from __future__ import annotations

import math

import numpy as np

# Water complex refractive index (Hale & Querry 1973, Appl. Opt. 12:555, 25 C).
WATER_M = {0.55: complex(1.333, 1.96e-9), 10.0: complex(1.218, 0.0508), 11.0: complex(1.153, 0.0968),
           9.0: complex(1.262, 0.0399), 12.0: complex(1.111, 0.199)}


def bhmie(x: float, m: complex, mu: np.ndarray):
    """Single sphere, size parameter x = 2 pi r / lambda, relative index m, cos(theta) array mu.
    Returns (Q_ext, Q_sca, S1(mu), S2(mu))."""
    mu = np.asarray(mu, float)
    nstop = int(x + 4.05 * x ** (1.0 / 3.0) + 2.0)
    y = m * x
    nmx = int(max(nstop, abs(y)) + 15)
    d = np.zeros(nmx + 1, complex)
    for n in range(nmx, 0, -1):                       # logarithmic derivative, downward recurrence
        d[n - 1] = n / y - 1.0 / (d[n] + n / y)
    psi0, psi1 = math.cos(x), math.sin(x)
    chi0, chi1 = -math.sin(x), math.cos(x)
    xi1 = complex(psi1, -chi1)
    pi0 = np.zeros_like(mu)
    pi1 = np.ones_like(mu)
    s1 = np.zeros_like(mu, dtype=complex)
    s2 = np.zeros_like(mu, dtype=complex)
    qsca = 0.0
    qext = 0.0
    for n in range(1, nstop + 1):
        fn = (2.0 * n + 1.0) / (n * (n + 1.0))
        psi = (2.0 * n - 1.0) * psi1 / x - psi0
        chi = (2.0 * n - 1.0) * chi1 / x - chi0
        xi = complex(psi, -chi)
        an = ((d[n] / m + n / x) * psi - psi1) / ((d[n] / m + n / x) * xi - xi1)
        bn = ((d[n] * m + n / x) * psi - psi1) / ((d[n] * m + n / x) * xi - xi1)
        qsca += (2.0 * n + 1.0) * (abs(an) ** 2 + abs(bn) ** 2)
        qext += (2.0 * n + 1.0) * (an.real + bn.real)
        pin = pi1
        tau = n * mu * pin - (n + 1.0) * pi0
        s1 += fn * (an * pin + bn * tau)
        s2 += fn * (an * tau + bn * pin)
        psi0, psi1 = psi1, psi
        chi0, chi1 = chi1, chi
        xi1 = complex(psi1, -chi1)
        pi1 = ((2.0 * n + 1.0) * mu * pin - (n + 1.0) * pi0) / n
        pi0 = pin
    return 2.0 * qext / x ** 2, 2.0 * qsca / x ** 2, s1, s2


def gamma_radii(r_mode_um: float, alpha: float = 6.0, n: int = 160, r_max_factor: float = 6.0):
    """Modified-gamma droplet number distribution n(r) ~ r^alpha exp(-alpha r / r_mode) (Deirmendjian), grid + weights."""
    r = np.linspace(r_mode_um / 40.0, r_mode_um * r_max_factor, n)
    w = r ** alpha * np.exp(-alpha * r / r_mode_um)
    return r, w / w.sum()


def poly_optics(r_um: np.ndarray, w: np.ndarray, lam_um: float, m: complex, theta_deg=None):
    """Number-weighted polydisperse optics: (sigma_ext per particle [um^2], omega, g, phase p(theta) normalised to
    integrate to 1 over 4 pi sr) at angles theta_deg (default 0..180 step 0.25)."""
    th = np.arange(0.0, 180.0001, 0.25) if theta_deg is None else np.asarray(theta_deg, float)
    mu = np.cos(np.radians(th))
    cext = csca = 0.0
    s11 = np.zeros_like(mu)
    for r, wi in zip(r_um, w):
        x = 2.0 * math.pi * r / lam_um
        qe, qs, s1, s2 = bhmie(x, m, mu)
        a = math.pi * r * r
        cext += wi * qe * a
        csca += wi * qs * a
        s11 += wi * 0.5 * (np.abs(s1) ** 2 + np.abs(s2) ** 2) * (lam_um / (2.0 * math.pi)) ** 2
    p = s11 / csca                                   # dC_sca/dOmega / C_sca  ->  int p dOmega = 1
    th_r = np.radians(th)
    if theta_deg is None:
        norm = 2.0 * math.pi * np.trapezoid(p * np.sin(th_r), th_r)
        g = 2.0 * math.pi * np.trapezoid(p * mu * np.sin(th_r), th_r) / norm
    else:
        g = float("nan")
    return cext, csca / cext, g, th, p


def hg_phase(theta_deg, g: float):
    mu = np.cos(np.radians(np.asarray(theta_deg, float)))
    d = 1.0 + g * g - 2.0 * g * mu
    return (1.0 - g * g) / (4.0 * math.pi * d * np.sqrt(d))


def fog_ratios(r_mode_um: float, alpha: float = 6.0, lam_ir: float = 10.0):
    """(sigma_ext(lam_ir)/sigma_ext(0.55 um), g_vis, omega_ir, p_mie/p_HG(g_vis) averaged over 170-180 deg)."""
    r, w = gamma_radii(r_mode_um, alpha)
    cv, _, gv, th, pv = poly_optics(r, w, 0.55, WATER_M[0.55])
    ci, wi, _, _, _ = poly_optics(r, w, lam_ir, WATER_M[lam_ir], theta_deg=[0.0])
    sel = th >= 170.0
    s = np.sin(np.radians(th[sel]))
    back = np.trapezoid(pv[sel] * s, th[sel]) / np.trapezoid(hg_phase(th[sel], gv) * s, th[sel])
    return ci / cv, gv, wi, float(back)
