"""F0 analytic photometry (f0_spec §4): coupled camera-with-lights detection, sonar, thermal.

Geometry is 2-D (all lights, cameras and targets lie in one plane) with 3-D radiometry (1/r^2 spreading, beams are
cones whose axis lies in the plane).

Camera model for a cell y seen by a camera at c (y in FOV with LOS from c is the caller's responsibility; light LOS is
checked here through the grid LOS table):
  I_l(psi)  = Phi_l f(psi/theta_l) / Omega(theta_l),  f(u) = exp(-ln2 u^2)  (flux-conserving spot; half power at theta)
  E(y)      = sum_l LOS(l,y) I_l(psi_l) e^{-sigma r_l} / r_l^2 * c_inc * g_l
              g_l = 1 ('const', legacy), Phi_L(alpha_l) ('sphere': Lambertian-sphere phase law,
              Phi_L(a) = (sin a + (pi-a) cos a)/pi, alpha_l = light-camera phase angle at y), or max(0, cos i_l)
              ('panel', normal n; back-facing panel gives no signal; N_px scaled by cos(view angle)); see target_params
  L_t       = rho E / pi  (+ retro: rho * G_retro * sum_l E_l w(alpha_l) / pi, w = exp(-(alpha/alpha_r)^2),
              alpha_l = angle at y between the light and the camera)
  N_px      = (a_t f_px / r_c)^2;  fill = min(1, N_px)  (sub-pixel targets dilute into one pixel)
  N_sig     = k_cam L_t e^{-sigma r_c} fill
  B         = k_cam sum_l int_0^{r_c} sigma omega p_HG(cos gamma) I_l(psi_l(x)) e^{-sigma r_l(x)} / r_l(x)^2
              e^{-sigma t} LOS(l, x) dt      (single scattering, A1; Gauss-Legendre on a log map centred on the
              light's foot point so the near-light 1/r^2 peak is resolved)
  SNR_px    = N_sig / sqrt(N_sig + B + A + read^2);  SNR = SNR_px sqrt(min(max(N_px,1), N_cap))
  P_d       = TTPF(N_px; N50) * max(0, (Phi_N(z) - Phi_N(z0)) / (1 - Phi_N(z0))), z = (SNR - SNR_th)/s, z0 = z(SNR=0)
Forward scatter (CALIB-F0; parameter-free, from (sigma, omega, g); medium_vec(..., forward=False) switches it off):
  c_q       = a + b B~(g)   (quasi-single-scattering extinction, Gordon 1973; B~ = HG back-hemisphere fraction)
  beam      I0 f(psi/th) e^{-sigma r}  ->  I0 [f(psi/th) e^{-sigma r}
              + (e^{-c_q r} - e^{-sigma r}) Omega(th)/Omega(th_e) f(psi/th_e)],  th_e^2 = th^2 + 2(1-g) n/3,
              n = x/(1-e^{-x}), x = (sigma - c_q) r  (beam-spread: forward-scattered light kept but spread in angle)
            used for target irradiance E and for the light term of B;
  B return leg e^{-sigma t} -> e^{-c_q t} (the veil is smooth, so small-angle scattering keeps it);
  glow      = k_cam L_t fill (e^{-c_q r_c} - e^{-sigma r_c}) a^2/(a^2 + 2(1-g) n_c/3),  a = size/(2 r_c):
              blurred target light landing on its own pixels, counted as background (added to B), not signal.
Phase function: HG(g), or two-term HG (1-beta) HG(g) + beta HG(-g2) when the medium vector carries a back lobe
  (medium_vec(..., back_lobe=(beta, g2)); fog bands, Mie glory; AIRCAL-F0).
  Contrast gate (camera.contrast_th = C_L, fitted per medium family): P_d *= G(C), C = N_sig/(N_sig + B + A).
The last factor is the spec's Phi((SNR-SNR_th)/s) renormalised so that SNR = 0 gives exactly P_d = 0 (no detections
from unlit cells). Cells whose no-backscatter upper bound P_d is below `pd_floor` are set to 0 without quadrature.

Public pure functions: `camera_pd` (numba) and `camera_pd_ref` (pure numpy reference; same signature).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numba as nb
import numpy as np

from ..world.grid import los_get
from . import mscal as _mscal
from .mscal import (F_MAX as _MS_FMAX, F_MIN as _MS_FMIN, MS_FLAG, MS_LEN, MS_S0, MS_TCMAX, MS_TLMAX, MS_TPMAX,
                    MS_UMAX, MS_UMIN, MS_V0, TH_REF as _MS_THREF)

LN2 = math.log(2.0)

# light array columns
LX, LY, LAIM, LTH, LI0, LCELL = 0, 1, 2, 3, 4, 5
NLCOL = 6
# camera param vector
CK, CREAD, CAMB, CFPX, CTH, CS, CN50, CNCAP, CCTH, CCS = range(10)
# target param vector (5-vector = legacy constant-incidence target; 7-vector adds the incidence model)
TRHO, TRETRO, TCONE, TSIZE, TCINC, TMODE, TNORM = range(7)
# incidence models (PHYS-F0): 0 constant c_inc (facet faces every light; INFRA-F0 behaviour),
# 1 Lambertian sphere (phase-angle law), 2 flat Lambertian panel with in-plane normal angle TNORM (rad)
INC_CONST, INC_SPHERE, INC_PANEL = 0, 1, 2
INCIDENCE_MODES = {"const": INC_CONST, "sphere": INC_SPHERE, "panel": INC_PANEL}


class CameraOut(NamedTuple):
    pd: np.ndarray
    snr: np.ndarray
    n_sig: np.ndarray
    b: np.ndarray


# ----------------------------------------------------------------------------------------------------------
# beam profile and helpers
# ----------------------------------------------------------------------------------------------------------
def beam_profile(u):
    return np.exp(-LN2 * np.asarray(u) ** 2)


def light_omega(theta: float, n: int = 20001) -> float:
    """Omega(theta) = integral of f(psi/theta) over the sphere (sr), so integral of I over the sphere = Phi."""
    psi = np.linspace(0.0, math.pi, n)
    f = beam_profile(psi / theta) * np.sin(psi)
    return float(2.0 * math.pi * np.trapezoid(f, psi))


_OMEGA_CACHE: dict = {}


def omega_cached(theta: float) -> float:
    key = round(float(theta), 9)
    v = _OMEGA_CACHE.get(key)
    if v is None:
        v = light_omega(theta)
        _OMEGA_CACHE[key] = v
    return v


def make_lights(xs, ys, aims, thetas, fluxes, cells=None) -> np.ndarray:
    """Build the (L, 6) light array. thetas: beam half-angles (rad); fluxes: lumens (Phi_max * power_frac).
    cells: flat grid index of the carrier cell (for LOS); -1 or None = no occlusion test."""
    xs = np.atleast_1d(np.asarray(xs, float))
    L = xs.size
    out = np.zeros((L, NLCOL))
    out[:, LX] = xs
    out[:, LY] = np.broadcast_to(np.asarray(ys, float), (L,))
    out[:, LAIM] = np.broadcast_to(np.asarray(aims, float), (L,))
    th = np.broadcast_to(np.asarray(thetas, float), (L,))
    out[:, LTH] = th
    fl = np.broadcast_to(np.asarray(fluxes, float), (L,))
    out[:, LI0] = [f / omega_cached(t) for f, t in zip(fl, th)]
    out[:, LCELL] = -1 if cells is None else np.broadcast_to(np.asarray(cells, float), (L,))
    return out


def gauss_legendre_01(n: int):
    x, w = np.polynomial.legendre.leggauss(int(n))
    return 0.5 * (x + 1.0), 0.5 * w


def camera_params(cam: dict, ambient_e: float = 0.0) -> np.ndarray:
    """Camera vector. Optional `contrast_th` (liminal contrast of the veil-contrast gate, off when <= 0) and
    `contrast_s` (gate width; default 0.25 * contrast_th, a fixed shape, not a fitted parameter)."""
    cth = float(cam.get("contrast_th", 0.0) or 0.0)
    cs = cam.get("contrast_s", None)
    cs = float(cs) if cs else (0.25 * cth if cth > 0.0 else 0.02)
    return np.array([cam["k_cam"], cam["read_noise_e"], ambient_e, cam["f_px"], cam["snr_th"], cam["snr_s"],
                     cam["n50_px"], cam["n_cap"], cth, cs], dtype=np.float64)


def target_params(rho: float, retro_gain: float = 0.0, retro_cone_rad: float = math.radians(2.0),
                  size_m: float = 0.5, c_inc: float = 1.0, incidence: str = "const",
                  normal: float = 0.0) -> np.ndarray:
    """Target vector. incidence (PHYS-F0):
      'const'  : E_l * c_inc for every light (legacy 5-vector; target facet faces every light).
      'sphere' : Lambertian sphere, E_l * c_inc * Phi_L(alpha_l), alpha_l = light-camera phase angle at the target,
                 Phi_L(a) = (sin a + (pi - a) cos a) / pi  (Phi_L(0) = 1, so the co-located calibration convention
                 is kept; Phi_L(pi) = 0: a light behind the target lights only the face the camera cannot see).
      'panel'  : flat Lambertian panel with in-plane normal angle `normal` (rad): E_l * c_inc * max(0, cos i_l),
                 zero signal when the camera sees the back face, and pixels on target scaled by cos(view angle).
    The diffuse term uses the incidence factor; the retroreflective lobe (retro_gain) keeps its own angular law."""
    mode = INCIDENCE_MODES[incidence] if isinstance(incidence, str) else int(incidence)
    if mode == INC_CONST:
        return np.array([rho, retro_gain, retro_cone_rad, size_m, c_inc], dtype=np.float64)
    return np.array([rho, retro_gain, retro_cone_rad, size_m, c_inc, float(mode), float(normal)],
                    dtype=np.float64)


@nb.njit(cache=True, inline="always")
def lambert_sphere_phase(cos_a):
    """Lambertian-sphere phase law normalised to 1 at zero phase: (sin a + (pi - a) cos a) / pi."""
    if cos_a >= 1.0:
        return 1.0
    if cos_a <= -1.0:
        return 0.0
    a = math.acos(cos_a)
    return (math.sqrt(1.0 - cos_a * cos_a) + (math.pi - a) * cos_a) / math.pi


def lambert_sphere_phase_np(cos_a):
    c = np.clip(np.asarray(cos_a, float), -1.0, 1.0)
    a = np.arccos(c)
    return (np.sqrt(1.0 - c * c) + (np.pi - a) * c) / np.pi


def hg_backscatter_fraction(g: float) -> float:
    """Fraction of Henyey-Greenstein scattering into the back hemisphere, B~(g)."""
    g = float(g)
    if abs(g) < 1e-9:
        return 0.5
    return (1.0 - g) / (2.0 * g) * ((1.0 + g) / math.sqrt(1.0 + g * g) - 1.0)


def medium_vec(sigma: float, omega: float = 0.9, g: float = 0.9, forward: bool = True,
               back_lobe=None, ms=None) -> np.ndarray:
    """Medium vector (sigma, omega, g, c_q, phi2[, beta, g2]).

    back_lobe = (beta, g2) adds a backward Henyey-Greenstein lobe (two-term HG phase function
    p = (1-beta) HG(g) + beta HG(-g2)) for media whose ~160-180 deg backscatter HG(g) misses (Mie glory of fog
    droplets; AIRCAL-F0, lumen.photometry.mie). Without it (default) the 5-vector and the kernel are unchanged.

    c_q  = a + b*B~(g): extinction seen by light that is only small-angle (forward-hemisphere) scattered, i.e.
           Gordon's quasi-single-scattering attenuation; the forward-scattered power is kept and spread in angle.
    phi2 = 2(1-g): mean-square single-scattering angle (rad^2) of the HG phase function (small-angle moment).
    forward=False gives the pure single-scatter model of the INFRA-F0 version (c_q = sigma, phi2 = 0).
    Both extra entries are derived from (sigma, omega, g); there is no free parameter here.
    ms (MSCAL, opt-in): an MS block from mscal.ms_block_for (or None = off, the default): the vector is padded to the
    7-vector and the block appended (flag at index MS_FLAG); the 2-D camera kernels then apply the per-light
    multiple-scattering signal / veil factors (lumen.photometry.mscal). Requires forward=True."""
    if ms is not None:
        blk = np.asarray(ms, dtype=np.float64).ravel()
        if blk.size != MS_LEN - MS_FLAG:
            raise ValueError(f"MS block must have {MS_LEN - MS_FLAG} entries, got {blk.size}")
        if not forward:
            raise ValueError("the MS correction is calibrated on the forward-scatter F0 (forward=True)")
        base = medium_vec(sigma, omega, g, forward=True, back_lobe=back_lobe)
        return np.concatenate([base[:5], base[5:7] if base.size >= 7 else np.zeros(2), blk])
    sigma, omega, g = float(sigma), float(omega), float(g)
    beta, g2 = (0.0, 0.0) if back_lobe is None else (float(back_lobe[0]), float(back_lobe[1]))
    if forward and sigma > 0.0:
        b = sigma * omega
        bt = (1.0 - beta) * hg_backscatter_fraction(g) + beta * (1.0 - hg_backscatter_fraction(g2))
        cq = sigma - b * (1.0 - bt)
        phi2 = 2.0 * (1.0 - g)
    else:
        cq, phi2 = sigma, 0.0
    if beta > 0.0:
        return np.array([sigma, omega, g, cq, phi2, beta, g2], dtype=np.float64)
    return np.array([sigma, omega, g, cq, phi2], dtype=np.float64)


_MS_DEFAULT = False


def set_ms_correction(on: bool) -> None:
    """Process-wide default of medium_vec_for's ms_correction (MSCAL; default False). Env builds its medium with
    medium_vec_for, so set this before constructing Envs to run them on the multiple-scattering-corrected F0."""
    global _MS_DEFAULT
    _MS_DEFAULT = bool(on)


def ms_correction_enabled() -> bool:
    return _MS_DEFAULT


def medium_vec_for(m: dict, forward: bool = True, ms_correction=None) -> np.ndarray:
    """Medium vector from a domain medium-band dict (keys sigma, omega, g, optional back_lobe [beta, g2]).
    ms_correction: None = process default (set_ms_correction; False unless set), True = append the MSCAL block for
    this medium (unchanged vector if the medium has no calibration, e.g. sigma = 0), False = never."""
    on = _MS_DEFAULT if ms_correction is None else bool(ms_correction)
    if on and forward:
        blk = _mscal.ms_block_for(m)
        if blk is not None:
            return medium_vec(m["sigma"], m.get("omega", 0.9), m.get("g", 0.9), forward=True,
                              back_lobe=m.get("back_lobe"), ms=blk)
    return medium_vec(m["sigma"], m.get("omega", 0.9), m.get("g", 0.9), forward=forward,
                      back_lobe=m.get("back_lobe"))


def _as_medium(medium) -> np.ndarray:
    m = np.asarray(medium, dtype=np.float64).ravel()
    if m.size > 7:                 # MSCAL block attached (opt-in)
        return np.ascontiguousarray(m)
    if m.size >= 7:
        return np.ascontiguousarray(m[:7])
    if m.size < 5:
        m = medium_vec(*m[:3])
    return np.concatenate([m[:5], np.zeros(2)])


# Omega(theta) table for the forward-scatter-broadened beam (log-spaced theta; Omega -> 4 pi for very wide beams)
_OM_LO, _OM_HI, _OM_N = -7.0, math.log(20.0), 600


def _omega_table():
    th = np.exp(np.linspace(_OM_LO, _OM_HI, _OM_N))
    psi = np.linspace(0.0, math.pi, 8001)
    sp = np.sin(psi)
    tab = np.empty(_OM_N)
    for k, t in enumerate(th):
        if t < 0.02:
            tab[k] = math.pi * t * t / LN2      # small-angle closed form (error < 1e-4 here)
        else:
            tab[k] = 2.0 * math.pi * np.trapezoid(np.exp(-LN2 * (psi / t) ** 2) * sp, psi)
    return tab


OMEGA_TAB = _omega_table()


NO_LOS = np.ones((1, 1), dtype=np.uint8)


# ----------------------------------------------------------------------------------------------------------
# numba kernels
# ----------------------------------------------------------------------------------------------------------
@nb.njit(cache=True, inline="always")
def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@nb.njit(cache=True, inline="always")
def _ttpf(n, n50):
    if n50 <= 0.0:
        return 1.0
    q = n / n50
    if q > 30.0:
        return 1.0
    e = 2.7 + 0.7 * q
    a = q ** e
    return a / (1.0 + a)


@nb.njit(cache=True, inline="always")
def _ncdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@nb.njit(cache=True, inline="always")
def _pd_from_snr(snr, npx, th, s, n50):
    z0 = _ncdf(-th / s)
    p = (_ncdf((snr - th) / s) - z0) / (1.0 - z0)
    if p <= 0.0:
        return 0.0
    return _ttpf(npx, n50) * p


@nb.njit(cache=True, inline="always")
def _contrast_gate(nsig, bg, cth, cs):
    """Smooth veil-contrast gate on C = N_sig/(N_sig + B + A); 1 when disabled (cth <= 0); 0 at C = 0."""
    if cth <= 0.0:
        return 1.0
    tot = nsig + bg
    c = nsig / tot if tot > 0.0 else 0.0
    z0 = _ncdf(-cth / cs)
    p = (_ncdf((c - cth) / cs) - z0) / (1.0 - z0)
    return p if p > 0.0 else 0.0


@nb.njit(cache=True, inline="always")
def _hg(cosg, g):
    d = 1.0 + g * g - 2.0 * g * cosg
    return (1.0 - g * g) / (4.0 * math.pi * d * math.sqrt(d))


@nb.njit(cache=True, inline="always")
def _phase(cosg, g, beta, g2):
    """HG(g), or the two-term (1-beta) HG(g) + beta HG(-g2) when beta > 0 (fog glory back lobe)."""
    if beta > 0.0:
        return (1.0 - beta) * _hg(cosg, g) + beta * _hg(cosg, -g2)
    return _hg(cosg, g)


@nb.njit(cache=True, inline="always")
def _omega_lookup(th):
    x = (math.log(th) - _OM_LO) / (_OM_HI - _OM_LO) * (_OM_N - 1)
    if x <= 0.0:
        return math.pi * th * th / LN2
    if x >= _OM_N - 1:
        return OMEGA_TAB[_OM_N - 1]
    k = int(x)
    f = x - k
    return OMEGA_TAB[k] * (1.0 - f) + OMEGA_TAB[k + 1] * f


@nb.njit(cache=True, inline="always")
def _beam_T(psi, r, th, sigma, cq, phi2, om_th):
    """Beam transmission factor T such that I(psi, r) e^{...} = I0 T: direct (unscattered) part f(psi/th) e^{-sigma r}
    plus the forward-scattered part (e^{-cq r} - e^{-sigma r}) spread over a broadened Gaussian beam of half-width
    th_e^2 = th^2 + phi2 n/3 (n = mean number of forward scatterings given >= 1; 1/3 = mean-square apparent-angle
    factor for scattering points spread uniformly along the path), flux-conserving (Omega(th)/Omega(th_e))."""
    d = math.exp(-sigma * r)
    T = math.exp(-LN2 * (psi / th) ** 2) * d
    if phi2 > 0.0 and cq < sigma:
        fs = math.exp(-cq * r) - d
        if fs > 0.0:
            x = (sigma - cq) * r
            n = x / -math.expm1(-x) if x > 1e-8 else 1.0
            te = math.sqrt(th * th + phi2 * n / 3.0)
            T += fs * om_th / _omega_lookup(te) * math.exp(-LN2 * (psi / te) ** 2)
    return T


@nb.njit(cache=True, inline="always")
def _glow_frac(r, size, sigma, cq, phi2):
    """Forward-scattered (blurred) part of the target's light on the way to the camera, as a fraction of the
    unscattered part's source radiance, that still lands on the target's own pixels; counted as background."""
    if phi2 <= 0.0 or cq >= sigma:
        return 0.0
    d = math.exp(-sigma * r)
    fs = math.exp(-cq * r) - d
    if fs <= 0.0:
        return 0.0
    x = (sigma - cq) * r
    n = x / -math.expm1(-x) if x > 1e-8 else 1.0
    tg2 = phi2 * n / 3.0
    at = 0.5 * size / r
    return fs * at * at / (at * at + tg2)


@nb.njit(cache=True, inline="always")
def _ms_u(th, med):
    u = math.log(th / _MS_THREF)
    if u < med[MS_UMIN]:
        u = med[MS_UMIN]
    if u > med[MS_UMAX]:
        u = med[MS_UMAX]
    return u


@nb.njit(cache=True, inline="always")
def _ms_clampf(lf):
    f = math.exp(lf)
    if f < _MS_FMIN:
        f = _MS_FMIN
    if f > _MS_FMAX:
        f = _MS_FMAX
    return f


@nb.njit(cache=True, inline="always")
def _ms_sig(med, tc, tl, th):
    """MSCAL signal factor of one light (multiplies its target irradiance); see lumen.photometry.mscal."""
    if tc > med[MS_TCMAX]:
        tc = med[MS_TCMAX]
    if tl > med[MS_TLMAX]:
        tl = med[MS_TLMAX]
    u = _ms_u(th, med)
    a = MS_S0
    lf = (med[a] + med[a + 1] * tc + med[a + 2] * tl + med[a + 3] * u + med[a + 4] * u * u + med[a + 5] * tc * u
          + med[a + 6] * tc * u * u)
    return _ms_clampf(lf)


@nb.njit(cache=True, inline="always")
def _ms_veil(med, tc, tp, fp, th):
    """MSCAL veil factor of one light (multiplies its backscatter along the camera ray)."""
    if tc > med[MS_TCMAX]:
        tc = med[MS_TCMAX]
    if tp > med[MS_TPMAX]:
        tp = med[MS_TPMAX]
    if fp < 0.0:
        fp = 0.0
    if fp > 1.0:
        fp = 1.0
    u = _ms_u(th, med)
    c = MS_V0
    lf = (med[c] + med[c + 1] * tp + med[c + 2] * tp * tp + med[c + 3] * tp * tc + med[c + 4] * tc
          + med[c + 5] * fp + med[c + 6] * fp * tc + med[c + 7] * u)
    return _ms_clampf(lf)


@nb.njit(cache=True)
def _backscatter_segment(cx, cy, ux, uy, t0, D, sgn, rc, lx, ly, aim, th, i0, lcell, los, use_los, h, nx, ny,
                         sigma, omega, g, cq, phi2, beta, g2, qu, qw, scale):
    """Integrate scattering from light l along the camera ray over t in [t0, t0 + sgn*D] (log map, scale `scale`)."""
    if D <= 0.0:
        return 0.0
    om_th = _omega_lookup(th) if phi2 > 0.0 else 1.0
    lam = math.log(1.0 + D / scale)
    acc = 0.0
    for k in range(qu.shape[0]):
        tau = scale * (math.exp(lam * qu[k]) - 1.0)
        jac = (tau + scale) * lam * qw[k]
        t = t0 + sgn * tau
        if t <= 0.0 or t >= rc:
            continue
        x = cx + t * ux
        y = cy + t * uy
        if use_los and lcell >= 0:
            jj = int(math.floor(x / h))
            ii = int(math.floor(y / h))
            if ii < 0 or jj < 0 or ii >= ny or jj >= nx:
                continue
            if los_get(los, lcell, ii * nx + jj) == 0:
                continue
        dx = x - lx
        dy = y - ly
        rl = math.sqrt(dx * dx + dy * dy)
        if rl < 1e-9:
            rl = 1e-9
        psi = abs(_wrap(math.atan2(dy, dx) - aim))
        T = _beam_T(psi, rl, th, sigma, cq, phi2, om_th)
        # scattering angle: propagation light->x, then x->camera (direction -u)
        cosg = (dx / rl) * (-ux) + (dy / rl) * (-uy)
        # return leg: the veil is smooth, so small-angle scattering on the way back keeps it (attenuation c_q)
        acc += jac * sigma * omega * _phase(cosg, g, beta, g2) * i0 * T * math.exp(-cq * t) / (rl * rl)
    return acc


_NOV = np.zeros(0)


@nb.njit(cache=True)
def _pd_one(cx, cy, yx, yy, ycell, lights, los, use_los, h, nx, ny, med, camp, tgt, qu, qw, pd_floor, force_b):
    return _pd_one_v(cx, cy, yx, yy, ycell, lights, los, use_los, h, nx, ny, med, camp, tgt, qu, qw, pd_floor,
                     force_b, 1.0, _NOV)


@nb.njit(cache=True)
def _pd_one_v(cx, cy, yx, yy, ycell, lights, los, use_los, h, nx, ny, med, camp, tgt, qu, qw, pd_floor, force_b,
              vc, vl):
    """_pd_one with partial occlusion (AIRFIX change 5): vc = fraction of the target visible from the camera
    (multiplies pixels on target), vl[l] = fraction of that visible part lit by light l (multiplies its irradiance;
    1 for a light co-located with the camera, the light's own visible fraction for a separated light, so the lit
    and seen fraction is v_light x v_cam). vl of length 0 = all 1 (exact legacy arithmetic)."""
    if vc <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    sigma = med[0]
    omega = med[1]
    g = med[2]
    cq = med[3]
    phi2 = med[4]
    beta = 0.0
    g2 = 0.0
    if med.shape[0] >= 7:          # env may pass the 5-vector straight to camera_fov_pd
        beta = med[5]
        g2 = med[6]
    ms = med.shape[0] > MS_FLAG and med[MS_FLAG] > 0.0     # MSCAL (opt-in; absent = legacy arithmetic)
    k_cam = camp[CK]
    dxc = yx - cx
    dyc = yy - cy
    rc = math.sqrt(dxc * dxc + dyc * dyc)
    if rc < 0.1:
        rc = 0.1
    E = 0.0
    Er = 0.0
    rho = tgt[TRHO]
    rg = tgt[TRETRO]
    cone = tgt[TCONE]
    mode = 0
    nxv = 0.0
    nyv = 0.0
    cosv = 1.0
    if tgt.shape[0] > TMODE:
        mode = int(tgt[TMODE])
    if mode == 2:
        nxv = math.cos(tgt[TNORM])
        nyv = math.sin(tgt[TNORM])
        # cosine between the panel normal and the direction target -> camera
        rcr = math.sqrt(dxc * dxc + dyc * dyc)
        cosv = (-dxc * nxv - dyc * nyv) / rcr if rcr > 1e-12 else 1.0
        if cosv <= 0.0:
            return 0.0, 0.0, 0.0, 0.0
    L = lights.shape[0]
    for l in range(L):
        lcell = int(lights[l, LCELL])
        if use_los and lcell >= 0 and ycell >= 0:
            if los_get(los, lcell, ycell) == 0:
                continue
        dx = yx - lights[l, LX]
        dy = yy - lights[l, LY]
        rl = math.sqrt(dx * dx + dy * dy)
        if rl < 0.1:
            rl = 0.1
        psi = abs(_wrap(math.atan2(dy, dx) - lights[l, LAIM]))
        om_th = _omega_lookup(lights[l, LTH]) if phi2 > 0.0 else 1.0
        e = lights[l, LI0] * _beam_T(psi, rl, lights[l, LTH], sigma, cq, phi2, om_th) / (rl * rl) * tgt[TCINC]
        if ms:
            e *= _ms_sig(med, sigma * rc, sigma * rl, lights[l, LTH])
        if vl.shape[0] > 0:
            e *= vl[l]
        if mode == 1:
            r1 = math.sqrt(dx * dx + dy * dy)
            r2 = math.sqrt(dxc * dxc + dyc * dyc)
            ca = (dx * dxc + dy * dyc) / (r1 * r2) if r1 > 1e-12 and r2 > 1e-12 else 1.0
            E += e * lambert_sphere_phase(ca)
        elif mode == 2:
            r1 = math.sqrt(dx * dx + dy * dy)
            ci = (-dx * nxv - dy * nyv) / r1 if r1 > 1e-12 else 1.0
            if ci > 0.0:
                E += e * ci
        else:
            E += e
        if rg > 0.0:
            # angle at y between direction to light and direction to camera
            a1 = math.atan2(-dy, -dx)
            a2 = math.atan2(-dyc, -dxc)
            al = abs(_wrap(a1 - a2))
            Er += e * math.exp(-(al / cone) ** 2)
    rad = rho * E / math.pi + rho * rg * Er / math.pi
    npx = (tgt[TSIZE] * camp[CFPX] / rc) ** 2 * cosv
    if vc != 1.0:
        npx *= vc
    fill = npx if npx < 1.0 else 1.0
    nsig = k_cam * rad * math.exp(-sigma * rc) * fill
    glow = k_cam * rad * fill * _glow_frac(rc, tgt[TSIZE], sigma, cq, phi2)
    neff = npx if npx > 1.0 else 1.0
    if neff > camp[CNCAP]:
        neff = camp[CNCAP]
    sq = math.sqrt(neff)
    noise0 = camp[CAMB] + camp[CREAD] * camp[CREAD]
    den = math.sqrt(nsig + noise0)
    snr0 = nsig / den * sq if den > 0.0 else 0.0
    pd0 = _pd_from_snr(snr0, npx, camp[CTH], camp[CS], camp[CN50])
    B = 0.0
    if pd0 < pd_floor and not force_b:
        return 0.0, snr0, nsig, B
    if sigma > 0.0 and omega > 0.0:
        ux = dxc / rc
        uy = dyc / rc
        for l in range(L):
            lx = lights[l, LX]
            ly = lights[l, LY]
            # foot point of the light on the camera ray
            px = lx - cx
            py = ly - cy
            tp = px * ux + py * uy
            dperp = abs(px * uy - py * ux)
            if tp < 0.0:
                t0 = 0.0
                scale = math.sqrt(dperp * dperp + tp * tp)
            elif tp > rc:
                t0 = rc
                scale = math.sqrt(dperp * dperp + (tp - rc) * (tp - rc))
            else:
                t0 = tp
                scale = dperp
            if scale < 1e-6:
                scale = 1e-6
            lc = int(lights[l, LCELL])
            if ms:
                bl = _backscatter_segment(cx, cy, ux, uy, t0, rc - t0, 1.0, rc, lx, ly, lights[l, LAIM],
                                          lights[l, LTH], lights[l, LI0], lc, los, use_los, h, nx, ny,
                                          sigma, omega, g, cq, phi2, beta, g2, qu, qw, scale)
                bl += _backscatter_segment(cx, cy, ux, uy, t0, t0, -1.0, rc, lx, ly, lights[l, LAIM],
                                           lights[l, LTH], lights[l, LI0], lc, los, use_los, h, nx, ny,
                                           sigma, omega, g, cq, phi2, beta, g2, qu, qw, scale)
                B += bl * _ms_veil(med, sigma * rc, sigma * dperp, tp / rc, lights[l, LTH])
                continue
            B += _backscatter_segment(cx, cy, ux, uy, t0, rc - t0, 1.0, rc, lx, ly, lights[l, LAIM],
                                      lights[l, LTH], lights[l, LI0], lc, los, use_los, h, nx, ny,
                                      sigma, omega, g, cq, phi2, beta, g2, qu, qw, scale)
            B += _backscatter_segment(cx, cy, ux, uy, t0, t0, -1.0, rc, lx, ly, lights[l, LAIM],
                                      lights[l, LTH], lights[l, LI0], lc, los, use_los, h, nx, ny,
                                      sigma, omega, g, cq, phi2, beta, g2, qu, qw, scale)
        B *= k_cam
    B += glow
    den = math.sqrt(nsig + B + noise0)
    snr = nsig / den * sq if den > 0.0 else 0.0
    pd = _pd_from_snr(snr, npx, camp[CTH], camp[CS], camp[CN50])
    if pd > 0.0:
        pd *= _contrast_gate(nsig, B + camp[CAMB], camp[CCTH], camp[CCS])
    return pd, snr, nsig, B


@nb.njit(cache=True)
def _camera_pd_kernel(cx, cy, cells_xy, cells_idx, lights, los, use_los, h, nx, ny, med, camp, tgt, qu, qw,
                      pd_floor, force_b):
    M = cells_xy.shape[0]
    pd = np.zeros(M)
    snr = np.zeros(M)
    ns = np.zeros(M)
    bb = np.zeros(M)
    for m in range(M):
        p, s, n_, b_ = _pd_one(cx, cy, cells_xy[m, 0], cells_xy[m, 1], cells_idx[m], lights, los, use_los, h,
                               nx, ny, med, camp, tgt, qu, qw, pd_floor, force_b)
        pd[m] = p
        snr[m] = s
        ns[m] = n_
        bb[m] = b_
    return pd, snr, ns, bb


@nb.njit(cache=True)
def fov_cells(ci, cj, aim, half_fov, offsets, off_ang, los, occ_flat, nx, ny, out_idx):
    """Free cells within the precomputed disk `offsets` (sorted by distance), inside +-half_fov of `aim`, with LOS
    from (ci, cj). Writes flat indices to out_idx; returns count."""
    c = ci * nx + cj
    n = 0
    full = half_fov >= math.pi
    for k in range(offsets.shape[0]):
        i = ci + offsets[k, 0]
        j = cj + offsets[k, 1]
        if i < 0 or j < 0 or i >= ny or j >= nx:
            continue
        f = i * nx + j
        if occ_flat[f]:
            continue
        if not full and (offsets[k, 0] != 0 or offsets[k, 1] != 0):
            if abs(_wrap(off_ang[k] - aim)) > half_fov:
                continue
        if los_get(los, c, f) == 0:
            continue
        out_idx[n] = f
        n += 1
    return n


@nb.njit(cache=True)
def camera_fov_pd(ci, cj, cx, cy, aim, half_fov, offsets, off_ang, lights, los, occ_flat, h, nx, ny, med, camp,
                  tgt, qu, qw, pd_floor, out_idx, out_pd):
    """Camera P_d over its FOV cells (env hot path). Returns count n; out_idx[:n], out_pd[:n] filled."""
    n = fov_cells(ci, cj, aim, half_fov, offsets, off_ang, los, occ_flat, nx, ny, out_idx)
    for m in range(n):
        f = out_idx[m]
        yx = (f % nx + 0.5) * h
        yy = (f // nx + 0.5) * h
        p, s, n_, b_ = _pd_one(cx, cy, yx, yy, f, lights, los, True, h, nx, ny, med, camp, tgt, qu, qw,
                               pd_floor, False)
        out_pd[m] = p
    return n


@nb.njit(cache=True)
def objects_pd(cx, cy, obj_flat, normals, lights, los, h, nx, ny, med, camp, tgt, qu, qw, pd_floor):
    """Camera P_d of individual objects (flat cells obj_flat) with per-object panel normals (rad); tgt must be a
    7-vector (its TNORM entry is replaced per object). Used by the env for incidence='panel'."""
    M = obj_flat.shape[0]
    out = np.zeros(M)
    t = tgt.copy()
    for m in range(M):
        f = obj_flat[m]
        t[TNORM] = normals[m]
        p, s, n_, b_ = _pd_one(cx, cy, (f % nx + 0.5) * h, (f // nx + 0.5) * h, f, lights, los, True, h, nx, ny,
                               med, camp, t, qu, qw, pd_floor, False)
        out[m] = p
    return out


@nb.njit(cache=True)
def sonar_fov_pd(ci, cj, aim, half_fov, offsets, off_ang, off_dist, los, occ_flat, nx, ny, r_max, r50, slope,
                 pd_max, out_idx, out_pd):
    """Sonar: P_d(r) = pd_max / (1 + exp((r - r50)/slope)), LOS required (acoustic shadow), independent of the
    optical medium (K14)."""
    c = ci * nx + cj
    n = 0
    full = half_fov >= math.pi
    for k in range(offsets.shape[0]):
        r = off_dist[k]
        if r > r_max:
            break
        i = ci + offsets[k, 0]
        j = cj + offsets[k, 1]
        if i < 0 or j < 0 or i >= ny or j >= nx:
            continue
        f = i * nx + j
        if occ_flat[f]:
            continue
        if not full and r > 0.0 and abs(_wrap(off_ang[k] - aim)) > half_fov:
            continue
        if los_get(los, c, f) == 0:
            continue
        out_idx[n] = f
        out_pd[n] = pd_max / (1.0 + math.exp((r - r50) / slope))
        n += 1
    return n


@nb.njit(cache=True)
def thermal_fov_pd(ci, cj, aim, half_fov, offsets, off_ang, off_dist, los, occ_flat, nx, ny, r_max, snr_scale,
                   sigma_ir, size_fpx, n50, ncap, th, s, out_idx, out_pd):
    """Thermal: SNR = (dT/NETD) e^{-sigma_ir r} fill sqrt(min(max(N_px,1),N_cap)); P_d = TTPF * renorm Phi."""
    c = ci * nx + cj
    n = 0
    full = half_fov >= math.pi
    for k in range(offsets.shape[0]):
        r = off_dist[k]
        if r > r_max:
            break
        i = ci + offsets[k, 0]
        j = cj + offsets[k, 1]
        if i < 0 or j < 0 or i >= ny or j >= nx:
            continue
        f = i * nx + j
        if occ_flat[f]:
            continue
        if not full and r > 0.0 and abs(_wrap(off_ang[k] - aim)) > half_fov:
            continue
        if los_get(los, c, f) == 0:
            continue
        rr = r if r > 0.1 else 0.1
        npx = (size_fpx / rr) ** 2
        fill = npx if npx < 1.0 else 1.0
        neff = npx if npx > 1.0 else 1.0
        if neff > ncap:
            neff = ncap
        snr = snr_scale * math.exp(-sigma_ir * rr) * fill * math.sqrt(neff)
        out_idx[n] = f
        out_pd[n] = _pd_from_snr(snr, npx, th, s, n50)
        n += 1
    return n


@nb.njit(cache=True)
def belief_update(b, idx, pd, n, skip):
    """Negative-information update b <- b(1-p)/(1-b p) on idx[:n], except cells with skip[cell] set."""
    for m in range(n):
        f = idx[m]
        if skip[f]:
            continue
        p = pd[m]
        if p <= 0.0:
            continue
        bf = b[f]
        b[f] = bf * (1.0 - p) / (1.0 - bf * p)


# ----------------------------------------------------------------------------------------------------------
# public pure functions
# ----------------------------------------------------------------------------------------------------------
def _prep(cells_xy, cells_idx, grid):
    cells_xy = np.ascontiguousarray(np.atleast_2d(np.asarray(cells_xy, dtype=np.float64)))
    M = cells_xy.shape[0]
    if grid is None:
        return cells_xy, np.full(M, -1, dtype=np.int64), NO_LOS, False, 1.0, 1, 1
    if cells_idx is None:
        jj = np.floor(cells_xy[:, 0] / grid.h).astype(np.int64)
        ii = np.floor(cells_xy[:, 1] / grid.h).astype(np.int64)
        cells_idx = ii * grid.nx + jj
    return cells_xy, np.asarray(cells_idx, dtype=np.int64), grid.los, True, grid.h, grid.nx, grid.ny


def camera_pd(cam_xy, cells_xy, lights, medium, camp, tgt, grid=None, cells_idx=None, n_quad=16,
              pd_floor=1e-7, force_b=False, vis_cam=None, vis_light=None) -> CameraOut:
    """Coupled camera detection probability for each cell (numba).

    cam_xy: (x, y) camera position (m). cells_xy: (M, 2) target positions (assumed in FOV with LOS from camera).
    lights: (L, 6) from make_lights (every lit light of every robot). medium: (sigma, omega, g) vector.
    camp: camera_params(...). tgt: target_params(...). grid: Grid for light LOS (None = free space).
    force_b: compute backscatter even where the no-backscatter bound is below pd_floor.
    vis_cam (M,) / vis_light (M, L): AIRFIX partial occlusion, fraction of each target visible from the camera
    (multiplies pixels on target) and fraction of the visible part lit by each light (multiplies its irradiance).
    Returns CameraOut(pd, snr, n_sig, b) arrays of shape (M,).
    """
    cells_xy, idx, los, use_los, h, nx, ny = _prep(cells_xy, cells_idx, grid)
    qu, qw = gauss_legendre_01(n_quad)
    lights = np.ascontiguousarray(np.asarray(lights, dtype=np.float64).reshape(-1, NLCOL))
    if vis_cam is not None or vis_light is not None:
        M = cells_xy.shape[0]
        vc = np.ones(M) if vis_cam is None else np.ascontiguousarray(np.asarray(vis_cam, float).reshape(M))
        vl = (np.ones((M, lights.shape[0])) if vis_light is None else
              np.ascontiguousarray(np.asarray(vis_light, float).reshape(M, lights.shape[0])))
        out = _camera_pd_kernel_v(float(cam_xy[0]), float(cam_xy[1]), cells_xy, idx, lights, los, use_los, h, nx,
                                  ny, _as_medium(medium), np.asarray(camp, dtype=np.float64),
                                  np.asarray(tgt, dtype=np.float64), qu, qw, float(pd_floor), bool(force_b), vc, vl)
        return CameraOut(*out)
    out = _camera_pd_kernel(float(cam_xy[0]), float(cam_xy[1]), cells_xy, idx, lights, los, use_los, h, nx, ny,
                            _as_medium(medium), np.asarray(camp, dtype=np.float64),
                            np.asarray(tgt, dtype=np.float64), qu, qw, float(pd_floor), bool(force_b))
    return CameraOut(*out)


# ---------------------------------------- pure numpy reference ------------------------------------------------
def _wrap_np(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _ncdf_np(z):
    from scipy.special import erf
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


def _ttpf_np(n, n50):
    if n50 <= 0:
        return np.ones_like(n)
    q = n / n50
    with np.errstate(over="ignore", invalid="ignore"):
        a = q ** (2.7 + 0.7 * q)
        out = a / (1.0 + a)
    return np.where(q > 30.0, 1.0, out)


def _pd_from_snr_np(snr, npx, th, s, n50):
    z0 = _ncdf_np(-th / s)
    p = (_ncdf_np((snr - th) / s) - z0) / (1.0 - z0)
    return np.where(p <= 0.0, 0.0, _ttpf_np(npx, n50) * np.maximum(p, 0.0))


def _omega_np(th):
    th = np.asarray(th, float)
    x = (np.log(th) - _OM_LO) / (_OM_HI - _OM_LO) * (_OM_N - 1)
    k = np.clip(np.floor(x).astype(np.int64), 0, _OM_N - 2)
    f = x - k
    v = OMEGA_TAB[k] * (1.0 - f) + OMEGA_TAB[k + 1] * f
    v = np.where(x <= 0.0, np.pi * th * th / LN2, v)
    return np.where(x >= _OM_N - 1, OMEGA_TAB[-1], v)


def _beam_T_np(psi, r, th, sigma, cq, phi2):
    d = np.exp(-sigma * r)
    T = np.exp(-LN2 * (psi / th) ** 2) * d
    if phi2 > 0.0 and cq < sigma:
        fs = np.exp(-cq * r) - d
        x = (sigma - cq) * r
        with np.errstate(divide="ignore", invalid="ignore"):
            n = np.where(x > 1e-8, x / -np.expm1(-np.where(x > 1e-8, x, 1.0)), 1.0)
        te = np.sqrt(th * th + phi2 * n / 3.0)
        add = fs * _omega_np(np.full_like(te, th)) / _omega_np(te) * np.exp(-LN2 * (psi / te) ** 2)
        T = T + np.where(fs > 0.0, add, 0.0)
    return T


def _glow_frac_np(r, size, sigma, cq, phi2):
    if phi2 <= 0.0 or cq >= sigma:
        return np.zeros_like(r)
    d = np.exp(-sigma * r)
    fs = np.exp(-cq * r) - d
    x = (sigma - cq) * r
    with np.errstate(divide="ignore", invalid="ignore"):
        n = np.where(x > 1e-8, x / -np.expm1(-np.where(x > 1e-8, x, 1.0)), 1.0)
    at = 0.5 * size / r
    return np.where(fs > 0.0, fs * at * at / (at * at + phi2 * n / 3.0), 0.0)


def camera_pd_ref(cam_xy, cells_xy, lights, medium, camp, tgt, grid=None, cells_idx=None, n_quad=16,
                  pd_floor=1e-7, force_b=False, vis_cam=None, vis_light=None) -> CameraOut:
    """Pure-numpy reference implementation of `camera_pd` (same model, vectorised over cells)."""
    cells_xy, idx, los, use_los, h, nx, ny = _prep(cells_xy, cells_idx, grid)
    lights = np.asarray(lights, dtype=np.float64).reshape(-1, NLCOL)
    vcam = np.ones(cells_xy.shape[0]) if vis_cam is None else np.asarray(vis_cam, float).reshape(-1)
    vlig = (np.ones((cells_xy.shape[0], lights.shape[0])) if vis_light is None
            else np.asarray(vis_light, float).reshape(cells_xy.shape[0], lights.shape[0]))
    _med = _as_medium(medium)
    sigma, omega, g, cq, phi2, beta, g2 = [float(v) for v in _med[:7]]
    ms_blk = _med[MS_FLAG:] if (_med.size > MS_FLAG and _med[MS_FLAG] > 0) else None
    camp = np.asarray(camp, float)
    tgt = np.asarray(tgt, float)
    cx, cy = float(cam_xy[0]), float(cam_xy[1])
    dxc = cells_xy[:, 0] - cx
    dyc = cells_xy[:, 1] - cy
    rc = np.maximum(np.hypot(dxc, dyc), 0.1)
    E = np.zeros(len(rc))
    Er = np.zeros(len(rc))
    mode = int(tgt[TMODE]) if tgt.size > TMODE else INC_CONST
    cosv = np.ones(len(rc))
    if mode == INC_PANEL:
        nxv, nyv = math.cos(tgt[TNORM]), math.sin(tgt[TNORM])
        rcr = np.hypot(dxc, dyc)
        cosv = np.where(rcr > 1e-12, (-dxc * nxv - dyc * nyv) / np.where(rcr > 1e-12, rcr, 1.0), 1.0)
    for l in range(lights.shape[0]):
        lx, ly, aim, th, i0, lc = lights[l]
        lc = int(lc)
        vis = np.ones(len(rc), bool)
        if use_los and lc >= 0:
            ii_ = np.maximum(idx, 0)
            vis = (idx < 0) | (((los[lc, ii_ >> 3] >> (ii_ & 7)) & 1) > 0)
        dx = cells_xy[:, 0] - lx
        dy = cells_xy[:, 1] - ly
        rl = np.maximum(np.hypot(dx, dy), 0.1)
        psi = np.abs(_wrap_np(np.arctan2(dy, dx) - aim))
        e = i0 * _beam_T_np(psi, rl, th, sigma, cq, phi2) / rl ** 2 * tgt[TCINC] * vis * vlig[:, l]
        if ms_blk is not None:
            e = e * _mscal.factors(ms_blk, sigma * rc, sigma * rl, 0.0, 0.0, th)[0]
        r1 = np.hypot(dx, dy)
        r2 = np.hypot(dxc, dyc)
        ok12 = (r1 > 1e-12) & (r2 > 1e-12)
        if mode == INC_SPHERE:
            ca = np.where(ok12, (dx * dxc + dy * dyc) / np.where(ok12, r1 * r2, 1.0), 1.0)
            E += e * lambert_sphere_phase_np(ca)
        elif mode == INC_PANEL:
            ci = np.where(r1 > 1e-12, (-dx * nxv - dy * nyv) / np.where(r1 > 1e-12, r1, 1.0), 1.0)
            E += e * np.maximum(ci, 0.0)
        else:
            E += e
        if tgt[TRETRO] > 0:
            al = np.abs(_wrap_np(np.arctan2(-dy, -dx) - np.arctan2(-dyc, -dxc)))
            Er += e * np.exp(-(al / tgt[TCONE]) ** 2)
    rad = tgt[TRHO] * E / np.pi + tgt[TRHO] * tgt[TRETRO] * Er / np.pi
    back = (cosv <= 0.0) | (vcam <= 0.0)
    npx = (tgt[TSIZE] * camp[CFPX] / rc) ** 2 * np.where(back, 0.0, cosv) * vcam
    rad = np.where(back, 0.0, rad)
    fill = np.minimum(npx, 1.0)
    nsig = camp[CK] * rad * np.exp(-sigma * rc) * fill
    glow = camp[CK] * rad * fill * _glow_frac_np(rc, tgt[TSIZE], sigma, cq, phi2)
    sq = np.sqrt(np.minimum(np.maximum(npx, 1.0), camp[CNCAP]))
    noise0 = camp[CAMB] + camp[CREAD] ** 2
    den = np.sqrt(nsig + noise0)
    snr0 = np.where(den > 0, nsig / np.where(den > 0, den, 1.0) * sq, 0.0)
    pd0 = _pd_from_snr_np(snr0, npx, camp[CTH], camp[CS], camp[CN50])
    need = (pd0 >= pd_floor) | bool(force_b)
    B = np.zeros(len(rc))
    if sigma > 0 and omega > 0:
        qu, qw = gauss_legendre_01(n_quad)
        ux, uy = dxc / rc, dyc / rc
        for l in range(lights.shape[0]):
            lx, ly, aim, th, i0, lc = lights[l]
            lc = int(lc)
            px, py = lx - cx, ly - cy
            tp = px * ux + py * uy
            dperp = np.abs(px * uy - py * ux)
            t0 = np.clip(tp, 0.0, rc)
            scale = np.where(tp < 0, np.hypot(dperp, tp), np.where(tp > rc, np.hypot(dperp, tp - rc), dperp))
            scale = np.maximum(scale, 1e-6)
            Bl = np.zeros(len(rc))
            for (seg_t0, D, sgn) in ((t0, rc - t0, 1.0), (t0, t0, -1.0)):
                lam = np.log1p(np.where(D > 0, D, 0.0) / scale)
                for k in range(len(qu)):
                    tau = scale * (np.exp(lam * qu[k]) - 1.0)
                    jac = (tau + scale) * lam * qw[k]
                    t = seg_t0 + sgn * tau
                    ok = (D > 0) & (t > 0) & (t < rc)
                    x = cx + t * ux
                    y = cy + t * uy
                    if use_los and lc >= 0:
                        jj = np.floor(x / h).astype(np.int64)
                        ii = np.floor(y / h).astype(np.int64)
                        inb = (ii >= 0) & (jj >= 0) & (ii < ny) & (jj < nx)
                        f = np.where(inb, ii * nx + jj, 0)
                        ok &= inb & (((los[lc, f >> 3] >> (f & 7)) & 1) > 0)
                    dx, dy = x - lx, y - ly
                    rl = np.maximum(np.hypot(dx, dy), 1e-9)
                    psi = np.abs(_wrap_np(np.arctan2(dy, dx) - aim))
                    T = _beam_T_np(psi, rl, th, sigma, cq, phi2)
                    cosg = (dx / rl) * (-ux) + (dy / rl) * (-uy)
                    d = 1 + g * g - 2 * g * cosg
                    p = (1 - g * g) / (4 * np.pi * d * np.sqrt(d))
                    if beta > 0.0:
                        d2 = 1 + g2 * g2 + 2 * g2 * cosg
                        p = (1 - beta) * p + beta * (1 - g2 * g2) / (4 * np.pi * d2 * np.sqrt(d2))
                    if ms_blk is None:
                        B += np.where(ok & need, jac * sigma * omega * p * i0 * T * np.exp(-cq * t) / rl ** 2, 0.0)
                    else:
                        Bl += np.where(ok & need, jac * sigma * omega * p * i0 * T * np.exp(-cq * t) / rl ** 2, 0.0)
            if ms_blk is not None:
                B += Bl * _mscal.factors(ms_blk, sigma * rc, 0.0, sigma * dperp, tp / rc, th)[1]
        B *= camp[CK]
    B = np.where(need, B + glow, 0.0)
    den = np.sqrt(nsig + B + noise0)
    snr = np.where(den > 0, nsig / np.where(den > 0, den, 1.0) * sq, 0.0)
    pd = _pd_from_snr_np(snr, npx, camp[CTH], camp[CS], camp[CN50])
    if camp[CCTH] > 0:
        tot = nsig + B + camp[CAMB]
        c = np.where(tot > 0, nsig / np.where(tot > 0, tot, 1.0), 0.0)
        z0 = _ncdf_np(-camp[CCTH] / camp[CCS])
        pd = pd * np.maximum((_ncdf_np((c - camp[CCTH]) / camp[CCS]) - z0) / (1 - z0), 0.0)
    pd = np.where(need, pd, 0.0)
    snr = np.where(need, snr, snr0)
    if back.any():
        pd, snr, nsig, B = (np.where(back, 0.0, v) for v in (pd, snr, nsig, B))
    return CameraOut(pd, snr, nsig, B)


# ==========================================================================================================
# AIRFIX: partial occlusion (canopy visible fractions) and drone altitude (3-D camera / light geometry)
# ==========================================================================================================
# 3-D light array columns (altitude mode): position, unit beam axis, half-angle, I0, robot cell
L3X, L3Y, L3Z, L3AX, L3AY, L3AZ, L3TH, L3I0, L3CELL = range(9)
NL3COL = 9


@nb.njit(cache=True)
def _camera_pd_kernel_v(cx, cy, cells_xy, cells_idx, lights, los, use_los, h, nx, ny, med, camp, tgt, qu, qw,
                        pd_floor, force_b, vc, vl):
    M = cells_xy.shape[0]
    pd = np.zeros(M)
    snr = np.zeros(M)
    ns = np.zeros(M)
    bb = np.zeros(M)
    for m in range(M):
        p, s, n_, b_ = _pd_one_v(cx, cy, cells_xy[m, 0], cells_xy[m, 1], cells_idx[m], lights, los, use_los, h,
                                 nx, ny, med, camp, tgt, qu, qw, pd_floor, force_b, vc[m], vl[m])
        pd[m] = p
        snr[m] = s
        ns[m] = n_
        bb[m] = b_
    return pd, snr, ns, bb


@nb.njit(cache=True)
def camera_fov_pd_vis(ci, cj, cx, cy, aim, half_fov, offsets, off_ang, lights, los, occ_flat, h, nx, ny, med, camp,
                      tgt, qu, qw, pd_floor, vis, vl, out_idx, out_pd):
    """camera_fov_pd with a per-cell visible fraction vis (flat, e.g. nadir canopy transmission): v_cam = vis[y];
    v_light = 1 for a light on the camera's robot (same cell), vis[y] for a separated light. vl: scratch (L,)."""
    n = fov_cells(ci, cj, aim, half_fov, offsets, off_ang, los, occ_flat, nx, ny, out_idx)
    cc = ci * nx + cj
    L = lights.shape[0]
    for m in range(n):
        f = out_idx[m]
        v = vis[f]
        for l in range(L):
            vl[l] = 1.0 if int(lights[l, LCELL]) == cc else v
        yx = (f % nx + 0.5) * h
        yy = (f // nx + 0.5) * h
        p, s, n_, b_ = _pd_one_v(cx, cy, yx, yy, f, lights, los, True, h, nx, ny, med, camp, tgt, qu, qw,
                                 pd_floor, False, v, vl[:L])
        out_pd[m] = p
    return n


@nb.njit(cache=True)
def sonar_fov_pd_vis(ci, cj, aim, half_fov, offsets, off_ang, off_dist, los, occ_flat, nx, ny, r_max, r50, slope,
                     pd_max, vis, out_idx, out_pd):
    """sonar_fov_pd x visible fraction vis[y] (radar through foliage in the sonar slot)."""
    n = sonar_fov_pd(ci, cj, aim, half_fov, offsets, off_ang, off_dist, los, occ_flat, nx, ny, r_max, r50, slope,
                     pd_max, out_idx, out_pd)
    for m in range(n):
        out_pd[m] *= vis[out_idx[m]]
    return n


@nb.njit(cache=True)
def _thermal_pd_r(rr, v, snr_scale, sigma_ir, size_fpx, n50, ncap, th, s):
    npx = (size_fpx / rr) ** 2 * v
    fill = npx if npx < 1.0 else 1.0
    neff = npx if npx > 1.0 else 1.0
    if neff > ncap:
        neff = ncap
    snr = snr_scale * math.exp(-sigma_ir * rr) * fill * math.sqrt(neff)
    return _pd_from_snr(snr, npx, th, s, n50)


@nb.njit(cache=True)
def thermal_fov_pd_vis(ci, cj, aim, half_fov, offsets, off_ang, off_dist, los, occ_flat, nx, ny, r_max, snr_scale,
                       sigma_ir, size_fpx, n50, ncap, th, s, vis, out_idx, out_pd):
    """thermal_fov_pd with pixels on target x visible fraction vis[y]."""
    c = ci * nx + cj
    n = 0
    full = half_fov >= math.pi
    for k in range(offsets.shape[0]):
        r = off_dist[k]
        if r > r_max:
            break
        i = ci + offsets[k, 0]
        j = cj + offsets[k, 1]
        if i < 0 or j < 0 or i >= ny or j >= nx:
            continue
        f = i * nx + j
        if occ_flat[f]:
            continue
        if not full and r > 0.0 and abs(_wrap(off_ang[k] - aim)) > half_fov:
            continue
        if los_get(los, c, f) == 0:
            continue
        rr = r if r > 0.1 else 0.1
        v = vis[f]
        out_idx[n] = f
        out_pd[n] = _thermal_pd_r(rr, v, snr_scale, sigma_ir, size_fpx, n50, ncap, th, s) if v > 0.0 else 0.0
        n += 1
    return n


# ---- slant view through a canopy layer (numba twin of lumen.world.air.slant_transmission) ---------------------
@nb.njit(cache=True)
def slant_vis(tau, nx, ny, h, sx, sy, sz, tx, ty, top, base, spc):
    """Visible fraction of the ground point (tx, ty) (a cell centre) from a sensor at (sx, sy, height sz) through a
    canopy layer [base, top] m whose nadir transmission per cell is tau (flat): optical depth
    sum_samples -ln(tau_c) / n / sin(elevation) over the part of the ray inside the layer (horizontal fractions
    [base/sz, top/sz] of the projected segment from the target end). sz <= top: layer clipped at the sensor."""
    if sz <= 0.0:
        return 1.0
    dx = sx - tx
    dy = sy - ty
    d = math.sqrt(dx * dx + dy * dy)
    if d < 1e-9:
        jt = int(math.floor(tx / h))
        it = int(math.floor(ty / h))
        if it < 0 or jt < 0 or it >= ny or jt >= nx:
            return 1.0
        t = tau[it * nx + jt]
        top_e = top if top < sz else sz
        if top_e <= base:
            return 1.0
        if t < 1e-6:
            t = 1e-6
        return math.exp(math.log(t) * (top_e - base) / (top - base))
    top_e = top if top < sz else sz
    if top_e <= base:
        return 1.0
    f0 = base / sz
    f1 = top_e / sz
    n = int(math.ceil((f1 - f0) * d / h * spc))
    if n < 2:
        n = 2
    sin_e = sz / math.sqrt(d * d + sz * sz)
    od = 0.0
    for k in range(n):
        fs = f0 + (k + 0.5) / n * (f1 - f0)
        jj = int(math.floor((tx + fs * dx) / h))
        ii = int(math.floor((ty + fs * dy) / h))
        if ii < 0:
            ii = 0
        if jj < 0:
            jj = 0
        if ii >= ny:
            ii = ny - 1
        if jj >= nx:
            jj = nx - 1
        t = tau[ii * nx + jj]
        if t < 1e-6:
            t = 1e-6
        if t > 1.0:
            t = 1.0
        od -= math.log(t)
    od = od / n * ((top_e - base) / (top - base)) / sin_e
    return math.exp(-od)


# ---- 3-D camera model (altitude mode) ------------------------------------------------------------------------
@nb.njit(cache=True, inline="always")
def _angle3(ax, ay, az, bx, by, bz):
    """Angle between two 3-D vectors (atan2 of |a x b| and a.b: accurate near 0 and pi)."""
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    return math.atan2(math.sqrt(cx * cx + cy * cy + cz * cz), ax * bx + ay * by + az * bz)


@nb.njit(cache=True)
def _backscatter_3d(cx, cy, cz, ux, uy, uz, t0, D, sgn, rc, lx, ly, lz, ax, ay, az, th, i0, sigma, omega, g, cq,
                    phi2, beta, g2, qu, qw, scale):
    """_backscatter_segment in 3-D (no LOS: altitude mode flies above every occluder)."""
    if D <= 0.0:
        return 0.0
    om_th = _omega_lookup(th) if phi2 > 0.0 else 1.0
    lam = math.log(1.0 + D / scale)
    acc = 0.0
    for k in range(qu.shape[0]):
        tau = scale * (math.exp(lam * qu[k]) - 1.0)
        jac = (tau + scale) * lam * qw[k]
        t = t0 + sgn * tau
        if t <= 0.0 or t >= rc:
            continue
        dx = cx + t * ux - lx
        dy = cy + t * uy - ly
        dz = cz + t * uz - lz
        rl = math.sqrt(dx * dx + dy * dy + dz * dz)
        if rl < 1e-9:
            rl = 1e-9
        psi = _angle3(dx, dy, dz, ax, ay, az)
        T = _beam_T(psi, rl, th, sigma, cq, phi2, om_th)
        cosg = (dx * (-ux) + dy * (-uy) + dz * (-uz)) / rl
        acc += jac * sigma * omega * _phase(cosg, g, beta, g2) * i0 * T * math.exp(-cq * t) / (rl * rl)
    return acc


@nb.njit(cache=True)
def _pd_one_3d(cx, cy, cz, yx, yy, lights3, vc, vl, med, camp, tgt, qu, qw, pd_floor, force_b):
    """Camera P_d of a ground target at (yx, yy, 0) seen from (cx, cy, cz) with 3-D lights (NL3COL rows): the
    _pd_one model with slant ranges and 3-D beam / phase / scattering angles (z = 0 and horizontal beam axes give
    _pd_one without LOS). Incidence 'panel' = horizontal up-facing panel (lying person). vc / vl as _pd_one_v."""
    if vc <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    sigma = med[0]
    omega = med[1]
    g = med[2]
    cq = med[3]
    phi2 = med[4]
    beta = 0.0
    g2 = 0.0
    if med.shape[0] >= 7:
        beta = med[5]
        g2 = med[6]
    k_cam = camp[CK]
    dxc = yx - cx
    dyc = yy - cy
    dzc = -cz
    r2c = math.sqrt(dxc * dxc + dyc * dyc + dzc * dzc)
    rc = r2c if r2c > 0.1 else 0.1
    E = 0.0
    Er = 0.0
    rho = tgt[TRHO]
    rg = tgt[TRETRO]
    cone = tgt[TCONE]
    mode = 0
    if tgt.shape[0] > TMODE:
        mode = int(tgt[TMODE])
    cosv = 1.0
    if mode == 2:
        cosv = cz / r2c if r2c > 1e-12 else 1.0
        if cosv <= 0.0:
            return 0.0, 0.0, 0.0, 0.0
    L = lights3.shape[0]
    for l in range(L):
        dx = yx - lights3[l, L3X]
        dy = yy - lights3[l, L3Y]
        dz = -lights3[l, L3Z]
        r1 = math.sqrt(dx * dx + dy * dy + dz * dz)
        rl = r1 if r1 > 0.1 else 0.1
        psi = _angle3(dx, dy, dz, lights3[l, L3AX], lights3[l, L3AY], lights3[l, L3AZ])
        om_th = _omega_lookup(lights3[l, L3TH]) if phi2 > 0.0 else 1.0
        e = lights3[l, L3I0] * _beam_T(psi, rl, lights3[l, L3TH], sigma, cq, phi2, om_th) / (rl * rl) * tgt[TCINC]
        if vl.shape[0] > 0:
            e *= vl[l]
        if mode == 1:
            ca = (dx * dxc + dy * dyc + dz * dzc) / (r1 * r2c) if r1 > 1e-12 and r2c > 1e-12 else 1.0
            E += e * lambert_sphere_phase(ca)
        elif mode == 2:
            ci = -dz / r1 if r1 > 1e-12 else 1.0
            if ci > 0.0:
                E += e * ci
        else:
            E += e
        if rg > 0.0:
            al = _angle3(-dx, -dy, -dz, -dxc, -dyc, -dzc)
            Er += e * math.exp(-(al / cone) ** 2)
    rad = rho * E / math.pi + rho * rg * Er / math.pi
    npx = (tgt[TSIZE] * camp[CFPX] / rc) ** 2 * cosv
    if vc != 1.0:
        npx *= vc
    fill = npx if npx < 1.0 else 1.0
    nsig = k_cam * rad * math.exp(-sigma * rc) * fill
    glow = k_cam * rad * fill * _glow_frac(rc, tgt[TSIZE], sigma, cq, phi2)
    neff = npx if npx > 1.0 else 1.0
    if neff > camp[CNCAP]:
        neff = camp[CNCAP]
    sq = math.sqrt(neff)
    noise0 = camp[CAMB] + camp[CREAD] * camp[CREAD]
    den = math.sqrt(nsig + noise0)
    snr0 = nsig / den * sq if den > 0.0 else 0.0
    pd0 = _pd_from_snr(snr0, npx, camp[CTH], camp[CS], camp[CN50])
    B = 0.0
    if pd0 < pd_floor and not force_b:
        return 0.0, snr0, nsig, B
    if sigma > 0.0 and omega > 0.0:
        ux = dxc / rc
        uy = dyc / rc
        uz = dzc / rc
        for l in range(L):
            lx = lights3[l, L3X]
            ly = lights3[l, L3Y]
            lz = lights3[l, L3Z]
            px = lx - cx
            py = ly - cy
            pz = lz - cz
            tp = px * ux + py * uy + pz * uz
            qx = px - tp * ux
            qy = py - tp * uy
            qz = pz - tp * uz
            dperp = math.sqrt(qx * qx + qy * qy + qz * qz)
            if tp < 0.0:
                t0 = 0.0
                scale = math.sqrt(dperp * dperp + tp * tp)
            elif tp > rc:
                t0 = rc
                scale = math.sqrt(dperp * dperp + (tp - rc) * (tp - rc))
            else:
                t0 = tp
                scale = dperp
            if scale < 1e-6:
                scale = 1e-6
            ax = lights3[l, L3AX]
            ay = lights3[l, L3AY]
            az = lights3[l, L3AZ]
            th = lights3[l, L3TH]
            i0 = lights3[l, L3I0]
            B += _backscatter_3d(cx, cy, cz, ux, uy, uz, t0, rc - t0, 1.0, rc, lx, ly, lz, ax, ay, az, th, i0,
                                 sigma, omega, g, cq, phi2, beta, g2, qu, qw, scale)
            B += _backscatter_3d(cx, cy, cz, ux, uy, uz, t0, t0, -1.0, rc, lx, ly, lz, ax, ay, az, th, i0,
                                 sigma, omega, g, cq, phi2, beta, g2, qu, qw, scale)
        B *= k_cam
    B += glow
    den = math.sqrt(nsig + B + noise0)
    snr = nsig / den * sq if den > 0.0 else 0.0
    pd = _pd_from_snr(snr, npx, camp[CTH], camp[CS], camp[CN50])
    if pd > 0.0:
        pd *= _contrast_gate(nsig, B + camp[CAMB], camp[CCTH], camp[CCS])
    return pd, snr, nsig, B


@nb.njit(cache=True)
def _camera_pd_3d_kernel(cx, cy, cz, cells_xy, lights3, med, camp, tgt, qu, qw, pd_floor, force_b, vc, vl):
    M = cells_xy.shape[0]
    pd = np.zeros(M)
    snr = np.zeros(M)
    ns = np.zeros(M)
    bb = np.zeros(M)
    for m in range(M):
        p, s, n_, b_ = _pd_one_3d(cx, cy, cz, cells_xy[m, 0], cells_xy[m, 1], lights3, vc[m], vl[m], med, camp,
                                  tgt, qu, qw, pd_floor, force_b)
        pd[m] = p
        snr[m] = s
        ns[m] = n_
        bb[m] = b_
    return pd, snr, ns, bb


def make_lights3(xs, ys, zs, axes, thetas, fluxes, cells=None) -> np.ndarray:
    """(L, NL3COL) 3-D light array; axes (L, 3) beam axis vectors (normalised here); fluxes in lm."""
    xs = np.atleast_1d(np.asarray(xs, float))
    L = xs.size
    out = np.zeros((L, NL3COL))
    out[:, L3X] = xs
    out[:, L3Y] = np.broadcast_to(np.asarray(ys, float), (L,))
    out[:, L3Z] = np.broadcast_to(np.asarray(zs, float), (L,))
    ax = np.broadcast_to(np.asarray(axes, float).reshape(-1, 3), (L, 3))
    ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
    out[:, L3AX:L3AZ + 1] = ax
    th = np.broadcast_to(np.asarray(thetas, float), (L,))
    out[:, L3TH] = th
    fl = np.broadcast_to(np.asarray(fluxes, float), (L,))
    out[:, L3I0] = [f / omega_cached(t) for f, t in zip(fl, th)]
    out[:, L3CELL] = -1 if cells is None else np.broadcast_to(np.asarray(cells, float), (L,))
    return out


def camera_pd_3d(cam_xyz, cells_xy, lights3, medium, camp, tgt, n_quad=16, pd_floor=1e-7, force_b=False,
                 vis_cam=None, vis_light=None) -> CameraOut:
    """Camera P_d of ground cells (M, 2) for a camera at (x, y, z) with 3-D lights (make_lights3); free space.
    vis_cam (M,) / vis_light (M, L): visible fractions (default 1)."""
    cells_xy = np.ascontiguousarray(np.atleast_2d(np.asarray(cells_xy, dtype=np.float64)))
    M = cells_xy.shape[0]
    lights3 = np.ascontiguousarray(np.asarray(lights3, dtype=np.float64).reshape(-1, NL3COL))
    vc = np.ones(M) if vis_cam is None else np.ascontiguousarray(np.asarray(vis_cam, float).reshape(M))
    vl = (np.ones((M, lights3.shape[0])) if vis_light is None else
          np.ascontiguousarray(np.asarray(vis_light, float).reshape(M, lights3.shape[0])))
    qu, qw = gauss_legendre_01(n_quad)
    out = _camera_pd_3d_kernel(float(cam_xyz[0]), float(cam_xyz[1]), float(cam_xyz[2]), cells_xy, lights3,
                               _as_medium(medium), np.asarray(camp, dtype=np.float64),
                               np.asarray(tgt, dtype=np.float64), qu, qw, float(pd_floor), bool(force_b), vc, vl)
    return CameraOut(*out)


@nb.njit(cache=True)
def _vis_at(vis_mode, tau, nx, ny, h, sx, sy, sz, f, top, base, spc):
    if vis_mode == 0:
        return 1.0
    if vis_mode == 1:
        return tau[f]
    return slant_vis(tau, nx, ny, h, sx, sy, sz, (f % nx + 0.5) * h, (f // nx + 0.5) * h, top, base, spc)


@nb.njit(cache=True)
def camera_alt_fov_pd(ci, cj, cz, r_fp, offsets, off_dist, occ_flat, h, nx, ny, lights3, med, camp, tgt, qu, qw,
                      pd_floor, vis_mode, tau, top, base, spc, vl, out_idx, out_pd):
    """Nadir camera at height cz above cell (ci, cj): ground cells within the footprint radius r_fp (= cz tan(fov/2)),
    slant-range 3-D model, visible fraction from vis_mode (0 none, 1 nadir tau, 2 slant through the canopy layer);
    a light on the camera's robot (same cell and height) gets v_light = 1, others their own visible fraction."""
    cx = (cj + 0.5) * h
    cy = (ci + 0.5) * h
    cc = ci * nx + cj
    L = lights3.shape[0]
    n = 0
    for k in range(offsets.shape[0]):
        if off_dist[k] > r_fp:
            break
        i = ci + offsets[k, 0]
        j = cj + offsets[k, 1]
        if i < 0 or j < 0 or i >= ny or j >= nx:
            continue
        f = i * nx + j
        if occ_flat[f]:
            continue
        vc = _vis_at(vis_mode, tau, nx, ny, h, cx, cy, cz, f, top, base, spc)
        out_idx[n] = f
        if vc <= 0.0:
            out_pd[n] = 0.0
            n += 1
            continue
        for l in range(L):
            if int(lights3[l, L3CELL]) == cc and abs(lights3[l, L3Z] - cz) < 1e-6:
                vl[l] = 1.0
            else:
                vl[l] = _vis_at(vis_mode, tau, nx, ny, h, lights3[l, L3X], lights3[l, L3Y], lights3[l, L3Z], f,
                                top, base, spc)
        p, s, n_, b_ = _pd_one_3d(cx, cy, cz, (j + 0.5) * h, (i + 0.5) * h, lights3, vc, vl[:L], med, camp, tgt,
                                  qu, qw, pd_floor, False)
        out_pd[n] = p
        n += 1
    return n


@nb.njit(cache=True)
def thermal_alt_fov_pd(ci, cj, cz, r_fp, r_max, offsets, off_dist, occ_flat, h, nx, ny, snr_scale, sigma_ir,
                       size_fpx, n50, ncap, th, s, vis_mode, tau, top, base, spc, out_idx, out_pd):
    """Nadir thermal imager at height cz: footprint r_fp, slant range r = sqrt(d^2 + cz^2) <= r_max, pixels on
    target x visible fraction."""
    cx = (cj + 0.5) * h
    cy = (ci + 0.5) * h
    n = 0
    for k in range(offsets.shape[0]):
        d = off_dist[k]
        if d > r_fp:
            break
        rr = math.sqrt(d * d + cz * cz)
        if rr > r_max:
            break
        i = ci + offsets[k, 0]
        j = cj + offsets[k, 1]
        if i < 0 or j < 0 or i >= ny or j >= nx:
            continue
        f = i * nx + j
        if occ_flat[f]:
            continue
        if rr < 0.1:
            rr = 0.1
        v = _vis_at(vis_mode, tau, nx, ny, h, cx, cy, cz, f, top, base, spc)
        out_idx[n] = f
        out_pd[n] = _thermal_pd_r(rr, v, snr_scale, sigma_ir, size_fpx, n50, ncap, th, s) if v > 0.0 else 0.0
        n += 1
    return n


@nb.njit(cache=True)
def sonar_alt_fov_pd(ci, cj, cz, r_fp, r_max, offsets, off_dist, occ_flat, h, nx, ny, r50, slope, pd_max, vis_mode,
                     tau, top, base, spc, out_idx, out_pd):
    """Downward radar (sonar slot) at height cz: footprint r_fp, slant range <= r_max, P_d(r) x visible fraction."""
    cx = (cj + 0.5) * h
    cy = (ci + 0.5) * h
    n = 0
    for k in range(offsets.shape[0]):
        d = off_dist[k]
        if d > r_fp:
            break
        rr = math.sqrt(d * d + cz * cz)
        if rr > r_max:
            break
        i = ci + offsets[k, 0]
        j = cj + offsets[k, 1]
        if i < 0 or j < 0 or i >= ny or j >= nx:
            continue
        f = i * nx + j
        if occ_flat[f]:
            continue
        v = _vis_at(vis_mode, tau, nx, ny, h, cx, cy, cz, f, top, base, spc)
        out_idx[n] = f
        out_pd[n] = pd_max / (1.0 + math.exp((rr - r50) / slope)) * v
        n += 1
    return n
