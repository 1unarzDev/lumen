"""Camera-with-lights radiometry in JAX: a port of the 3-D F0 kernel (lumen/photometry/f0.py `_pd_one_3d`).

All functions are pure jax.numpy, written for ONE band, ONE camera ray and (where noted) ONE lamp, and vectorized by
the caller with jax.vmap (lamps, bands, cameras, targets). No Python control flow on traced values; float32-safe.

Physics (same as F0; see f0.py docstring for the derivation):
  beam        I(psi) = I0 f(psi/theta), f(u) = exp(-ln2 u^2), I0 = Phi / Omega(theta) (flux-conserving Gaussian spot,
              half power at the half-angle theta)
  transmission T(psi, r) = f(psi/th) e^{-c r} + (e^{-c_q r} - e^{-c r}) Omega(th)/Omega(th_e) f(psi/th_e)
              (forward-scattered light kept and spread over th_e^2 = th^2 + phi2 n/3; c_q = quasi-single-scattering
              extinction a + b Btilde(g), Gordon 1973; phi2 = 2(1 - g))
  irradiance  E = sum_l vis_l I0_l T_l / r_l^2 x incidence (const or Lambertian-sphere phase law)
  veil        B = int_0^R c omega p(cos gamma) I0 T(psi(x), r_l(x)) e^{-c_q t} / r_l(x)^2 dt   (single scattering of
              the lamp beam into the camera ray; Gauss-Legendre on a log map centred on the lamp's foot point)
  glow        k L_t fill (e^{-c_q r} - e^{-c r}) a^2 / (a^2 + phi2 n/3), a = size / 2r (blurred target light on its
              own pixels; background, not signal)
Phase function: HG(g) or two-term HG (1 - beta) HG(g) + beta HG(-g2): fog glory back lobe, and (W8) water, where
medium.py fits (g, beta, g2) = (0.94, 0.0043, 0.55) to Petzold's coastal/harbour VSFs at 60-180 deg (HG(0.92) was
2x low near 180 deg). The forward model (beam spread, glow: phi2 = 2 (1 - g)) uses only g.

Units: lumens, lux, cd/m^2; c in 1/m. A "k" factor converts cd/m^2 of scene radiance to electrons (camera.py).
The F0 multiple-scattering correction (mscal.py) applies only to F0's 2-D kernels, not to `_pd_one_3d`, and is
off by default there; it is not ported (see the module note in camera.py and W2 note).
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

LN2 = math.log(2.0)
N_QUAD = 16

# Omega(theta) table: integral over the sphere of f(psi/theta) (sr), log-spaced theta (identical grid to f0.py so the
# parity test compares like with like).
_OM_LO, _OM_HI, _OM_N = -7.0, math.log(20.0), 600


def _omega_table_np() -> np.ndarray:
    th = np.exp(np.linspace(_OM_LO, _OM_HI, _OM_N))
    psi = np.linspace(0.0, math.pi, 8001)
    sp = np.sin(psi)
    tab = np.empty(_OM_N)
    for k, t in enumerate(th):
        if t < 0.02:
            tab[k] = math.pi * t * t / LN2
        else:
            tab[k] = 2.0 * math.pi * np.trapezoid(np.exp(-LN2 * (psi / t) ** 2) * sp, psi)
    return tab


OMEGA_TAB_NP = _omega_table_np()
OMEGA_TAB = jnp.asarray(OMEGA_TAB_NP, dtype=jnp.float32)
_QX, _QW = np.polynomial.legendre.leggauss(N_QUAD)
QU = jnp.asarray(0.5 * (_QX + 1.0), dtype=jnp.float32)
QW = jnp.asarray(0.5 * _QW, dtype=jnp.float32)


def omega(theta):
    """Omega(theta) (sr) by linear interpolation in log(theta) on the table (small-angle closed form below)."""
    theta = jnp.maximum(theta, 1e-6)
    x = (jnp.log(theta) - _OM_LO) / (_OM_HI - _OM_LO) * (_OM_N - 1)
    k = jnp.clip(jnp.floor(x), 0, _OM_N - 2).astype(jnp.int32)
    f = x - k
    v = OMEGA_TAB[k] * (1.0 - f) + OMEGA_TAB[k + 1] * f
    v = jnp.where(x <= 0.0, jnp.pi * theta * theta / LN2, v)
    return jnp.where(x >= _OM_N - 1, OMEGA_TAB[-1], v)


def intensity0(flux_lm, half_angle):
    """Peak intensity (cd) of the flux-conserving Gaussian beam."""
    return flux_lm / omega(half_angle)


def hg(cosg, g):
    d = 1.0 + g * g - 2.0 * g * cosg
    return (1.0 - g * g) / (4.0 * jnp.pi * d * jnp.sqrt(d))


def phase(cosg, g, beta, g2):
    """HG(g), or (1 - beta) HG(g) + beta HG(-g2) (beta = 0 gives HG exactly)."""
    return (1.0 - beta) * hg(cosg, g) + beta * hg(cosg, -g2)


def hg_back_fraction(g):
    """Fraction of HG(g) scattering into the back hemisphere, Btilde(g) (0.5 at g = 0)."""
    gs = jnp.where(jnp.abs(g) < 1e-6, 1e-6, g)
    v = (1.0 - gs) / (2.0 * gs) * ((1.0 + gs) / jnp.sqrt(1.0 + gs * gs) - 1.0)
    return jnp.where(jnp.abs(g) < 1e-6, 0.5, v)


def forward_params(c, omega_, g, beta, g2):
    """(c_q, phi2) of the forward-scatter model (f0.medium_vec(..., forward=True)); c = 0 gives (0, 0)."""
    b = c * omega_
    bt = (1.0 - beta) * hg_back_fraction(g) + beta * (1.0 - hg_back_fraction(g2))
    cq = c - b * (1.0 - bt)
    phi2 = jnp.where(c > 0.0, 2.0 * (1.0 - g), 0.0)
    return jnp.where(c > 0.0, cq, c), phi2


def angle3(a, b):
    """Angle between 3-vectors (atan2 of |a x b| and a.b; accurate near 0 and pi)."""
    cr = jnp.cross(a, b)
    return jnp.arctan2(jnp.sqrt(jnp.sum(cr * cr) + 1e-30), jnp.dot(a, b))


def _n_fwd(x):
    """Mean number of forward scatterings given >= 1: x / (1 - e^{-x}) (-> 1 as x -> 0)."""
    xs = jnp.maximum(x, 1e-6)
    return jnp.where(x > 1e-6, xs / -jnp.expm1(-xs), 1.0)


def beam_T(psi, r, th, c, cq, phi2):
    """Beam transmission factor (I = I0 T at angle psi off axis, distance r): direct + spread forward scatter."""
    d = jnp.exp(-c * r)
    T = jnp.exp(-LN2 * (psi / th) ** 2) * d
    fs = jnp.exp(-cq * r) - d
    n = _n_fwd((c - cq) * r)
    te = jnp.sqrt(th * th + phi2 * n / 3.0)
    add = fs * omega(th) / omega(te) * jnp.exp(-LN2 * (psi / te) ** 2)
    on = (phi2 > 0.0) & (cq < c) & (fs > 0.0)
    return T + jnp.where(on, add, 0.0)


def glow_frac(r, size, c, cq, phi2):
    """Blurred own-target light landing on the target's pixels, as a fraction of its unscattered source radiance."""
    d = jnp.exp(-c * r)
    fs = jnp.exp(-cq * r) - d
    n = _n_fwd((c - cq) * r)
    at = 0.5 * size / r
    v = fs * at * at / (at * at + phi2 * n / 3.0 + 1e-30)
    return jnp.where((phi2 > 0.0) & (cq < c) & (fs > 0.0), v, 0.0)


def lambert_sphere_phase(cos_a):
    """(sin a + (pi - a) cos a) / pi: 1 at zero phase, 0 when the lit face is hidden."""
    ca = jnp.clip(cos_a, -1.0 + 1e-6, 1.0 - 1e-6)
    a = jnp.arccos(ca)
    return (jnp.sqrt(jnp.maximum(1.0 - ca * ca, 0.0)) + (jnp.pi - a) * ca) / jnp.pi


# --------------------------------------------------------------------------------------------- per-lamp terms
def lamp_irradiance(tgt, cam, lpos, laxis, th, i0, c, cq, phi2, sphere):
    """(irradiance (lux) at the target from one lamp, incidence factor). sphere = 1: Lambertian-sphere phase law at
    the lamp-target-camera phase angle; 0: constant incidence = 1. Distances floored at 0.1 m as in F0."""
    d = tgt - lpos
    r1 = jnp.sqrt(jnp.sum(d * d))
    rl = jnp.maximum(r1, 0.1)
    psi = angle3(d, laxis)
    e = i0 * beam_T(psi, rl, th, c, cq, phi2) / (rl * rl)
    dc = tgt - cam
    r2 = jnp.sqrt(jnp.sum(dc * dc))
    ca = jnp.where((r1 > 1e-12) & (r2 > 1e-12), jnp.dot(d, dc) / (r1 * r2 + 1e-30), 1.0)
    return e, jnp.where(sphere > 0.5, lambert_sphere_phase(ca), 1.0)


def retro_weight(tgt, cam, lpos, cone):
    """Retroreflector angular law exp(-(alpha/cone)^2), alpha = angle at the target between lamp and camera."""
    al = angle3(lpos - tgt, cam - tgt)
    return jnp.exp(-(al / cone) ** 2)


def backscatter_lamp(cam, u, R, lpos, laxis, th, i0, c, omega_, g, cq, phi2, beta, g2):
    """Single-scatter veil radiance (cd/m^2, before the camera k factor) along the ray cam + t u, t in (0, R), from
    one lamp. Two log-mapped Gauss-Legendre segments centred on the lamp's foot point (F0 `_backscatter_3d`)."""
    p = lpos - cam
    tp = jnp.dot(p, u)
    q = p - tp * u
    dperp = jnp.sqrt(jnp.sum(q * q) + 1e-18)
    t0 = jnp.clip(tp, 0.0, R)
    scale = jnp.where(tp < 0.0, jnp.sqrt(dperp * dperp + tp * tp),
                      jnp.where(tp > R, jnp.sqrt(dperp * dperp + (tp - R) ** 2), dperp))
    scale = jnp.maximum(scale, 1e-6)
    om_th = omega(th)

    def seg(D, sgn):
        lam = jnp.log1p(jnp.maximum(D, 0.0) / scale)
        tau = scale * (jnp.exp(lam * QU) - 1.0)                      # [Q]
        jac = (tau + scale) * lam * QW
        t = t0 + sgn * tau
        ok = (D > 0.0) & (t > 0.0) & (t < R)
        x = cam[None, :] + t[:, None] * u[None, :] - lpos[None, :]    # [Q, 3]
        rl = jnp.maximum(jnp.sqrt(jnp.sum(x * x, axis=1)), 1e-9)
        cr = jnp.cross(x, jnp.broadcast_to(laxis, x.shape))
        psi = jnp.arctan2(jnp.sqrt(jnp.sum(cr * cr, axis=1) + 1e-30), x @ laxis)
        dd = jnp.exp(-c * rl)
        T = jnp.exp(-LN2 * (psi / th) ** 2) * dd
        fs = jnp.exp(-cq * rl) - dd
        n = _n_fwd((c - cq) * rl)
        te = jnp.sqrt(th * th + phi2 * n / 3.0)
        add = fs * om_th / omega(te) * jnp.exp(-LN2 * (psi / te) ** 2)
        T = T + jnp.where((phi2 > 0.0) & (cq < c) & (fs > 0.0), add, 0.0)
        cosg = -(x @ u) / rl
        val = jac * c * omega_ * phase(cosg, g, beta, g2) * i0 * T * jnp.exp(-cq * t) / (rl * rl)
        return jnp.sum(jnp.where(ok, val, 0.0))

    out = seg(R - t0, 1.0) + seg(t0, -1.0)
    return jnp.where((c > 0.0) & (omega_ > 0.0), out, 0.0)


def backscatter(cam, u, R, lights_pos, lights_axis, th, i0, c, omega_, g, cq, phi2, beta, g2):
    """Sum of `backscatter_lamp` over the lamp slots ([L] arrays; i0 = 0 for off/occluded lamps)."""
    f = jax.vmap(backscatter_lamp, in_axes=(None, None, None, 0, 0, 0, 0, None, None, None, None, None, None, None))
    return jnp.sum(f(cam, u, R, lights_pos, lights_axis, th, i0, c, omega_, g, cq, phi2, beta, g2))


def target_radiance(tgt, cam, lights_pos, lights_axis, th, i0, vis, c, cq, phi2, rho, retro, cone, sphere):
    """(E lux at the target from all lamps incl. incidence, L_t = rho E / pi + retro lobe) for one band."""
    fe = jax.vmap(lamp_irradiance, in_axes=(None, None, 0, 0, 0, 0, None, None, None, None))
    e_l, inc = fe(tgt, cam, lights_pos, lights_axis, th, i0, c, cq, phi2, sphere)
    e_l = e_l * vis
    fr = jax.vmap(retro_weight, in_axes=(None, None, 0, None))
    er = jnp.sum(e_l * fr(tgt, cam, lights_pos, cone))
    E = jnp.sum(e_l * inc)
    return E, rho * E / jnp.pi + rho * retro * er / jnp.pi


# ----------------------------------------------------------------------------------- F0-faithful parity kernel
def _ncdf(z):
    return 0.5 * (1.0 + jax.scipy.special.erf(z / jnp.sqrt(2.0)))


def ttpf(n, n50):
    """Target transfer probability function (Johnson/NVESD form, as F0): (n/n50)^E / (1 + (n/n50)^E),
    E = 2.7 + 0.7 n/n50; saturates to 1 above n/n50 = 30."""
    q = jnp.maximum(n / jnp.maximum(n50, 1e-9), 0.0)
    qc = jnp.clip(q, 1e-12, 30.0)
    v = jax.nn.sigmoid((2.7 + 0.7 * qc) * jnp.log(qc))      # = a / (1 + a), a = q^E (overflow/grad safe)
    v = jnp.where(q <= 0.0, 0.0, v)
    return jnp.where(n50 <= 0.0, 1.0, jnp.where(q > 30.0, 1.0, v))


def pd_from_snr(snr, npx, th, s, n50):
    z0 = _ncdf(-th / s)
    p = (_ncdf((snr - th) / s) - z0) / (1.0 - z0)
    return jnp.where(p <= 0.0, 0.0, ttpf(npx, n50) * jnp.maximum(p, 0.0))


def f0_pd_3d(cam, tgt_xy, lights_pos, lights_axis, lights_th, lights_i0, c, omega_, g, beta, g2, camp, tgt,
             sphere):
    """JAX twin of f0._pd_one_3d with force_b=True and the contrast gate off (parity oracle).

    camp = (k_cam, read_e, ambient_e, f_px, snr_th, snr_s, n50, n_cap); tgt = (rho, retro, cone, size, c_inc).
    Returns (pd, snr, n_sig, B)."""
    cq, phi2 = forward_params(c, omega_, g, beta, g2)
    k_cam, read_e, amb_e, f_px, sth, ss, n50, ncap = [camp[i] for i in range(8)]
    rho, retro, cone, size, cinc = [tgt[i] for i in range(5)]
    tp = jnp.array([tgt_xy[0], tgt_xy[1], 0.0], dtype=cam.dtype)
    dcv = tp - cam
    r2c = jnp.sqrt(jnp.sum(dcv * dcv))
    rc = jnp.maximum(r2c, 0.1)
    E, rad = target_radiance(tp, cam, lights_pos, lights_axis, lights_th, lights_i0 * cinc,
                             jnp.ones(lights_pos.shape[0], cam.dtype), c, cq, phi2, rho, retro, cone, sphere)
    npx = (size * f_px / rc) ** 2
    fill = jnp.minimum(npx, 1.0)
    nsig = k_cam * rad * jnp.exp(-c * rc) * fill
    glow = k_cam * rad * fill * glow_frac(rc, size, c, cq, phi2)
    sq = jnp.sqrt(jnp.minimum(jnp.maximum(npx, 1.0), ncap))
    noise0 = amb_e + read_e * read_e
    u = dcv / rc
    B = k_cam * backscatter(cam, u, rc, lights_pos, lights_axis, lights_th, lights_i0, c, omega_, g, cq, phi2,
                            beta, g2) + glow
    den = jnp.sqrt(nsig + B + noise0)
    snr = jnp.where(den > 0.0, nsig / den * sq, 0.0)
    pd = pd_from_snr(snr, npx, sth, ss, n50)
    return pd, snr, nsig, B
