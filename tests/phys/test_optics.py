"""Parity of the JAX optics port with the numba F0 oracle (lumen/photometry/f0.py `camera_pd_3d`) on randomized
3-D scenes, contrast gate off, force_b on (shared physics: beam, 1/r^2, forward-scatter spread, single-scatter
backscatter, glow, incidence). Run in float32 (the GPU dtype)."""
from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.25")

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lumen.photometry import f0
from lumen.phys import optics

MEDIA = [  # (c, omega, g, beta, g2): Petzold clear / coastal / harbour, fog with Mie back lobe, smoke
    (0.151, 0.247, 0.92, 0.0, 0.0), (0.398, 0.551, 0.92, 0.0, 0.0), (2.19, 0.833, 0.92, 0.0, 0.0),
    (0.078, 0.999, 0.85, 0.014, 0.68), (0.039, 0.90, 0.60, 0.0, 0.0), (0.8, 0.72, 0.92, 0.0, 0.0)]


def _scene(rng, med):
    L = int(rng.integers(1, 4))
    cam = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.3, 3.0)])
    r = rng.uniform(0.5, 12.0) if med[0] < 1.0 else rng.uniform(0.3, 3.0)
    ang = rng.uniform(-math.pi, math.pi)
    tgt_xy = cam[:2] + np.array([math.cos(ang), math.sin(ang)]) * math.sqrt(max(r * r - cam[2] ** 2, 0.04))
    lp = cam[None, :] + rng.normal(0, 0.6, (L, 3))
    lp[:, 2] = np.maximum(lp[:, 2], 0.2)
    aim = np.array([tgt_xy[0], tgt_xy[1], 0.0])[None, :] - lp + rng.normal(0, 0.5, (L, 3))
    th = rng.uniform(math.radians(8), math.radians(65), L)
    flux = rng.uniform(300, 6000, L)
    return cam, tgt_xy, lp, aim, th, flux


@pytest.mark.parametrize("seed", range(6))
def test_parity_with_f0_camera_pd_3d(seed):
    rng = np.random.default_rng(1000 + seed)
    worst = {"nsig": 0.0, "B": 0.0, "snr": 0.0}
    for k in range(25):
        med = MEDIA[(seed + k) % len(MEDIA)]
        cam, tgt_xy, lp, aim, th, flux = _scene(rng, med)
        sphere = int(rng.integers(0, 2))
        rho = rng.uniform(0.05, 0.6)
        size = rng.uniform(0.3, 2.0)
        lights3 = f0.make_lights3(lp[:, 0], lp[:, 1], lp[:, 2], aim, th, flux)
        mv = f0.medium_vec(med[0], med[1], med[2], forward=True,
                           back_lobe=(med[3], med[4]) if med[3] > 0 else None)
        camd = {"k_cam": 363.0, "read_noise_e": 1.0, "f_px": 1223.0, "snr_th": 4.0, "snr_s": 1.0,
                "n50_px": 64.0, "n_cap": 64.0, "contrast_th": 0.0}
        camp = f0.camera_params(camd, ambient_e=0.0)
        tgt = (f0.target_params(rho, size_m=size, incidence="sphere") if sphere
               else f0.target_params(rho, size_m=size))
        ref = f0.camera_pd_3d(cam, np.array([tgt_xy]), lights3, mv, camp, tgt, force_b=True)
        f32 = jnp.float32
        out = jax.jit(optics.f0_pd_3d)(
            jnp.asarray(cam, f32), jnp.asarray(tgt_xy, f32), jnp.asarray(lp, f32),
            jnp.asarray(lights3[:, f0.L3AX:f0.L3AZ + 1], f32), jnp.asarray(th, f32),
            jnp.asarray(lights3[:, f0.L3I0], f32), f32(med[0]), f32(med[1]), f32(med[2]), f32(med[3]),
            f32(med[4]), jnp.asarray(camp[:8], f32), jnp.asarray(tgt[:5], f32), f32(sphere))
        pd, snr, nsig, B = [float(v) for v in out]
        for name, a, b in (("nsig", nsig, ref.n_sig[0]), ("B", B, ref.b[0]), ("snr", snr, ref.snr[0])):
            if abs(b) > 1e-20:
                worst[name] = max(worst[name], abs(a - b) / abs(b))
        assert abs(pd - ref.pd[0]) < 2e-3
    print(f"seed {seed} worst relative error: {worst}")
    assert worst["nsig"] < 1e-3 and worst["B"] < 1e-3 and worst["snr"] < 1e-3


def test_beam_flux_conservation():
    """Integral of the beam profile over the sphere equals the flux (Omega table consistency)."""
    for th_deg in (5.0, 20.0, 67.5):
        th = math.radians(th_deg)
        psi = np.linspace(0, math.pi, 20001)
        i0 = float(optics.intensity0(1000.0, th))
        tot = 2 * math.pi * np.trapezoid(i0 * np.exp(-optics.LN2 * (psi / th) ** 2) * np.sin(psi), psi)
        assert abs(tot - 1000.0) / 1000.0 < 2e-3


def test_backscatter_zero_without_medium_and_grows_with_c():
    cam = jnp.zeros(3)
    u = jnp.array([1.0, 0.0, 0.0])
    lp = jnp.array([[0.0, 0.3, 0.0]])
    ax = jnp.array([[1.0, 0.0, 0.0]])
    th = jnp.array([0.6])
    i0 = optics.intensity0(jnp.array([1500.0]), th)
    vals = []
    for c in (0.0, 0.2, 0.8):
        cq, phi2 = optics.forward_params(c, 0.8, 0.92, 0.0, 0.0)
        vals.append(float(optics.backscatter(cam, u, 5.0, lp, ax, th, i0, c, 0.8, 0.92, cq, phi2, 0.0, 0.0)))
    assert vals[0] == 0.0 and 0.0 < vals[1] < vals[2]
