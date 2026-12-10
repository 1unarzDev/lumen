"""Micro-benchmark: camera capability evaluations per second, vmapped over N camera-target pairs (GPU if present).

    XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 .venv/bin/python tests/phys/bench_capability.py
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.25")

import jax
import jax.numpy as jnp
import numpy as np

from lumen.core.types import SensorPose, TargetPhys
from lumen.phys import camera as C
from lumen.phys import lamp as LP
from lumen.phys import medium as M


def make_batch(n, n_lamps=4, seed=0):
    rng = np.random.default_rng(seed)
    cam = rng.uniform(-5, 5, (n, 3)).astype(np.float32)
    yaw = rng.uniform(-np.pi, np.pi, n)
    R = np.zeros((n, 3, 3), np.float32)
    R[:, 0, 0] = np.cos(yaw); R[:, 1, 0] = np.sin(yaw)
    R[:, 0, 1] = -np.sin(yaw); R[:, 1, 1] = np.cos(yaw); R[:, 2, 2] = 1
    rr = rng.uniform(0.5, 8.0, n)
    off = rng.normal(0, 0.15, (n, 3))
    tgt = cam + (R[:, :, 0] + off) * rr[:, None]
    lp = cam[:, None, :] + rng.normal(0, 0.4, (n, n_lamps, 3))
    ax = tgt[:, None, :] - lp + rng.normal(0, 0.3, (n, n_lamps, 3))
    ax /= np.linalg.norm(ax, axis=-1, keepdims=True)
    specs = LP.stack([LP.LUMEN_R2] * n_lamps)
    lights = jax.vmap(lambda p, a: LP.lights_from(specs, p, a, jnp.ones(n_lamps), jnp.ones(n_lamps),
                                                  jnp.zeros(n_lamps, jnp.int32), jnp.ones(n_lamps)))(
        jnp.asarray(lp, jnp.float32), jnp.asarray(ax, jnp.float32))
    f = jnp.float32
    tp = TargetPhys(jnp.full(n, 0.5, f), jnp.full(n, 0.5, f), jnp.tile(jnp.array([0.6, 0.1, 0.05], f), (n, 1)),
                    jnp.full(n, 0.3, f), jnp.zeros(n, f), jnp.zeros(n, f), jnp.zeros(n, f), jnp.zeros(n, jnp.int32),
                    jnp.zeros(n, jnp.int32), jnp.zeros(n, jnp.int32))
    pose = SensorPose(jnp.asarray(cam), jnp.asarray(R))
    return pose, lights, jnp.ones((n, n_lamps), f), jnp.asarray(tgt, f), tp


def run(n=100_000, reps=5):
    spec = C.UW_LOWLIGHT_HD
    med = M.water_petzold("coastal")
    pose, lights, vis, tgt, tp = make_batch(n)
    f = jax.jit(jax.vmap(lambda p, l, v, x, t: C.capability(spec, p, l, v, x, t, med)))
    out = f(pose, lights, vis, tgt, tp)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(reps):
        out = f(pose, lights, vis, tgt, tp)
    jax.block_until_ready(out)
    dt = (time.perf_counter() - t0) / reps
    rate = n / dt
    print(f"device={jax.devices()[0]} n={n} lamps=4 bands=3: {dt * 1e3:.1f} ms/batch, {rate:.3e} capability evals/s, "
          f"finite={bool(jnp.all(jnp.isfinite(out.p_det)))}")
    return rate


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 100_000)
