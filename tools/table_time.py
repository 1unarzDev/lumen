"""Capability-table build time (compile + steady state) as the runner builds them: vmapped over E environments.
    python tools/table_time.py asv 32        (LUMEN_MODEL_OLD=blurw: without the rotation-rate axis)"""
import sys
import time

import jax
import jax.numpy as jnp

from lumen.belief import model as M
from lumen.plan import tables as TB
from lumen.platform import robot as R
from lumen.run import suites

dom, E = sys.argv[1], int(sys.argv[2])
is_asv = dom == "asv"
suite, robot = suites.real_suite(dom), suites.real_robot(dom)
rs = R.init_state(robot.hull, jnp.array([10.0, 10.0, 0.0 if is_asv else -5.0]))
rs = jax.tree.map(lambda x: jnp.broadcast_to(x, (E,) + jnp.shape(x)), rs)
med = M.MediumEst(jnp.full(E, 0.5), jnp.zeros(E), jnp.full(E, 0.01))
alt = jnp.full(E, TB.ROV_ALT)
f = jax.jit(jax.vmap(lambda r, m, a: TB.build_suite(suite, robot, r, m, 0.0 if is_asv else 1.0, is_asv, a)))
t0 = time.time()
jax.block_until_ready(f(rs, med, alt))
t1 = time.time()
for _ in range(3):
    jax.block_until_ready(f(rs, med, alt))
t2 = time.time()
print(f"tables {dom} E {E} model_old={M.model_env()['model_old']!r}: first call (compile + run) {t1 - t0:.1f} s, "
      f"steady {(t2 - t1) / 3:.3f} s per build, backend {jax.default_backend()}")
