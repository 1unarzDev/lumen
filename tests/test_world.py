import jax
import jax.numpy as jnp
import numpy as np

from lumen.world import gen, targets
from lumen.world.raycast import ray_first_hit, ray_pclear, ray_vis


def test_worlds_have_unknown_counts_and_free_home():
    counts = []
    for cfg in (gen.ASV_CFG, gen.ROV_CFG):
        for s in range(4):
            w = gen.make_world(cfg, s)
            n = int(w.targets.used.sum())
            counts.append(n)
            assert n >= 3
            i, j = int(w.home[1] / cfg.h), int(w.home[0] / cfg.h)
            assert not w.geom.occ[i, j]
    assert len(set(counts)) > 2          # count varies across worlds


def test_ray_blocked_by_obstacle_and_seabed():
    cfg = gen.ROV_CFG
    w = jax.tree.map(jnp.asarray, gen.make_world(cfg, 0))
    fields = jnp.stack([w.medium.c530, 1.0 / w.medium.vis_m])
    z = float(w.geom.floor[10, 10]) + 2.0
    p0 = jnp.array([5.0, 5.0, z])
    # into the seabed
    clear, _ = ray_vis(w.geom, fields, cfg.h, p0, jnp.array([20.0, 5.0, z - 10.0]), 160)
    assert clear == 0.0
    r, hit = ray_first_hit(w.geom, cfg.h, p0, jnp.array([0.0, 0.0, -1.0]), 20.0)
    assert bool(hit) and abs(float(r) - 2.0) < 0.3
    po = jnp.zeros(w.geom.occ.shape).at[:, 20].set(0.99)
    assert float(ray_pclear(po, cfg.h, p0.at[1].set(1.0), jnp.array([30.0, 1.0, z]))) < 0.05


def test_targets_move_and_births_appear():
    cfg = gen.ASV_CFG
    w = jax.tree.map(jnp.asarray, gen.make_world(cfg, 3, t_max=600.0))
    p0 = np.asarray(w.targets.pos)
    alive0 = int(w.targets.alive.sum())
    step = jax.jit(lambda w, k: targets.step(w, k, cfg))
    key = jax.random.PRNGKey(0)
    for _ in range(1200):
        key, k = jax.random.split(key)
        w = step(w, k)
    moved = np.linalg.norm(np.asarray(w.targets.pos) - p0, axis=1)[np.asarray(w.targets.used)]
    assert moved.max() > 1.0
    assert int((w.targets.alive | (w.targets.t_death < 1e9)).sum()) >= alive0
