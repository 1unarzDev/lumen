"""Per-world true sensor parameters differ from the robot's nominal model (world.sens, gen.sens_bias): the world's
camera/thermal/sonar use nominal x multipliers drawn from each fit's uncertainty; the robot's tables keep nominal."""
import jax
import jax.numpy as jnp
import numpy as np

from lumen.platform import robot as R
from lumen.run.suites import real_robot, real_suite
from lumen.sense import measure as S
from lumen.world import gen


def test_draw_is_deterministic_in_range_and_leaves_other_draws_unchanged():
    for cfg in (gen.ASV_CFG, gen.ROV_CFG):
        a, b = gen.make_world(cfg, 7, t_max=60.0), gen.make_world(cfg, 7, t_max=60.0, sens_bias=False)
        np.testing.assert_array_equal(a.sens, gen.make_world(cfg, 7, t_max=60.0).sens)
        assert np.all(b.sens == 1.0)
        lo, hi = np.asarray(gen.SENS_LO), np.asarray(gen.SENS_HI)
        assert np.all((a.sens >= lo - 1e-6) & (a.sens <= hi + 1e-6))
        for x, y in zip(jax.tree.leaves(a._replace(sens=None)), jax.tree.leaves(b._replace(sens=None))):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    s = np.stack([gen.sens_bias(gen.ROV_CFG, k) for k in range(200)])
    assert s.std(0).min() > 0.02                                      # every multiplier actually varies


def test_camera_truth_uses_multipliers_and_none_equals_ones():
    cfg = gen.ROV_CFG
    w = gen.make_world(cfg, 1, t_max=60.0, c530=0.15)    # clear water: the camera sees 3 m with lamps
    robot = real_robot("rov")
    slot = [s for s in real_suite("rov") if s.module.__name__.endswith("camera")][0]
    # all targets alive, 3 m ahead (east, yaw 0) of the start pose, level with the camera
    tg = w.targets
    pos = np.asarray(tg.pos).copy()
    pos[:] = np.array([w.home[0] + 3.0, w.home[1], w.home[2] - 0.3], np.float32)   # level with the camera
    w = w._replace(targets=tg._replace(pos=pos, alive=np.ones_like(np.asarray(tg.alive))))
    ones = jax.tree.map(jnp.asarray, w._replace(sens=np.ones(6, np.float32)))
    none = jax.tree.map(jnp.asarray, w._replace(sens=None))
    worse = jax.tree.map(jnp.asarray, w._replace(sens=np.array([1.5, 0.88, 1.26, 1, 1, 1], np.float32)))
    sp1, sp0, spw = S.true_spec(slot, ones), S.true_spec(slot, none), S.true_spec(slot, worse)
    for a, b in zip(jax.tree.leaves(sp1), jax.tree.leaves(sp0)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b))
    assert np.all(np.asarray(spw.n50_det) > np.asarray(sp0.n50_det))
    assert np.all(np.asarray(spw.p_max) <= np.asarray(sp0.p_max))
    # a look through the full truth path: the worse camera detects no more often than nominal
    rs = R.init_state(robot.hull, w.home, yaw=0.0, key=jax.random.PRNGKey(0))
    rs = rs._replace(lamp_level=jnp.ones_like(rs.lamp_level))                    # lamps on (night)
    lights = S.robot_lights(robot, rs)
    look = jax.jit(lambda ww, k: S.look(slot, ww, robot, rs, lights, k, cfg))
    keys = jax.random.split(jax.random.PRNGKey(2), 64)
    n0 = sum(int(np.asarray(look(none, k).valid).sum()) for k in keys)
    nw = sum(int(np.asarray(look(worse, k).valid).sum()) for k in keys)
    assert n0 > 0 and nw <= n0
