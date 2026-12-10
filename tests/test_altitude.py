import jax.numpy as jnp

from lumen.belief import model as M
from lumen.plan import tables as TB
from lumen.platform import robot as R
from lumen.run import suites


def test_turbid_water_prefers_lower_altitude_than_3_5_m():
    """Camera wants to fly low, sonar wants grazing height: in murky water (c 0.8 /m) the coverage-optimal altitude
    from the robot's own tables is below 3.5 m (measured 2026-12-06: 1.75 m 44.6 m^2 vs 3.5 m 16.6 m^2)."""
    suite, robot = suites.real_suite("rov"), suites.real_robot("rov")
    rs = R.init_state(robot.hull, jnp.array([40.0, 40.0, -8.0]))
    med = M.MediumEst(jnp.float32(0.8), jnp.float32(1e-5), jnp.float32(0.001))
    low = float(TB.coverage_score(TB.build_suite(suite, robot, rs, med, 1.0, False, 1.75)))
    high = float(TB.coverage_score(TB.build_suite(suite, robot, rs, med, 1.0, False, 3.5)))
    assert low > 1.5 * high


def test_belief_tables_follow_the_commanded_altitude_per_env():
    """LUMEN_TABS_CMD_ALT: an env whose policy set its own altitude (stack id_alt descent) gets the filter tables built
    at that altitude; the other envs keep the epoch's transit-altitude tables bit for bit."""
    import jax
    import numpy as np
    from lumen.run import runner
    suite, robot = suites.real_suite("rov"), suites.real_robot("rov")
    rs = R.init_state(robot.hull, jnp.array([40.0, 40.0, -8.0]))
    med = M.MediumEst(jnp.float32(0.8), jnp.float32(1e-5), jnp.float32(0.001))
    hi, lo = (TB.build_suite(suite, robot, rs, med, 1.0, False, a) for a in (1.75, 0.75))
    stack2 = lambda t: jax.tree.map(lambda x: jnp.stack([x, x]), t)
    out = runner.belief_tables(stack2(hi), stack2(lo), jnp.array([True, False]))
    for o, h, l in zip(jax.tree.leaves(out), jax.tree.leaves(hi), jax.tree.leaves(lo)):
        np.testing.assert_array_equal(np.asarray(o[0]), np.asarray(l))
        np.testing.assert_array_equal(np.asarray(o[1]), np.asarray(h))
    assert any(not np.array_equal(np.asarray(h), np.asarray(l)) for h, l in zip(jax.tree.leaves(hi), jax.tree.leaves(lo)))
    import os
    if os.environ.get("LUMEN_TABS_CMD_ALT", "0") != "1":
        assert not runner.TABS_CMD_ALT                                      # default: old behaviour
