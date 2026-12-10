"""`still` (metric-validity arm, DATA_LOOP §2.3): builds through compare.method like every arm and runs one short
episode on the real suite and runner (the fresh-run path); it stays near home and keeps its lamp at full level."""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

from lumen.belief.pmb import BeliefCfg
from lumen.run import batch as B
from lumen.run import compare as CP
from lumen.run import suites
from lumen.run.runner import make_runner
from lumen.world import gen


def test_still_builds_and_runs_short_episode():
    domain, t_max = "asv", 12.0
    cfg = gen.ASV_CFG
    suite = suites.real_suite(domain)
    robot = suites.real_robot(domain)
    bc = BeliefCfg()
    pol, params, pinit = CP.method("still", domain, suite, bc, cfg, robot, t_max)
    ec = CP.episode_cfg("still", domain, t_max)
    f = make_runner(cfg, bc, ec, suite, pol, params, pinit)
    w = gen.make_world(cfg, 0, t_max=t_max)
    b, rs, trs = f(gen.stack([w]), robot, jax.vmap(jax.random.PRNGKey)(jnp.asarray([1000])))
    tr = jax.tree.map(lambda a: np.asarray(a)[0], trs)
    assert np.all(np.isfinite(tr.energy)) and tr.energy[-1] > 0
    home = np.asarray(w.home)
    assert np.max(np.linalg.norm(tr.rob_pos[:, :2] - home[:2], axis=-1)) < 5.0      # holds at home
    assert np.all(tr.lamp[1:] > 0.9)                                                # lamp at full level
    sc = B.score(tr, B.D0[domain], domain)
    assert np.isfinite(sc["auc"]) and np.isfinite(sc["GOSPA"])
