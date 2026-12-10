"""Planner predicted-vs-realised check (run/predcheck.py) and regime-map helpers (run/regime.py).

The diagnostic runner must execute the runner's episode (same pieces, same keys) and its truth pD must be the
probability measure.look draws detections with; the host-side calibration must flag a mis-calibrated bin."""
import jax
import jax.numpy as jnp
import numpy as np

from lumen.belief.pmb import BeliefCfg
from lumen.run import compare as CP
from lumen.run import predcheck as PC
from lumen.run import regime as RG
from lumen.run import suites
from lumen.run.runner import make_runner
from lumen.sense import measure as S
from lumen.platform import robot as R
from lumen.world import gen


def _steps(pred, real, n, r=5.0, sensor=0, ns=1):
    smp = {k: np.full(n, 0.5, np.float32) for k in PC.SAMPLE_KEYS}
    smp.update(pred_pd=np.full(n, pred, np.float32), r_horiz=np.full(n, r, np.float32),
               det=np.arange(n) < int(round(real * n)), tracked=np.zeros(n, bool), shape=np.zeros(n, np.int32),
               env=np.zeros(n, np.int64), tid=np.arange(n), alt_r=np.full(n, 2.5, np.float32),
               c_stir_r=np.zeros(n, np.float32), c_bel=np.full(n, 0.4, np.float32), lev=np.ones(n, np.float32),
               colour=np.zeros(n, np.int32), lux=np.full(n, 0.01, np.float32),
               dz_t=np.zeros(n, np.float32))
    return [[dict(smp=smp, sums={}, ep=0)] * ns]


class _Slot:
    name = "cam"


def test_calibration_flags_overprediction_with_enough_samples():
    steps = _steps(0.65, 0.2, 40) + _steps(0.25, 0.25, 40, r=1.5)
    cal = PC.calibration_rows(steps, (_Slot(),), "rov", [0])
    allr = [r for r in cal if r["group"] == "all"]
    assert len(allr) == 2
    flags = PC.summarize(cal, [], out=lambda *_: None)
    fl = [r for r in flags if r["group"] == "all"]
    assert len(fl) == 1 and abs(fl[0]["pred"] - 0.65) < 1e-6 and abs(fl[0]["realised"] - 0.2) < 1e-6
    few = PC.calibration_rows(_steps(0.65, 0.2, 20), (_Slot(),), "rov", [0])
    assert not [r for r in PC.summarize(few, [], out=lambda *_: None) if r["group"] == "all"]


def test_truth_pd_is_the_probability_look_draws_with():
    cfg = gen.ROV_CFG
    world = jax.tree.map(jnp.asarray, gen.make_world(cfg, 0, t_max=60))
    robot = suites.real_robot("rov")
    slot = suites.real_suite("rov")[0]
    T = world.targets
    nt = T.gid.shape[0]
    key = jax.random.PRNGKey(3)
    best = 0.0
    for i in np.nonzero(np.asarray(T.alive))[0][:4]:
        p_t = np.asarray(T.pos[i])
        rs = R.init_state(robot.hull, jnp.asarray(p_t + np.array([-2.5, 0.0, 0.3]), jnp.float32), yaw=0.0)
        rs = rs._replace(lamp_level=jnp.ones(R.NL))
        lights = S.robot_lights(robot, rs)
        d = S.look(slot, world, robot, rs, lights, key, cfg)
        tp = PC.truth_pd(slot, world, robot, rs, lights, cfg)
        u = jax.random.uniform(jax.random.split(key, 4)[0], tp["truth_pd"].shape)
        np.testing.assert_array_equal(np.asarray(d.valid[:nt]), np.asarray(u < tp["truth_pd"]))
        best = max(best, float(tp["truth_pd"][i]))
    assert best > 0.05


def test_diag_runner_executes_the_runners_episode():
    """Same worlds, keys and pieces: the diagnostic runner's trace equals run/runner.py's (guards against the copy
    drifting from the runner). Scheduler method, so the per-epoch prediction piece runs too."""
    domain, t_max = "asv", 8.0
    cfg = gen.ASV_CFG
    suite, robot, bc = suites.real_suite(domain), suites.real_robot(domain), BeliefCfg()
    pol, params, pinit = CP.method("lumen", domain, suite, bc, cfg, robot, t_max)
    ec = CP.episode_cfg("lumen", domain, t_max)
    worlds = gen.stack([gen.make_world(cfg, 5, t_max=t_max)])
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray([1005]))
    _, _, ref = make_runner(cfg, bc, ec, suite, pol, params, pinit)(worlds, robot, keys)
    pw = robot.hull.hotel_w + CP._device_w(suite, robot)
    out = PC.make_diag_runner(cfg, bc, ec, suite, pol, params, pinit, (pw, t_max))(worlds, robot, keys)
    tr = out["trace"]
    for k in ("rob_pos", "n_det", "n_fa", "pr_r", "goal_m", "energy"):
        np.testing.assert_allclose(np.asarray(getattr(tr, k)), np.asarray(getattr(ref, k)), rtol=0, atol=1e-6, err_msg=k)
    assert len(out["epochs"]) == 2 and len(out["steps"]) == 16
    assert all(bool(e["goal_pred"][0][0] == e["goal_exec"][0][0]) for e in out["epochs"])


def test_regime_bootstrap_and_pairing():
    rows = []
    for s in range(10):
        rows.append(dict(method="lumen", seed=s, stream=0, c530=0.4, auc=0.10 + 0.01 * s))
        rows.append(dict(method="hernandez", seed=s, stream=0, c530=0.4, auc=0.08 + 0.01 * s))
    rows.append(dict(method="lumen", seed=99, stream=0, c530=0.4, auc=5.0))       # unpaired: ignored
    d = RG.paired(rows, "lumen", "hernandez", {"c530": 0.4}, "auc")
    assert d.size == 10 and np.allclose(d, 0.02)
    m, lo, hi = RG.bootstrap_ci(d)
    assert abs(m - 0.02) < 1e-9 and abs(lo - 0.02) < 1e-9 and abs(hi - 0.02) < 1e-9
    assert len(RG.cells_of({"a": [1, 2], "b": [3, 4, 5]})) == 6
    assert RG.parse_axes("c530=0.4,1.5;ambient_lux=0.001", "rov") == {"c530": [0.4, 1.5], "ambient_lux": [0.001]}


def test_regime_world_overrides_keep_shapes():
    """One compiled runner serves every cell only if overrides change values, not shapes."""
    for domain, cells in (("rov", RG.cells_of(RG.AXES["rov"])), ("asv", RG.cells_of(RG.AXES["asv"]))):
        cfg = gen.ROV_CFG if domain == "rov" else gen.ASV_CFG
        sigs = set()
        for cell in (cells[0], cells[-1]):
            ov = {**cell, **RG.IMPLIED.get(domain, lambda c: {})(cell)}
            w = gen.make_world(cfg, 0, t_max=60, **ov)
            sigs.add(str(RG._sig(w)))
            if domain == "asv":
                assert np.isclose(float(w.medium.ambient_lux), cell["ambient_lux"])
                assert np.isclose(float(w.medium.vis_m.max()), cell["vis_m"])
            else:
                assert np.isclose(float(w.medium.c530.min()), cell["c530"], rtol=1e-3)
        assert len(sigs) == 1
