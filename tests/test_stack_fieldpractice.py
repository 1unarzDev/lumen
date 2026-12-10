"""Field-practice stack: one try per contact, dwell at the standoff, look-range cap, ROV identification altitude
(docs/knowledge/RESEARCH_detect_far_identify_near.md)."""
import jax
import jax.numpy as jnp
import numpy as np

from lumen.baselines import field_practice as FP
from lumen.belief import model as M
from lumen.belief import pmb
from lumen.platform import robot as R
from lumen.run import suites
from lumen.run.episode import Ctx
from lumen.world import gen


def _setup(domain="asv", track_xy=(30.0, 36.0)):
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    bc = pmb.BeliefCfg()
    robot = suites.real_robot(domain)
    home = jnp.array([30.0, 30.0, 0.0 if domain == "asv" else -8.0])
    b = pmb.init(cfg, bc, M.MediumEst(c530=jnp.asarray(0.3), inv_vis=jnp.asarray(1e-3), ambient_lux=jnp.asarray(1e-3)))
    tr = b.tr
    tr = tr._replace(r=tr.r.at[0].set(0.9), x=tr.x.at[0, :2].set(jnp.asarray(track_xy)), label=tr.label.at[0].set(7))
    b = b._replace(tr=tr)
    rs = R.init_state(robot.hull, home, yaw=jnp.pi / 2, key=jax.random.PRNGKey(0))
    ctx = Ctx(h=cfg.h, home=home, is_asv=domain == "asv", cruise_z=home[2], box_origin=jnp.zeros(2),
              box_extent=jnp.array([100.0, 100.0]), tabs=(), alt=jnp.asarray(2.5))
    return b, rs, robot, ctx


def test_old_behaviour_retargets_unidentifiable_contact_forever():
    b, rs, robot, ctx = _setup()
    p = FP.FPParams(approach_r=6.0)
    st = FP.stack_init()
    rs = rs._replace(pos=jnp.array([30.0, 30.0, 0.0]))       # at the standoff (6 m short of the track)
    for i in range(10):
        b = b._replace(t=jnp.asarray(4.0 * (i + 1)))
        cmd, st = FP.scripted_stack(p, b, rs, robot, st, None, ctx)
    np.testing.assert_allclose(np.asarray(cmd.gaze[:2]), [30.0, 36.0], atol=1e-4)    # still staring at it


def test_giveup_after_dwell_then_explores():
    b, rs, robot, ctx = _setup()
    p = FP.FPParams(approach_r=6.0, giveup=True, dwell_s=5.0)
    st = FP.stack_init()
    rs = rs._replace(pos=jnp.array([30.0, 30.0, 0.0]))
    looked = []
    for i in range(4):
        b = b._replace(t=jnp.asarray(4.0 * (i + 1)))
        cmd, st = FP.scripted_stack(p, b, rs, robot, st, None, ctx)
        looked.append(bool(np.allclose(np.asarray(cmd.gaze[:2]), [30.0, 36.0], atol=1e-4)))
    # first decision starts the clock, dwell reaches 8 s >= 5 s at the third: tried, then never re-targeted
    assert looked[:2] == [True, True] and looked[3] is False
    assert int(st.tried[0]) == 7


def test_look_range_cap():
    b, rs, robot, ctx = _setup(track_xy=(30.0, 70.0))      # 40 m away
    st = FP.stack_init()
    cmd, _ = FP.scripted_stack(FP.FPParams(look_r_max=25.0), b, rs, robot, st, None, ctx)
    assert not np.allclose(np.asarray(cmd.gaze[:2]), [30.0, 70.0], atol=1e-3)
    cmd, _ = FP.scripted_stack(FP.FPParams(look_r_max=1e9), b, rs, robot, st, None, ctx)
    np.testing.assert_allclose(np.asarray(cmd.gaze[:2]), [30.0, 70.0], atol=1e-4)


def test_rov_identification_altitude_only_at_standoff():
    b, rs, robot, ctx = _setup("rov", track_xy=(30.0, 31.5))
    p = FP.FPParams(approach_r=1.5, id_alt=1.0)
    rs = rs._replace(pos=jnp.array([30.0, 30.0, -8.0]))     # at the standoff
    cmd, _ = FP.scripted_stack(p, b, rs, robot, FP.stack_init(), None, ctx)
    assert float(cmd.alt) == -1.0                            # policy's own set-point (runner: |alt|)
    rs = rs._replace(pos=jnp.array([30.0, 20.0, -8.0]))     # far: transit altitude (runner keeps ctx.alt)
    cmd, _ = FP.scripted_stack(p, b, rs, robot, FP.stack_init(), None, ctx)
    assert float(cmd.alt) > 0
