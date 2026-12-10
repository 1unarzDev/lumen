"""lumen/design/arrangement.py: the arrangement evaluator is the planner's table recipe, and lamp geometry matters."""
import jax.numpy as jnp
import numpy as np

from lumen.belief.model import MediumEst
from lumen.design import arrangement as A
from lumen.phys import camera
from lumen.plan import tables as TB
from lumen.platform import robot as RB
from lumen.platform import specs as P
from lumen.run import suites


def test_baseline_robot_equals_real_robot():
    a = A.rov_robot([(0.17, A.LAMP_Z, 1), (-0.17, A.LAMP_Z, 1)])
    b = suites.real_robot("rov")
    for x, y in zip(np.asarray(a.lamps.offset), np.asarray(b.lamps.offset)):
        np.testing.assert_allclose(x, y)
    np.testing.assert_allclose(np.asarray(a.lamp_flux), np.asarray(b.lamp_flux))
    np.testing.assert_allclose(np.asarray(a.cam.offset), np.asarray(b.cam.offset))


def test_eval_matches_plan_tables_build(monkeypatch):
    """origin="camera" reproduces plan/tables.build (range from the sensor since the W10 fix). The tables aim each lamp
    within its own pan/tilt limits (2026-12-06); these lamps are fixed, so that is aim="parallel". The evaluator scores
    the nominal grey target: compare with the table's grey-only pD (LUMEN_MODEL_OLD=colour; the default table pD is
    the expectation over the robot's colour prior, tests/test_robot_model.py) at the point turbidity (csig)."""
    monkeypatch.setenv("LUMEN_MODEL_OLD", "colour,csig")
    rob = A.rov_robot([(1.0, A.LAMP_Z, 1), (-1.0, A.LAMP_Z, 1)])
    slot = suites.real_suite("rov")[0]
    rs = RB.init_state(rob.hull, jnp.array([0.0, 0.0, A.Z_ROV]))
    med = MediumEst(jnp.float32(0.8), jnp.float32(1e-5), jnp.float32(0.001))
    hh = camera.fov(slot.spec)[0]
    tab = TB.build(slot, rob, rs, med, 1.0, False, 60.0, hh)
    shapes = jnp.asarray([A.C.BALL, A.C.PERSON])
    out = A.eval_caps(rob, jnp.float32(0.8), tab.r_grid, tab.a_grid, TB.LEVELS, shapes, aim="parallel",
                      origin="camera", tgt="seabed")
    np.testing.assert_allclose(np.asarray(out["p_det"]), np.asarray(tab.pd[shapes]), atol=1e-5)
    live = np.asarray(tab.pd[shapes]) > 1e-6        # p_attr is masked by p_det > 0, which float noise can flip
    np.testing.assert_allclose(np.asarray(out["p_shape"])[live], np.asarray(tab.p_shape[shapes])[live], atol=1e-5)


def test_offset_reduces_veil_and_raises_snr_in_turbid_water():
    lv = jnp.asarray([1.0])
    r = jnp.asarray([3.0])
    a = jnp.asarray([0.0])
    shp = jnp.asarray([A.C.BALL])
    snr = []
    for s in (0.17, 1.0):
        rob = A.rov_robot([(s, A.LAMP_Z, 1), (-s, A.LAMP_Z, 1)])
        o = A.eval_caps(rob, jnp.float32(0.8), r, a, lv, shp, aim="target", diag=True)
        snr.append(float(o["snr"][0, 0, 0, 0]))
    assert snr[1] > 2.0 * snr[0]


def test_r50_interpolation():
    r = np.array([1.0, 2.0, 3.0, 4.0])
    assert A.r50(r, [1.0, 0.8, 0.2, 0.0]) == 2.5
    assert A.r50(r, [0.1, 0.1, 0.1, 0.1]) == 0.0
    assert A.r50(r, [1.0, 1.0, 1.0, 0.9]) == 4.0


def test_variants_energy_bookkeeping():
    V = A.variants(s_grid=(0.5,))
    assert V["baseline"][1]["flux_lm"] == 3000.0
    assert V["one_0.5"][1]["flux_lm"] == 1500.0
    assert V["one2x_0.5"][1]["flux_lm"] == 3000.0
    assert abs(V["one2x_0.5"][1]["power_w"] - V["baseline"][1]["power_w"]) < 1e-6


def test_redetect_bt709_reproduces_camera():
    """camera.py now applies the BT.709 gate natively for the ROV camera (oetf=1)."""
    rob = A.rov_robot([(0.5, A.LAMP_Z, 1), (-0.5, A.LAMP_Z, 1)])
    args = (rob, jnp.float32(0.8), jnp.asarray(A.R_FINE[::10]), jnp.asarray([0.0, 0.3]), jnp.asarray([0.25, 1.0]),
            jnp.asarray([A.C.BALL, A.C.PERSON]))
    a = A.eval_caps(*args)
    b = A.eval_caps(*args, quant="bt709")
    np.testing.assert_allclose(np.asarray(b["p_det"]), np.asarray(a["p_det"]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(b["p_id"]), np.asarray(a["p_id"]), atol=1e-5)
