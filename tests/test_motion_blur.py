"""Motion blur plumbing (2026-12-07): line-of-sight rate, camera angular velocity, truth and table use."""
import jax.numpy as jnp
import numpy as np

from lumen.platform import robot as R


def test_los_rate_rotation_translation_and_tracking():
    z3 = jnp.zeros(3)
    p = jnp.array([10.0, 0.0, 0.0])
    assert np.isclose(float(R.los_rate(jnp.array([0.0, 0.0, 1.0]), z3, z3, p, z3)), 1.0, atol=1e-5)
    assert np.isclose(float(R.los_rate(z3, z3, jnp.array([0.0, 2.0, 0.0]), p, z3)), 0.2, atol=1e-5)
    # translation along the line of sight does not move the image
    assert float(R.los_rate(z3, z3, jnp.array([3.0, 0.0, 0.0]), p, z3)) < 1e-6
    # a camera yawing at v/r to follow a crossing target sees no image motion (panning cancels blur)
    assert float(R.los_rate(jnp.array([0.0, 0.0, 0.1]), z3, z3, p, jnp.array([0.0, 1.0, 0.0]))) < 1e-6


def test_camera_omega_yaw_and_pan():
    from lumen.platform import specs as SP
    hull, cam = SP.hull_asv(), SP.mount(pan=(-1.0, 1.0), slew=1.0)
    st = R.init_state(hull, jnp.zeros(3))._replace(yaw_rate=jnp.asarray(0.5))
    w = R.camera_omega(st, cam, jnp.zeros(2), 0.0, 0.0, jnp.array([0.2, 0.0]))
    assert np.allclose(np.asarray(w), [0.0, 0.0, 0.7], atol=1e-5)
    w = R.camera_omega(st._replace(yaw_rate=jnp.asarray(0.0)), cam, jnp.zeros(2), 0.1, 0.0, jnp.zeros(2))
    assert np.isclose(float(jnp.linalg.norm(w)), 0.1, atol=1e-5)


def test_camera_slot_gets_blur_and_others_do_not():
    from lumen.run import suites
    from lumen.sense.measure import camera_blur_kw
    names = {sl.name: camera_blur_kw(sl) for sl in suites.real_suite("asv")}
    assert names.get("cam") is True
    assert not any(v for k, v in names.items() if k != "cam")
