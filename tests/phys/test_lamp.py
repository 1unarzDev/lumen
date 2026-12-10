from __future__ import annotations

import math
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.25")

import jax.numpy as jnp
import numpy as np
import pytest

from lumen.phys import lamp as LP
from lumen.phys import optics


def test_electrical_power_linear_in_level_and_duty():
    s = LP.LUMEN_R2
    assert float(LP.electrical_w(s, 1.0, 1.0)) == pytest.approx(15.0)
    assert float(LP.electrical_w(s, 0.5, 1.0)) == pytest.approx(7.5)
    assert float(LP.electrical_w(s, 1.0, 0.1)) == pytest.approx(1.5)
    assert float(LP.electrical_w(s, 0.0, 1.0)) == 0.0


def test_non_dimmable_searchlight_snaps_on_off():
    s = LP.ACR_RCL100
    assert float(LP.flux(s, 0.3)) == 0.0
    assert float(LP.flux(s, 0.7)) == pytest.approx(float(s.flux_lm_max))
    assert float(LP.electrical_w(s, 0.7)) == pytest.approx(42.0)


def test_strobe_has_no_overdrive_without_datasheet():
    s = LP.LUMEN_R2
    assert float(LP.flux(s, 1.0, duty=0.1)) == pytest.approx(1500.0)
    assert float(LP.strobe_duty(1 / 300, 30.0)) == pytest.approx(0.1)


def test_lights_from_shapes_and_medium_angles():
    specs = LP.stack([LP.LUMEN_R2, LP.SEALITE_SPHERE_5150])
    L = LP.lights_from(specs, jnp.zeros((2, 3)), jnp.array([[2.0, 0, 0], [0, 0, -1.0]]), jnp.array([1.0, 0.5]),
                       jnp.ones(2), jnp.array([0, 1]), jnp.ones(2), in_water=1.0)
    assert L.pos.shape == (2, 3) and L.flux_lm.shape == (2,)
    assert np.allclose(np.linalg.norm(np.array(L.axis), axis=1), 1.0)
    assert float(L.flux_lm[1]) == pytest.approx(4500.0)
    assert float(L.half_angle[1]) == pytest.approx(math.radians(42.5), rel=1e-5)
    assert float(LP.lights_power_w(specs, jnp.array([1.0, 0.5]), jnp.ones(2), jnp.ones(2))) == pytest.approx(55.0)


def test_sealite_peak_intensity_vs_measured_beam_chart():
    """Manual appendix C: 8,530 lm sample, 4,200 lux peak (at 1 m: cd), FWHP 88 deg. Gaussian beam model within 30 %."""
    i0 = float(optics.intensity0(8530.0, math.radians(44.0)))
    assert 0.7 * 4200 < i0 < 1.3 * 4200


def test_rcl100_peak_intensity_roundtrip():
    s = LP.ACR_RCL100
    assert float(optics.intensity0(s.flux_lm_max, s.half_air)) == pytest.approx(220000.0, rel=1e-4)


def test_glare_falls_with_angle_and_needs_lamp_in_view():
    cam = jnp.zeros(3)
    lp = jnp.array([[10.0, 0.0, 0.0]])
    ax = jnp.array([[-1.0, 0.0, 0.0]])          # pointing at the camera
    th = jnp.array([0.3])
    i0 = optics.intensity0(jnp.array([1500.0]), th)
    k = LP.lens_glare_k(0.02)
    vals = []
    for ang in (1.0, 3.0, 10.0):
        d = jnp.array([math.cos(math.radians(ang)), math.sin(math.radians(ang)), 0.0])
        vals.append(float(LP.glare_veil(cam, d, lp, ax, th, i0, jnp.ones(1), 0.0, 0.0, 0.0, k, 1e-3)))
    assert vals[0] > vals[1] > vals[2] > 0
    assert vals[0] / vals[1] == pytest.approx(9.0, rel=1e-3)          # 1 / theta^2
    d = jnp.array([1.0, 0.0, 0.0])
    assert float(LP.glare_veil(cam, d, lp, ax, th, i0, jnp.zeros(1), 0.0, 0.0, 0.0, k, 1e-3)) == 0.0


def test_glare_coefficient_matches_vgi_definition():
    k = LP.lens_glare_k(0.02, 30.0, 0.5)
    # numerically integrate k / theta^2 over a uniform field between 0.5 and 30 deg
    th = np.radians(np.linspace(0.5, 30.0, 200001))
    vgi = np.trapezoid(k / np.degrees(th) ** 2 * 2 * np.pi * np.sin(th), th)
    assert vgi == pytest.approx(0.02, rel=2e-2)          # definition uses the small-angle solid angle


def test_sea_glint_specular_geometry_and_sea_state():
    cam = jnp.array([0.0, 0.0, 3.0])
    lamp_pos = jnp.array([0.0, 0.0, 3.0])               # searchlight on the camera mast
    ax = jnp.array([1.0, 0.0, -1.0]) / math.sqrt(2.0)
    th = jnp.float32(math.radians(3.5))
    i0 = jnp.float32(220000.0)
    x = jnp.array([3.0, 0.0, 0.0])                      # where the beam hits the sea (45 deg down)
    calm = float(LP.sea_glint_luminance(x, cam, lamp_pos, ax, th, i0, 0.5, 0.0, 0.0, 0.0))
    rough = float(LP.sea_glint_luminance(x, cam, lamp_pos, ax, th, i0, 10.0, 0.0, 0.0, 0.0))
    assert rough > calm >= 0.0                          # back-reflection to a co-located camera needs steep facets
    # a camera at the mirror position sees a much stronger glint on calm water
    cam2 = jnp.array([6.0, 0.0, 3.0])
    mirror = float(LP.sea_glint_luminance(x, cam2, lamp_pos, ax, th, i0, 0.5, 0.0, 0.0, 0.0))
    assert mirror > 100 * rough
    assert float(LP.fresnel_unpolarized(1.0)) == pytest.approx(((1.34 - 1) / 2.34) ** 2, rel=1e-4)
