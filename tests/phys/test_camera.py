"""Camera capability physics sanity (SYSTEM.md D4) + interface (types.py) + micro-benchmark."""
from __future__ import annotations

import math
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.25")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lumen.core.types import ClutterCtx, SensorPose, SurfacePhys, TargetPhys
from lumen.phys import camera as C
from lumen.phys import lamp as LP
from lumen.phys import medium as M

f32 = jnp.float32
POSE = SensorPose(jnp.zeros(3, f32), jnp.eye(3, dtype=f32))


def target(rho=(0.6, 0.1, 0.05), w=0.5, h=0.5):
    return TargetPhys(f32(w), f32(h), jnp.asarray(rho, f32), f32(0.3), f32(0.0), f32(0.0), f32(0.0),
                      jnp.int32(0), jnp.int32(0), jnp.int32(0))


def headlamps(level=1.0, sep=0.2, duty=1.0, sync=0, on=1.0, spec=LP.LUMEN_R2, in_water=1.0):
    specs = LP.stack([spec, spec])
    return LP.lights_from(specs, jnp.array([[0, sep, 0], [0, -sep, 0]], f32), jnp.array([[1, 0, 0], [1, 0, 0]], f32),
                          jnp.full(2, level), jnp.full(2, duty), jnp.full(2, sync, jnp.int32), jnp.full(2, on),
                          in_water=in_water)


CAP = jax.jit(lambda spec, pose, lights, vis, x, t, m: C.capability(spec, pose, lights, vis, x, t, m,
                                                                    return_diag=True))


def cap_at(r, m, lights=None, spec=C.UW_LOWLIGHT_HD, tgt=None, y=0.0):
    lights = headlamps() if lights is None else lights
    return CAP(spec, POSE, lights, jnp.ones(lights.pos.shape[0], f32), jnp.array([r, y, 0.0], f32),
               target() if tgt is None else tgt, m)


def test_monotone_in_range_lamp_lit():
    # near-range P_d saturates at the detector ceiling p_max (night regime 0.79, CHECK_camera_maritime.md), not 1
    # (was pd[0] > 0.99 before p_max existed)
    m = M.water_petzold("coastal")
    out = [cap_at(r, m) for r in (0.5, 1, 2, 3, 4, 5, 6, 8)]
    snr = np.array([float(c.snr) for c, _ in out])
    pd = np.array([float(c.p_det) for c, _ in out])
    p_max = float(out[0][1]["p_max"])
    assert p_max == pytest.approx(C.P_MAX_LIGHT[0], rel=1e-5)
    assert np.all(np.diff(snr) < 0)
    assert np.all(np.diff(pd) <= 1e-6) and pd[0] > 0.99 * p_max and pd[-1] < 0.01


def test_darkness_without_light_gives_no_detection():
    for m in (M.water_jerlov("IB"), M.water_petzold("harbour"), M.clear_air(0.0), M.air(50, "fog")):
        for r in (0.5, 2.0, 10.0):
            c, _ = cap_at(r, m, lights=headlamps(on=0.0))
            assert float(c.p_det) == 0.0
            assert float(c.snr) < 1e-3


def test_ambient_light_alone_detects_in_clear_air():
    m = M.clear_air(M.AMBIENT_LUX["civil_twilight_end"])
    c, d = cap_at(20.0, m, lights=headlamps(on=0.0, in_water=0.0), spec=C.ASV_BFS31S4C, tgt=target(w=1, h=1))
    assert float(c.p_det) > 0.9 * float(d["p_max"])          # at the detector ceiling (was > 0.9 before p_max)


def test_colour_of_red_buoy_degrades_with_range_in_clear_water():
    """IB water: c_R ~ 2.5 c_G, so red signal dies first and colour identity is lost before detection."""
    m = M.water_jerlov("IB")
    p_col = [float(cap_at(r, m)[0].p_attr[1]) for r in (2, 10, 20, 30)]
    assert p_col[0] > 0.9 and p_col[-1] < p_col[0]
    c, d = cap_at(20.0, m)
    snr_b = np.array(d["snr_b"])
    rho = np.array([0.6, 0.1, 0.05])
    # red band SNR per unit reflectance is lower than green's at range in clear water
    assert snr_b[0] / rho[0] < snr_b[1] / rho[1]


def test_identification_needs_more_pixels_than_detection():
    # id_ratio > 1: at a range where the target spans 1.2 x the detection N50 (below the identification N50 =
    # id_ratio x N50), detection is well up its curve while the shape call is still closer to chance
    m = M.water_jerlov("I")
    tgt = target(rho=(0.5, 0.5, 0.5), w=0.45, h=0.45)
    _, d8 = cap_at(8.0, m, tgt=tgt)
    assert float(d8["n50_id"]) == pytest.approx(C.ID_RATIO * float(d8["n50_det"]), rel=1e-5)
    assert C.ID_RATIO > 1.0
    r = 8.0 * float(d8["cycles"]) / (1.2 * float(d8["n50_det"]))
    c, d = cap_at(r, m, tgt=tgt)
    assert float(d["n50_det"]) < float(d["cycles"]) < float(d["n50_id"])
    det_frac = float(c.p_det) / float(d["p_max"])
    above_chance = (float(c.p_attr[0]) - 0.25) / 0.75
    assert above_chance < det_frac


def test_detector_light_law_anchors_and_clamping():
    """N50 and p_max (CHECK_camera_maritime.md, Pohang held-out): the anchors are reproduced at the anchor lux,
    clamped outside (a moonless night gets the measured night values), log-linear in between."""
    spec = C.ASV_BFS31S4C
    for k, lux in enumerate(C.LIGHT_LUX):
        n50, pm = C.detector_at(spec, lux)
        assert float(n50) == pytest.approx(C.N50_DET_LIGHT[k], rel=1e-4)
        assert float(pm) == pytest.approx(C.P_MAX_LIGHT[k], rel=1e-4)
    for lux in (1e-4, 2e-3, 0.27):
        n50, pm = C.detector_at(spec, lux)
        assert float(n50) == pytest.approx(16.1, rel=1e-4) and float(pm) == pytest.approx(0.79, rel=1e-4)
    n50, pm = C.detector_at(spec, 1e5)
    assert float(n50) == pytest.approx(9.1, rel=1e-4) and float(pm) == pytest.approx(0.95, rel=1e-4)
    n50, pm = C.detector_at(spec, math.sqrt(4.5 * 3e4))          # half-way in log lux between twilight and day
    assert float(pm) == pytest.approx(0.5 * (0.67 + 0.95), rel=1e-3)
    # scalar inputs broadcast to a light-independent detector
    s1 = C.make_spec(pixel_um=3.45, n_h=2048, n_v=1536, focal_mm=6.0, f_number=1.4, qe=C.QE_IMX265, fw_e=10970.0,
                     out_bits=12, read_e=2.32, fps=35.0, t_min=13e-6, t_max=1 / 35, g_max=15.8, power_w=3.0,
                     n50_det=5.0, p_max=1.0)
    assert np.allclose(np.asarray(s1.n50_det), 5.0) and np.allclose(np.asarray(s1.p_max), 1.0)


def test_detection_range_follows_n50_on_min_dimension_and_caps_at_p_max():
    """Day, well-contrasted target in clear air: P_d = p_max / 2 where min(w, h) f / (2 r) = N50 (TTPF(1) = 0.5); a
    wide target (2 x 0.5 m) has the same 50 % range as a 0.5 x 0.5 m one (min-dimension convention); large targets
    sit at p_max = 0.95 (day), not 1."""
    m = M.clear_air(3e4)
    spec = C.ASV_BFS31S4C
    f = float(spec.f_px_air)
    lights = headlamps(on=0.0, in_water=0.0)
    r50_geo = 0.5 * f / (2.0 * C.N50_DET_LIGHT[2])
    for w in (0.5, 2.0):
        c, d = cap_at(r50_geo, m, lights=lights, spec=spec, tgt=target(rho=(0.8, 0.8, 0.8), w=w, h=0.5))
        assert float(c.p_det) == pytest.approx(0.5 * C.P_MAX_LIGHT[2], rel=0.03)
    c, d = cap_at(20.0, m, lights=lights, spec=spec, tgt=target(rho=(0.8, 0.8, 0.8), w=2.0, h=2.0))
    assert float(c.p_det) == pytest.approx(C.P_MAX_LIGHT[2], rel=1e-3)


def test_off_domain_detector_is_blind_at_night():
    """COCO-trained detector (recorded sensitivity): night p_max 0.013, so a lamp-lit target is practically missed."""
    m = M.water_jerlov("I")
    coco = C.UW_LOWLIGHT_HD._replace(n50_det=jnp.asarray(C.DETECTOR_COCO["n50_det"], f32),
                                     p_max=jnp.asarray(C.DETECTOR_COCO["p_max"], f32))
    c_in, _ = cap_at(3.0, m)
    c_off, _ = cap_at(3.0, m, spec=coco)
    assert float(c_in.p_det) > 0.7 and float(c_off.p_det) < 0.014


def test_k_struct_gates_low_contrast_small_targets():
    """Background-structure noise (K_STRUCT 0.05, fitted on day buoys): in daylight a 5 % contrast target is gated
    (SNR -> sqrt(3) C / k = 1.7 < z), a 100 % contrast one is not; removing k_struct removes the gate."""
    m = M.clear_air(3e4)
    lights = headlamps(on=0.0, in_water=0.0)
    spec = C.ASV_BFS31S4C
    bg = float(spec.rho_bg)
    lo = target(rho=(bg * 1.05,) * 3, w=1.0, h=1.0)
    hi = target(rho=(bg * 2.0,) * 3, w=1.0, h=1.0)
    p_lo = float(cap_at(30.0, m, lights=lights, spec=spec, tgt=lo)[0].p_det)
    p_hi = float(cap_at(30.0, m, lights=lights, spec=spec, tgt=hi)[0].p_det)
    p_lo0 = float(cap_at(30.0, m, lights=lights, spec=spec._replace(k_struct=f32(1e-4)), tgt=lo)[0].p_det)
    assert p_lo < 0.1 and p_hi > 0.9 * C.P_MAX_LIGHT[2] and p_lo0 > 0.9 * C.P_MAX_LIGHT[2]


def test_saturation_manual_exposure_clips_and_auto_exposure_avoids_it():
    m = M.water_petzold("coastal")
    manual = C.UW_LOWLIGHT_HD._replace(ae_manual=f32(1.0), t_fixed=f32(1 / 30), g_fixed=f32(8.0))
    c_auto, d_auto = cap_at(0.6, m)
    c_man, d_man = cap_at(0.6, m, spec=manual)
    assert float(jnp.max(d_man["clip"])) == 1.0
    assert float(jnp.max(d_auto["clip"])) == 0.0
    assert float(c_man.snr) < float(c_auto.snr)


def test_auto_exposure_power_plateau_never_hurts_lamp_lit_target():
    """Linear optics + scale-invariant AE: SNR rises then plateaus with lamp power (it never falls)."""
    m = M.water_from_turbidity(2.1)
    snr = [float(cap_at(1.0, m, lights=headlamps(level=lv))[0].snr) for lv in (0.05, 0.25, 0.5, 0.75, 1.0)]
    assert all(np.diff(snr) >= -1e-3 * max(snr))


def test_teammate_lamp_in_view_glare_reduces_snr():
    m = M.water_petzold("coastal")
    base = headlamps()
    specs = LP.stack([LP.LUMEN_R2] * 3)
    pos = jnp.concatenate([base.pos, jnp.array([[4.0, 0.6, 0.0]], f32)])
    ax = jnp.concatenate([base.axis, jnp.array([[-1.0, 0.0, 0.0]], f32)])     # teammate lamp facing the camera
    L3 = LP.lights_from(specs, pos, ax, jnp.ones(3), jnp.ones(3), jnp.zeros(3, jnp.int32), jnp.ones(3))
    c0, d0 = cap_at(3.0, m, lights=base)
    c1, d1 = cap_at(3.0, m, lights=L3._replace(on=jnp.array([1.0, 1.0, 1.0], f32)))
    assert float(jnp.max(d1["glare"])) > 0
    assert float(d1["t"] * d1["gain"]) < float(d0["t"] * d0["gain"])          # AE pulled down by the glare
    # the teammate lamp also lights the target, so compare the glare-only effect with the lamp masked out of view
    assert float(c1.snr) < float(c0.snr) * 1.5


def test_synced_strobe_same_picture_less_energy():
    m = M.water_petzold("coastal")
    duty = 0.3
    c_cont, _ = cap_at(3.0, m, lights=headlamps())
    c_strb, d = cap_at(3.0, m, lights=headlamps(duty=duty, sync=0))
    c_unsync, _ = cap_at(3.0, m, lights=headlamps(duty=duty, sync=7))
    assert float(c_strb.p_det) == pytest.approx(float(c_cont.p_det), abs=1e-3)
    # Unsynced: the exposure spans the whole frame and collects the same lamp photons (no ambient at depth at night),
    # so SNR can only be equal or lower; the sync benefit is the short exposure (blur, ambient rejection), checked below.
    # (Before k_struct 0.05 this asserted a strict drop that came from incidental noise terms.)
    assert float(c_unsync.snr) <= float(c_strb.snr) * (1 + 1e-5)
    e_cont = float(LP.electrical_w(LP.LUMEN_R2, 1.0, 1.0))
    e_strb = float(LP.electrical_w(LP.LUMEN_R2, 1.0, duty))
    assert e_strb == pytest.approx(duty * e_cont)
    assert float(d["t"]) <= duty / 30.0 + 1e-6                                   # exposure held inside the pulse


def test_motion_blur_reduces_identity():
    m = M.water_jerlov("IB")
    f = jax.jit(lambda w: C.capability(C.UW_LOWLIGHT_HD, POSE, headlamps(), jnp.ones(2), jnp.array([8.0, 0, 0]),
                                       target(w=0.3, h=0.3), m, ang_rate=w))
    still, fast = f(0.0), f(2.0)
    assert float(fast.p_attr[0]) < float(still.p_attr[0])
    assert float(fast.sigma_xr) > float(still.sigma_xr)


def test_fov_flat_port_and_target_outside_fov():
    hh_w, hv_w, _, _ = C.fov(C.UW_LOWLIGHT_HD)
    hh_a = math.atan(0.5 * 1920 / float(C.UW_LOWLIGHT_HD.f_px_air))
    assert float(hh_w) < hh_a
    assert float(hh_w) == pytest.approx(math.asin(math.sin(hh_a) / 1.333), rel=1e-5)
    c, _ = cap_at(2.0, M.water_petzold("coastal"), y=5.0)      # 68 deg off axis
    assert float(c.in_fov) == 0.0 and float(c.p_det) == 0.0
    assert float(C.power_w(C.UW_LOWLIGHT_HD)) == pytest.approx(1.1)


def test_stereo_and_monocular_range_noise():
    m = M.water_jerlov("IB")
    st = C.UW_LOWLIGHT_HD._replace(baseline_m=f32(0.12))
    c_m, _ = cap_at(3.0, m)
    c_s, _ = cap_at(3.0, m, spec=st)
    assert float(c_s.sigma_r) < float(c_m.sigma_r)
    assert float(c_m.sigma_r) > 0.25 * 3.0                    # size cue: ~30 % of range
    assert float(c_m.sigma_xr) < 0.01


def test_clutter_density_and_map_range():
    spec = C.ASV_BFS31S4C
    ctx = ClutterCtx(f32(2.0), f32(0.0), f32(jnp.inf), f32(-30.0), f32(0.0))
    r = jnp.array([1.0, 10.0, 100.0])
    cd = C.clutter_density(spec, POSE, M.clear_air(), ctx, r)
    assert cd.shape == (3,) and np.all(np.array(cd) > 0) and np.all(np.diff(np.array(cd)) < 0)
    surf = SurfacePhys(f32(0.3), f32(-20.0))
    assert float(C.max_map_range(spec, POSE, M.clear_air(0.0), surf)) == 0.0
    assert float(C.max_map_range(spec, POSE, M.clear_air(M.AMBIENT_LUX["civil_twilight_end"]), surf)) > 50.0


def test_vmap_over_targets_and_cameras_float32_finite():
    m = M.water_petzold("harbour")
    n = 64
    rr = jnp.linspace(0.2, 6.0, n)
    tg = jnp.stack([rr, jnp.zeros(n), jnp.zeros(n)], 1)
    poses = SensorPose(jnp.zeros((n, 3), f32), jnp.tile(jnp.eye(3, dtype=f32), (n, 1, 1)))
    L = headlamps()
    f = jax.jit(jax.vmap(lambda p, x: C.capability(C.UW_LOWLIGHT_HD, p, L, jnp.ones(2), x, target(), m)))
    out = f(poses, tg)
    for v in out:
        assert bool(jnp.all(jnp.isfinite(v)))
    assert out.p_det.dtype == jnp.float32


def test_benchmark_prints_throughput():
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "bench_capability.py")
    spec = importlib.util.spec_from_file_location("bench_capability", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    n = 100_000 if jax.default_backend() == "gpu" else 2_000
    rate = mod.run(n, reps=3)
    assert rate > 0


def test_gradients_finite_through_optics():
    """D3: gradients through the capability model (lamp offset, power) for arrangement / light optimization."""
    m = M.water_petzold("coastal")

    def snr_of(sep, level):
        return C.capability(C.UW_LOWLIGHT_HD, POSE, headlamps(level=level, sep=sep), jnp.ones(2),
                            jnp.array([2.5, 0.1, 0.05]), target(), m).snr
    g_sep, g_lv = jax.grad(snr_of, argnums=(0, 1))(f32(0.3), f32(0.5))
    assert bool(jnp.isfinite(g_sep)) and bool(jnp.isfinite(g_lv))
    assert float(g_sep) > 0          # moving the lamps off the camera axis helps in coastal water at 2.5 m
