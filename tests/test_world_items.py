"""Truth-world items 2026-12-06: thruster-stirred sediment, camera false-alarm range, lidar false-alarm slots,
illuminant-biased colour errors, lit-harbour night."""
import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import poisson

from lumen.core.types import ClutterCtx, SensorPose
from lumen.phys import camera, lidar
from lumen.sense import colour as K
from lumen.sense import measure as S
from lumen.sense import medium_jax as MJ
from lumen.world import catalog as C
from lumen.world import gen
from lumen.world import sediment as SD


def test_thruster_sediment_is_local_decays_and_drifts_with_current():
    cfg = gen.ROV_CFG
    w = jax.tree.map(jnp.asarray, gen.make_world(cfg, 0))
    w = w._replace(medium=w.medium._replace(current=jnp.array([0.1, 0.0])))
    base = np.asarray(w.medium.c530)
    i, j = 80, 80
    fl = float(w.geom.floor[i, j])
    st = jax.jit(lambda w, p: SD.stir(w, p, cfg))
    high = w
    for _ in range(60):                                    # 30 s at 4 m altitude: above the wash height
        high = st(high, jnp.array([40.25, 40.25, fl + 4.0]))
    assert float(jnp.abs(high.medium.c_stir).max()) == 0.0
    for _ in range(60):                                    # 30 s at 0.5 m altitude
        w = st(w, jnp.array([40.25, 40.25, fl + 0.5]))
    cs = np.asarray(w.medium.c_stir)
    assert cs[i, j] > 1.0                                  # camera-blinding near the robot
    assert cs[i, j + 20] < 0.05 * cs[i, j]                 # local (10 m away)
    np.testing.assert_allclose(np.asarray(w.medium.c530), base + cs, atol=1e-4)
    x = (np.arange(cfg.nx) + 0.5) * cfg.h
    cx0, m0 = (cs.sum(0) * x).sum() / cs.sum(), cs.max()
    for _ in range(400):                                   # robot leaves (surface); 200 s later
        w = st(w, jnp.array([40.25, 40.25, -0.5]))
    cs2 = np.asarray(w.medium.c_stir)
    cx1 = (cs2.sum(0) * x).sum() / cs2.sum()
    assert cs2.max() < 0.8 * m0                            # settles / dilutes
    assert 15.0 < cx1 - cx0 < 25.0                         # advected 0.1 m/s x 200 s
    np.testing.assert_allclose(np.asarray(w.medium.c530), base + cs2, atol=1e-4)


def _cam_fa(domain, n=3000):
    from lumen.platform import robot as R
    from lumen.run.suites import real_robot, real_suite
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    w = jax.tree.map(jnp.asarray, gen.make_world(cfg, 1))
    robot = real_robot(domain)
    rs = R.init_state(robot.hull, w.home, yaw=jnp.pi / 2, key=jax.random.PRNGKey(0))
    slot = real_suite(domain)[0]
    pose = R.mount_pose(rs, robot.cam, jnp.zeros(2))
    f = jax.jit(jax.vmap(lambda k: S.false_alarms(slot, pose, pose, w, cfg, k, 0.0 if domain == "asv" else 1.0)))
    fa = f(jax.random.split(jax.random.PRNGKey(3), n))
    rr = np.linalg.norm(np.asarray(fa.pos) - np.asarray(pose.pos), axis=-1)
    return slot, np.asarray(fa.valid), rr


def test_camera_false_alarms_follow_detector_box_sizes_and_stay_outside_the_hull():
    slot, v, rr = _cam_fa("asv")
    spec = slot.spec
    # count = the detector's per-frame budget (not multiplied by a range integral)
    assert abs(v.sum(1).mean() - float(spec.fa_frame)) < 4 * math.sqrt(float(spec.fa_frame) / v.shape[0]) + 1e-3
    # range = class size / apparent size: between the smallest class at the largest box and the largest at the smallest
    hv = float(camera.fov(spec)[1])
    sz = [math.sqrt(s["width"] * s["height"]) for s in C.SHAPE_PHYS.values()]
    lo = min(sz) / (S.FA_Q_HI * 2 * math.tan(hv))
    hi = max(sz) / (S.FA_Q_LO * 2 * math.tan(hv))
    # range distribution checked on all slots (validity only gates the count)
    r_all = rr.ravel()
    assert r_all.min() >= max(S.R_HULL, lo * 0.99) and r_all.max() <= hi * 1.01 + 0.5
    assert lo < np.median(r_all) < hi
    _, v2, rr2 = _cam_fa("rov", 500)
    assert rr2.min() >= S.R_HULL


def test_lidar_fog_false_alarm_slots_do_not_bind():
    spec = lidar.vlp16()
    assert S.NF_BY_MODULE["lidar"] >= 40
    pose = SensorPose(jnp.array([0.0, 0.0, 1.0]), jnp.eye(3))
    hh, hv, rmin, rmax = lidar.fov(spec)
    r0 = max(float(rmin), 3.0, 0.1)                       # suites.LIDAR_CROP_ASV
    r = r0 * (float(rmax) / r0) ** np.linspace(0, 1, S.NR_GRID + 1)
    rc, dr = 0.5 * (r[1:] + r[:-1]), r[1:] - r[:-1]
    lam_max = 0.0
    for rain, sea in ((0.0, 0.0), (8.0, 2.0)):
        for V in (15, 20, 30, 44, 65, 80, 100, 110, 120, 150, 200):
            med = S.medium_from(0.0, 0.0, 1.0 / V, 0.01)
            ctx = ClutterCtx(sea_state=jnp.asarray(sea), rain_mm_h=jnp.asarray(rain), bottom_depth=jnp.asarray(1e3),
                             bottom_sb_db=jnp.asarray(-27.0), clutter_density=jnp.asarray(0.0),
                             speed_mps=jnp.asarray(1.0))
            lam = float(jnp.sum(lidar.clutter_density(spec, pose, med, ctx, jnp.asarray(rc)) * 2 * min(float(hh), np.pi)
                                * rc * dr))
            lam_max = max(lam_max, lam)
            assert poisson.sf(S.NF_BY_MODULE["lidar"], lam) < 1e-3        # P(N > slots)
    assert poisson.sf(S.NF, lam_max) > 0.9                                 # the old 8-slot cap bound in dense fog


def test_colour_errors_lean_toward_the_illuminant_only_when_ambient_lit():
    for cct in (2000.0, 4100.0):
        for t in range(C.N_COLOUR):
            p = np.asarray(K.wrong_colour_probs(t, K.ambient_rgb(cct), 0.0))
            np.testing.assert_allclose(p, np.where(np.arange(C.N_COLOUR) == t, 0.0, 1 / 6), atol=1e-6)
    # sodium-lit, ambient only: errors go to red/orange/yellow
    P = np.stack([np.asarray(K.wrong_colour_probs(t, K.ambient_rgb(2000.0), 1.0)) for t in range(C.N_COLOUR)])
    assert P[:, [C.RED, C.ORANGE, C.YELLOW]].sum(1).mean() > 0.75
    # turbid water, lamp off, 8 m deep: green ambient, red is reported green (crane-ml-e3 P1)
    m = MJ.water(1.5, 0.0)
    e = K.ambient_rgb(4100.0, 8.0, m.c, 0.1 + 0.5 * 1.5, m.omega)
    assert e[1] > e[0] and e[1] > e[2]
    assert float(K.wrong_colour_probs(C.RED, e, 1.0)[C.GREEN]) > 0.5
    # partly lamp-lit: the bias grows with the ambient share
    warm = [float(K.wrong_colour_probs(C.WHITE, K.ambient_rgb(2000.0), a)[jnp.array([C.RED, C.ORANGE, C.YELLOW])].sum())
            for a in (0.0, 0.5, 1.0)]
    assert warm[0] < warm[1] < warm[2]


def test_lit_harbour_night_option():
    lit, n = 0, 40
    for s in range(n):
        w = gen.make_world(gen.ASV_CFG, s)
        lux, cct = float(w.medium.ambient_lux), float(w.medium.amb_cct)
        if cct in (gen.CCT_HPS, gen.CCT_LED):
            lit += 1
            assert gen.AMBIENT_LUX_HARBOUR[0] <= lux <= gen.AMBIENT_LUX_HARBOUR[1]
        else:
            assert cct == gen.CCT_MOON and any(abs(lux - a) < 1e-6 for a in gen.AMBIENT_LUX_NIGHT)
    assert 0.25 * n < lit < 0.75 * n
    # the option draws from its own stream: every other world draw is unchanged
    a, b = gen.make_world(gen.ASV_CFG, 5, lit=True), gen.make_world(gen.ASV_CFG, 5, lit=False)
    np.testing.assert_array_equal(a.targets.pos, b.targets.pos)
    np.testing.assert_array_equal(a.medium.vis_m, b.medium.vis_m)
    assert float(a.medium.ambient_lux) >= 0.3 and float(b.medium.ambient_lux) <= 0.1
    assert float(gen.make_world(gen.ROV_CFG, 0).medium.amb_cct) == gen.CCT_MOON
