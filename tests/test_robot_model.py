"""Robot sensor/medium model fixes from the predicted-vs-realised check (2026-12-06): vertical-FOV gate, colour modes
in the capability tables, line-of-sight hazard learned from the robot's map, camera-view turbidity reading. Each old
behaviour stays available through LUMEN_MODEL_OLD (belief/model.old)."""
import jax
import jax.numpy as jnp
import numpy as np

from lumen.belief import model as M
from lumen.belief import pmb
from lumen.phys import sonar
from lumen.plan import tables as TB
from lumen.platform import robot as R
from lumen.run import suites
from lumen.sense import measure as S
from lumen.world import catalog as C
from lumen.world import gen


# ------------------------------------------------------------------------------------------- (3) vertical FOV
def _rov_sonar_pose(alt=1.75):
    robot = suites.real_robot("rov")
    slot = suites.real_suite("rov")[1]
    rs = R.init_state(robot.hull, jnp.array([40.0, 40.0, -10.0 + alt]), yaw=0.0)
    pose = R.mount_pose(rs, robot.sonar, jnp.zeros(2), believed=True)
    return robot, slot, rs, pose


def test_vfov_gate_matches_truth_sonar_beam_off_axis():
    """Sensor-frame gate = the sonar's own in-beam test for seabed points at any azimuth; the old world-frame factor
    rejected off-axis points the -25 deg pitched beam does insonify."""
    robot, slot, rs, pose = _rov_sonar_pose()
    spec = slot.spec
    rng = np.random.default_rng(0)
    r = rng.uniform(2.0, 16.0, 400)
    az = rng.uniform(-0.5, 0.5, 400) * float(spec.hfov) * 0.98
    pts = jnp.asarray(np.stack([pose.pos[0] + r * np.cos(az), pose.pos[1] + r * np.sin(az),
                                np.full(400, -10.0)], 1), jnp.float32)
    gate = np.asarray(TB.vfov_gate(pose.pos, pose.R, 0.5 * spec.vbw, pts))
    phys = jax.tree.map(lambda x: x[C.CAN], M.NOMINAL)
    med = S.medium_from(1.0, jnp.float32(0.4), jnp.float32(1e-5), jnp.float32(1e-3))
    lights = S.robot_lights(robot, rs)
    in_fov = np.asarray(jax.vmap(lambda p: sonar.capability(spec, pose, lights, jnp.zeros(2), p, phys, med).in_fov)(pts))
    np.testing.assert_array_equal(gate, in_fov)
    off = (np.abs(az) > 0.6) & (r > 8) & (r < 12) & (in_fov > 0)
    assert off.sum() > 3
    old = np.asarray(TB.vfov_factor(pose.pos, jnp.arcsin(pose.R[2, 0]), 0.5 * spec.vbw, pts))
    assert old[off].mean() < 0.2 and old[off].max() < 0.5      # the bug: the old factor mostly rejected them


def test_vfov_switch_restores_old_factor(monkeypatch):
    robot, slot, rs, pose = _rov_sonar_pose()
    pts = jnp.array([[pose.pos[0] + 10.0 * np.cos(0.8), pose.pos[1] + 10.0 * np.sin(0.8), -10.0]], jnp.float32)
    new = float(TB.vfov(slot, robot, rs, pts)[0])
    monkeypatch.setenv("LUMEN_MODEL_OLD", "vfov")
    old = float(TB.vfov(slot, robot, rs, pts)[0])
    assert new == 1.0 and old < 0.2


def test_table_beam_counted_once(monkeypatch):
    """pd = in-beam pD x the gate on the table's assumed seabed (planner); the belief reads pd_beam and gates at the
    believed point, so a target the assumed geometry puts outside the -25 deg sonar beam (raised seabed, tall
    target) is not zeroed twice. Old flag: no separate in-beam table."""
    robot, slot, rs, pose = _rov_sonar_pose()
    med = M.MediumEst(jnp.float32(0.4), jnp.float32(1e-5), jnp.float32(1e-3))
    hh, hv, rmin, rmax = slot.module.fov(slot.spec)
    tab = TB.build(slot, robot, rs, med, 1.0, False, jnp.minimum(rmax, 150.0), jnp.minimum(hh, jnp.pi), 1.75)
    pd, beam = np.asarray(tab.pd[C.CAN, :, 0, 0]), np.asarray(tab.pd_beam[C.CAN, :, 0, 0])
    r = np.asarray(tab.r_grid)
    assert np.all(pd <= beam + 1e-6)
    out = (pd < 1e-6) & (beam > 0.2) & (r > 6.0)          # beyond the beam's seabed footprint, in range of the sonar
    assert out.sum() >= 2
    # the belief interpolates the in-beam table linearly (no beam edge left to smear), between bins on the fall-off
    i = int(np.nonzero((beam[:-1] > beam[1:] + 0.05) & (r[:-1] > 6.0))[0][0])
    spos, yaw = TB.sensor_frame(slot, robot, rs)
    rm = 0.5 * (r[i] + r[i + 1])
    pt = jnp.array([[spos[0] + rm * jnp.cos(yaw), spos[1] + rm * jnp.sin(yaw), -10.0]])
    v = float(TB.belief_points(tab, False, spos, yaw, pt, jnp.array([C.CAN]), 0)["pd"][0])
    assert abs(v - 0.5 * (beam[i] + beam[i + 1])) < 1e-4
    monkeypatch.setenv("LUMEN_MODEL_OLD", "vfov")
    tab0 = TB.build(slot, robot, rs, med, 1.0, False, jnp.minimum(rmax, 150.0), jnp.minimum(hh, jnp.pi), 1.75)
    assert tab0.pd_beam is None
    np.testing.assert_allclose(np.asarray(tab0.pd[C.CAN, :, 0, 0]), pd, atol=1e-5)


# ------------------------------------------------------------------------------------------- (6) colour modes
def test_camera_table_colour_modes_and_prior_expectation(monkeypatch):
    robot = suites.real_robot("asv")
    slot = suites.real_suite("asv")[0]
    rs = R.init_state(robot.hull, jnp.array([100.0, 30.0, 0.0]), yaw=jnp.pi / 2)
    med = M.MediumEst(jnp.float32(0.0), jnp.float32(1e-4), jnp.float32(0.001))
    hh, hv, rmin, rmax = slot.module.fov(slot.spec)
    tab = TB.build(slot, robot, rs, med, 0.0, True, jnp.minimum(rmax, 150.0), jnp.minimum(hh, jnp.pi))
    w = M.DARK_PRIOR["asv"][C.BALL]
    nom, dark, mix = (np.asarray(getattr(tab, k)[C.BALL, :, 0, 3]) for k in ("pd_nom", "pd_dark", "pd"))
    # beyond the lamp's reach of a black ball. Since 2026-12-07 the table carries nominal wave motion blur: at 20-30 m a
    # grey ball is resolution-limited (blurred cycles), so grey and black are about equally hard there; past 30 m the
    # lamp's contrast decides again
    far = (nom > 0.03) & (np.asarray(tab.r_grid) > 30.0)
    assert far.sum() >= 2 and np.all(dark[far] < 0.5 * nom[far])        # a black ball is far harder at night
    assert abs(dark[2] - nom[2]) < 0.05                                 # ... but as easy close under the lamp
    np.testing.assert_allclose(mix, (1 - w) * nom + w * dark, atol=1e-6)
    np.testing.assert_allclose(np.asarray(tab.pd_dark[C.TALL]), np.asarray(tab.pd_nom[C.TALL]))  # no black markers
    # a track known to be black uses the dark mode; a grey-known track the nominal one
    occ_p = jnp.zeros((200, 200))
    pts = jnp.array([[100.0, 65.0, 0.2], [100.0, 65.0, 0.2]])           # 35 m ahead
    spos, yaw = TB.sensor_frame(slot, robot, rs)
    c = pmb._tab_caps(tab, False, spos, yaw, 3, pts, jnp.array([C.BALL, C.BALL]), occ_p, 1.0,
                      p_dark=jnp.array([0.0, 1.0]))
    assert float(c["pd"][1]) < float(c["pd"][0])
    monkeypatch.setenv("LUMEN_MODEL_OLD", "colour")
    tab0 = TB.build(slot, robot, rs, med, 0.0, True, jnp.minimum(rmax, 150.0), jnp.minimum(hh, jnp.pi))
    np.testing.assert_allclose(np.asarray(tab0.pd), np.asarray(tab.pd_nom), atol=1e-6)


# ------------------------------------------------------------------------------------------- (7) LOS hazard
def test_los_hazard_learned_from_map(monkeypatch):
    bc = pmb.BeliefCfg()
    cfg = gen.ASV_CFG
    b = pmb.init(cfg, bc, M.MediumEst(jnp.float32(0.0), jnp.float32(1e-4), jnp.float32(0.01)))
    p0 = 1.0 - (1.0 - bc.los_block_m) ** cfg.h
    assert abs(float(pmb.los_hazard(b, bc, cfg.h)) - p0) < 1e-6          # nothing mapped: the prior
    occ = np.zeros((200, 200), np.float32)
    occ[20:180, 20:180] = -3.0                                            # a mapped 160 m open lake ...
    occ[20:180, 180] = 3.0                                                # ... with one mapped shore wall
    b = b._replace(occ=jnp.asarray(occ))
    hz = float(pmb.los_hazard(b, bc, cfg.h))
    steps = 4 * 160 * 160 - 2 * 160 - 2 * 160 + 160                       # free->mapped directed steps
    expect = (160 + bc.los_prior_n * p0) / (steps + bc.los_prior_n)
    assert abs(hz - expect) < 2e-4 and hz < 0.01
    lo = np.asarray(pmb.los_occ(b, bc, cfg.h))
    assert abs(lo[5, 5] - hz) < 1e-6                                      # unexplored cell blocks with the hazard
    monkeypatch.setenv("LUMEN_MODEL_OLD", "los")
    assert abs(float(pmb.los_hazard(b, bc, cfg.h)) - p0) < 1e-6


# ------------------------------------------------------------------------------------------- (4) turbidity reading
def test_view_turbidity_reads_ahead_not_the_wash():
    cfg = gen.ROV_CFG
    world = jax.tree.map(jnp.asarray, gen.make_world(cfg, 0, t_max=60, c530=0.2))
    robot = suites.real_robot("rov")
    rs = R.init_state(robot.hull, jnp.array([40.0, 40.0, world.geom.floor[80, 80] + 1.0]), yaw=0.0)
    ys, xs = np.mgrid[0:160, 0:160]
    plume = 3.0 * np.exp(-(((xs + 0.5) * 0.5 - 39.5) ** 2 + ((ys + 0.5) * 0.5 - 40.0) ** 2) / 2.0)   # wash 0.5 m aft
    c = np.full((160, 160), 0.2, np.float32) + plume.astype(np.float32)
    world = world._replace(medium=world.medium._replace(c530=jnp.asarray(c), c_stir=jnp.asarray(plume, jnp.float32)))
    point = float(world.medium.c530[80, 80])
    view = float(S.view_turbidity(world, robot, rs, cfg))
    assert point > 2.0 and view < 0.2 + 0.25 * (point - 0.2)


def test_view_turbidity_carries_per_mission_calibration_offset():
    cfg = gen.ROV_CFG
    a = gen.make_world(cfg, 3, t_max=60)
    b = gen.make_world(cfg, 3, t_max=60, med_bias=False)
    assert a.med_bias == gen.make_world(cfg, 3, t_max=60).med_bias and b.med_bias == 1.0
    for x, y in zip(jax.tree.leaves(a._replace(med_bias=None)), jax.tree.leaves(b._replace(med_bias=None))):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))        # own RNG stream
    lb = np.log([gen.med_bias(cfg, k) for k in range(400)])
    assert abs(lb.mean()) < 0.05 and abs(lb.std() - gen.MED_BIAS_SIG) < 0.04   # median-1 lognormal, sigma as sourced
    robot = suites.real_robot("rov")
    wa, wb = jax.tree.map(jnp.asarray, a), jax.tree.map(jnp.asarray, b)
    rs = R.init_state(robot.hull, jnp.array([40.0, 40.0, wa.geom.floor[80, 80] + 1.0]), yaw=0.0)
    va, vb = float(S.view_turbidity(wa, robot, rs, cfg)), float(S.view_turbidity(wb, robot, rs, cfg))
    assert abs(va - vb * float(a.med_bias)) < 1e-5 * vb
    assert float(S.view_turbidity(wb._replace(med_bias=None), robot, rs, cfg)) == vb



def test_camera_table_is_expectation_over_turbidity_uncertainty(monkeypatch):
    """The robot holds c530 lognormal around its estimate (model.C_SIG): the camera table is the Gauss-Hermite
    expectation of point-c tables; sonar ignores c530 (unchanged). csig: point estimate."""
    robot = suites.real_robot("rov")
    cam, son = suites.real_suite("rov")[0], suites.real_suite("rov")[1]
    rs = R.init_state(robot.hull, jnp.array([40.0, 40.0, -10.0 + 1.75]), yaw=0.0)
    med = lambda c: M.MediumEst(jnp.float32(c), jnp.float32(1e-5), jnp.float32(1e-3))
    hh, hv, rmin, rmax = cam.module.fov(cam.spec)
    b = lambda slot, c: TB.build(slot, robot, rs, med(c), 1.0, False, jnp.minimum(rmax, 150.0),
                                 jnp.minimum(hh, jnp.pi), 1.75)
    c0 = 0.6
    tab = b(cam, c0)
    s_tab = b(son, c0)
    monkeypatch.setenv("LUMEN_MODEL_OLD", "csig")
    pts = [b(cam, c0 * float(np.exp(M.C_SIG * n))) for n in M.C_NODES]
    exp = sum(w * np.asarray(t.pd) for w, t in zip(M.C_WEIGHTS, pts))
    np.testing.assert_allclose(np.asarray(tab.pd), exp, atol=2e-5)
    assert np.abs(np.asarray(tab.pd) - np.asarray(pts[1].pd)).max() > 0.02      # the uncertainty matters on the cliff
    np.testing.assert_allclose(np.asarray(b(son, c0).pd), np.asarray(s_tab.pd), atol=1e-6)


# ------------------------------------------------------------------------------------------- (8) site density
def test_density_hyperprior_learns_from_own_search(monkeypatch):
    bc = pmb.BeliefCfg()
    d0 = float(pmb.density_post(bc, 0.0, 0.0))
    assert abs(d0 - (bc.dens_hi - bc.dens_lo) / np.log(bc.dens_hi / bc.dens_lo)) < 0.05 * d0   # hyperprior mean
    assert float(pmb.density_post(bc, 0.0, 2e4)) < 2.5e-4                 # an empty searched lake pulls it down
    d = float(pmb.density_post(bc, 32.0, 2e4))
    assert abs(d - 32.0 / 2e4) < 0.1 * 32.0 / 2e4                         # data dominate within one site's search
    b = pmb.init(gen.ROV_CFG, bc, M.MediumEst(jnp.float32(0.3), jnp.float32(1e-5), jnp.float32(1e-3)))
    assert abs(float(b.dens) - d0) < 1e-9
    monkeypatch.setenv("LUMEN_MODEL_OLD", "dens")
    assert abs(float(pmb.density_post(bc, 0.0, 0.0)) - bc.prior_density) < 1e-9
    monkeypatch.delenv("LUMEN_MODEL_OLD")
    bk = pmb.BeliefCfg(dens_k=0.25)                    # weaker Gamma hyperprior, same mean: empty looks bite sooner
    assert abs(float(pmb.density_post(bk, 0.0, 0.0)) - d0) < 0.05 * d0
    assert float(pmb.density_post(bk, 0.0, 2e3)) < 0.5 * float(pmb.density_post(bc, 0.0, 2e3))
    assert abs(float(pmb.density_post(bk, 32.0, 2e4)) - 32.0 / 2e4) < 0.1 * 32.0 / 2e4


def test_track_p_dark_is_class_prior_updated_by_colour_evidence():
    bc = pmb.BeliefCfg()
    b = pmb.init(gen.ROV_CFG, bc, M.MediumEst(jnp.float32(0.3), jnp.float32(1e-5), jnp.float32(1e-3)))
    ps = jnp.zeros((bc.nb, C.N_SHAPE)).at[:, C.DEBRIS].set(1.0)
    pc = b.tr.pc.at[1].set(jnp.full(C.N_COLOUR, 0.01).at[C.BLACK].set(1.0 - 0.01 * (C.N_COLOUR - 1)))
    pc = pc.at[2].set(jnp.full(C.N_COLOUR, 0.16).at[C.BLACK].set(0.04))
    pd = np.asarray(pmb.track_p_dark(b.tr._replace(ps=ps, pc=pc), False))
    w = M.DARK_PRIOR["rov"][C.DEBRIS]
    assert abs(pd[0] - w) < 1e-5                       # no colour evidence: the class prior
    assert pd[1] > 0.95 and pd[2] < w                  # seen black / seen non-black


# ------------------------------------------------------------------------------------------- persistent occlusion
def test_losmix_misses_behind_a_blocked_sight_line_are_not_independent(monkeypatch):
    """A track whose sight line is blocked with the believed-LOS prior probability: the first miss costs the same as
    the independent model, later misses less (pb rises), a detection would clear pb, and sideways motion relaxes pb to
    the prior. LUMEN_MODEL_OLD=losmix: independent misses."""
    cfg = gen.ROV_CFG
    robot, slot, rs, pose = _rov_sonar_pose()
    bc = pmb.BeliefCfg()
    med = M.MediumEst(jnp.float32(0.4), jnp.float32(1e-5), jnp.float32(1e-3))
    hh, hv, rmin, rmax = slot.module.fov(slot.spec)
    tab = TB.build(slot, robot, rs, med, 1.0, False, jnp.minimum(rmax, 150.0), jnp.minimum(hh, jnp.pi), 1.75)
    b = pmb.init(cfg, bc, med)
    tr = b.tr
    tr = tr._replace(r=tr.r.at[0].set(0.9), x=tr.x.at[0].set(jnp.array([45.0, 40.0, 0.0, 0.0])),
                     P=tr.P.at[0].set(0.05 * jnp.eye(4)), z=tr.z.at[0].set(-10.0),
                     ps=tr.ps.at[0].set(jnp.zeros(C.N_SHAPE).at[C.CAN].set(1.0)), label=tr.label.at[0].set(0))
    D = 4
    dets = S.Dets(valid=jnp.zeros(D, bool), pos=jnp.zeros((D, 3)), attr=-jnp.ones((D, 3), jnp.int32),
                  gid=-jnp.ones(D, jnp.int32))
    lpd = jnp.zeros(b.lam.size)
    spos, yaw = TB.sensor_frame(slot, robot, rs)
    occ_p = pmb.los_occ(b, bc, cfg.h)
    c = pmb._tab_caps(tab, False, spos, yaw, 0, jnp.array([[45.0, 40.0, -10.0]]), jnp.array([C.CAN]), occ_p, cfg.h)
    los = float(c["los"][0])
    assert 0.3 < los < 0.95 and float(c["pd_vis"][0]) > 0.3          # an unmapped 5 m path; the sonar sees the can
    b = b._replace(tr=tr._replace(pb=tr.pb.at[0].set(1.0 - los)))    # at the believed-LOS prior

    def misses(b, n):
        rs_ = []
        for _ in range(n):
            b = pmb.update_sensor(b, bc, cfg, slot, 0, robot, rs, dets, lpd, 1.0, tab, False)
            rs_.append(float(b.tr.r[0]))
        return b, rs_

    bn, rn = misses(b, 4)
    monkeypatch.setenv("LUMEN_MODEL_OLD", "losmix")
    bo, ro = misses(b, 4)
    monkeypatch.delenv("LUMEN_MODEL_OLD")
    assert abs(rn[0] - ro[0]) < 1e-4                                  # same marginal on the first look
    assert rn[-1] > ro[-1] + 0.05 and float(bn.tr.pb[0]) > 1.0 - los + 0.2
    assert float(bo.tr.pb[0]) == float(b.tr.pb[0])                    # old model: the state is not touched
    # sideways relative motion sweeps the sight line: pb relaxes to the prior (2 m/s x 0.5 s per step, 2 m scale)
    bm = bn
    for _ in range(12):
        bm = pmb.update_sensor(bm._replace(tr=bm.tr._replace(r=bm.tr.r.at[0].set(0.9))), bc, cfg, slot, 0, robot,
                               rs._replace(vel=jnp.array([0.0, 2.0, 0.0])), dets, lpd, 1.0, tab, False)
    assert float(bm.tr.pb[0]) < float(bn.tr.pb[0])


# ------------------------------------------------------------------------------------------- association (assoc)
def test_meas_cov_splits_range_noise_along_the_pitched_sight_line():
    """sense/measure.look draws range noise along the 3-D ray, cross-range horizontal, sigma_z vertical. The robot's
    horizontal covariance and height variance must be that law's marginals (Monte Carlo), not the whole range sigma
    on the horizontal plane with the pixel height sigma. LUMEN_MODEL_OLD=assoc: the old split."""
    spos = jnp.array([0.0, 0.0, 0.0])
    p = jnp.array([2.0, 2.0, -3.0])
    sr, sx, sz = 1.2, 0.05, 0.03
    Rh, zs = pmb._meas_cov(sr, sx, sz, spos, p)
    d = np.asarray(p - spos)
    u = d / np.linalg.norm(d)
    xr = np.cross([0.0, 0.0, 1.0], u)
    xr = xr / np.linalg.norm(xr)
    n = np.random.default_rng(0).normal(size=(200000, 3))
    e = u[None] * (sr * n[:, :1]) + xr[None] * (sx * n[:, 1:2]) + np.array([0.0, 0.0, 1.0])[None] * (sz * n[:, 2:3])
    C3 = np.cov(e.T)
    assert np.allclose(np.asarray(Rh), C3[:2, :2], atol=0.01 * sr ** 2)
    assert abs(float(zs) / C3[2, 2] - 1.0) < 0.02
    # the old split: horizontal range variance sr^2 (here 2.3x the truth), height variance sz^2 (here 700x too small)
    uh = d[:2] / np.linalg.norm(d[:2])
    assert abs(float(uh @ np.asarray(pmb._horiz_R(sr, sx, spos[:2], p[:2])) @ uh) - sr ** 2) < 1e-3


def test_assoc_detection_claims_a_track_whose_point_height_is_just_outside_the_beam(monkeypatch):
    """(opt-in: LUMEN_ASSOC=1) A sonar detection inside the -25 deg pitched +-10 deg beam of a track whose believed height (sigma 0.5 m) puts
    its point estimate just above the beam: the expected gate over the pair's fused height lets the detection update
    the track; the old point gate gave pD 0 and the detection spawned a duplicate next to it."""
    monkeypatch.setenv("LUMEN_ASSOC", "1")
    cfg = gen.ROV_CFG
    robot, slot, rs, pose = _rov_sonar_pose()
    bc = pmb.BeliefCfg()
    med = M.MediumEst(jnp.float32(0.4), jnp.float32(1e-5), jnp.float32(1e-3))
    hh, hv, rmin, rmax = slot.module.fov(slot.spec)
    tab = TB.build(slot, robot, rs, med, 1.0, False, jnp.minimum(rmax, 150.0), jnp.minimum(hh, jnp.pi), 1.75)
    b = pmb.init(cfg, bc, med)
    tr = b.tr
    tr = tr._replace(r=tr.r.at[0].set(0.9), x=tr.x.at[0].set(jnp.array([45.0, 40.0, 0.0, 0.0])),
                     P=tr.P.at[0].set(0.05 * jnp.eye(4)), z=tr.z.at[0].set(-9.3), zv=tr.zv.at[0].set(0.25),
                     ps=tr.ps.at[0].set(jnp.zeros(C.N_SHAPE).at[C.CAN].set(1.0)), label=tr.label.at[0].set(0))
    b = b._replace(tr=tr)
    # the point -9.3 is above the beam, the seabed target at -10 inside it
    g = np.asarray(TB.vfov(slot, robot, rs, jnp.array([[45.0, 40.0, -9.3], [45.0, 40.0, -10.0]])))
    assert g[0] == 0.0 and g[1] == 1.0
    D = 4
    dets = S.Dets(valid=jnp.zeros(D, bool).at[0].set(True), pos=jnp.zeros((D, 3)).at[0].set(jnp.array([45.05, 40.0, -10.0])),
                  attr=-jnp.ones((D, 3), jnp.int32), gid=-jnp.ones(D, jnp.int32))
    lpd = jnp.full(b.lam.size, 0.5)

    def one():
        b2 = pmb.update_sensor(b, bc, cfg, slot, 1, robot, rs, dets, lpd, 1.0, tab, False)
        live = np.asarray(b2.tr.r) > 0.05
        return int(b2.tr.seen[0]), int(live.sum()), float(b2.tr.r[0])

    seen_n, live_n, r_n = one()
    monkeypatch.setenv("LUMEN_MODEL_OLD", "assoc")
    seen_o, live_o, r_o = one()
    monkeypatch.delenv("LUMEN_MODEL_OLD")
    assert seen_n & 2 and live_n == 1 and r_n > 0.9            # the detection updates the track; no duplicate
    assert not (seen_o & 2) and live_o == 2                    # old: not claimed, spawned next to it


def test_hfov_close_seabed_points_beyond_the_table_angle_axis_are_in_the_image(monkeypatch):
    """A -40 deg tilted ROV camera sees seabed points 0.5-2.5 m out at world azimuths beyond its horizontal
    half-angle (the table's last angle bin; opt-in LUMEN_HFOV=1). The truth camera's in-view test marks them visible; the belief's table
    read must not give them pD 0 (hfov), and must still give 0 to points outside the image. LUMEN_MODEL_OLD=hfov: 0."""
    from lumen.phys import camera
    monkeypatch.setenv("LUMEN_HFOV", "1")
    robot = suites.real_robot("rov")
    slot = suites.real_suite("rov")[0]
    rs = R.init_state(robot.hull, jnp.array([40.0, 40.0, -8.25]), yaw=0.0)._replace(cam_pt=jnp.array([0.0, -0.7]))
    pose = R.mount_pose(rs, robot.cam, rs.cam_pt, believed=True)
    med = M.MediumEst(jnp.float32(0.4), jnp.float32(1e-5), jnp.float32(1e-3))
    hh, hv, rmin, rmax = slot.module.fov(slot.spec)
    tab = TB.build(slot, robot, rs, med, 1.0, False, jnp.minimum(rmax, 150.0), jnp.minimum(hh, jnp.pi), 1.75)
    rr, aa = np.meshgrid(np.linspace(0.5, 2.5, 9), np.linspace(0.0, 1.5, 31))
    pts = jnp.asarray(np.stack([pose.pos[0] + rr.ravel() * np.cos(aa.ravel()), pose.pos[1] + rr.ravel() * np.sin(aa.ravel()),
                                np.full(rr.size, -10.0)], 1), jnp.float32)
    phys = jax.tree.map(lambda x: x[C.BALL], M.NOMINAL)
    lights = S.robot_lights(robot, rs)
    mw = S.medium_from(1.0, jnp.float32(0.4), jnp.float32(1e-5), jnp.float32(1e-3))
    in_fov = np.asarray(jax.vmap(lambda p: camera.capability(slot.spec, pose, lights, jnp.ones(lights.pos.shape[0]), p,
                                                             phys, mw).in_fov)(pts)) > 0.5
    spos, yaw = TB.sensor_frame(slot, robot, rs)
    shp = jnp.full(pts.shape[0], C.BALL)
    vf = np.asarray(TB.vfov(slot, robot, rs, pts)) > 0.5
    beyond = aa.ravel() > float(tab.a_grid[-1]) + 1e-3
    new = np.asarray(TB.belief_points(tab, False, spos, yaw, pts, shp, 0, hv=pmb._hv(slot, robot, rs, False))["pd"])
    monkeypatch.setenv("LUMEN_MODEL_OLD", "hfov")
    assert pmb._hv(slot, robot, rs, False) is None
    monkeypatch.delenv("LUMEN_MODEL_OLD")
    old = np.asarray(TB.belief_points(tab, False, spos, yaw, pts, shp, 0)["pd"])
    seen = beyond & in_fov
    assert seen.sum() >= 10                                     # many visible points beyond the table's angle axis
    assert np.all(old[seen] == 0.0) and np.mean(new[seen] > 0.0) > 0.9
    out_h = beyond & ~in_fov & vf                               # inside the vertical FOV, outside the image sideways
    assert out_h.sum() >= 5 and np.all(new[out_h] == 0.0)


# ------------------------------------------------------------------------------------------- nav-frame drift
def test_frame_q_follows_own_odometry(monkeypatch):
    """Dead reckoning: robot.step adds nav_drift x step length per axis per step, so the belief's frame drift is
    (nav_drift |v| dt)^2 per step at the robot's own speed; zero when holding. Monte Carlo over robot.step's law."""
    robot = suites.real_robot("rov")
    hull = robot.hull
    dt = gen.ROV_CFG.dt
    rs = R.init_state(hull, jnp.array([40.0, 40.0, -8.0]), yaw=0.0)
    v = 0.6
    q = float(pmb.frame_q(hull, rs._replace(vel=jnp.array([v, 0.0, 0.0])), dt))
    n = np.random.default_rng(0).normal(size=(4000, 2400))            # 2400 steps = 1200 s, x axis, 4000 runs
    e = (float(hull.nav_drift) * v * dt * n).sum(1)
    assert abs(np.var(e) / (q * dt * 2400) - 1.0) < 0.06
    assert float(pmb.frame_q(hull, rs, dt)) == 0.0                     # holding station: no odometry drift
    monkeypatch.setenv("LUMEN_MODEL_OLD", "navq")
    assert abs(float(pmb.frame_q(hull, rs, dt)) - (float(hull.nav_drift) * 0.5 * float(hull.v_max)) ** 2) < 1e-9


def test_model_env_recorded(monkeypatch):
    monkeypatch.setenv("LUMEN_MODEL_OLD", "vfov, dens")
    monkeypatch.setenv("LUMEN_LOS_PRIOR_N", "50")
    monkeypatch.delenv("LUMEN_DENS_LO", raising=False)
    e = M.model_env()
    assert e["model_old"] == "vfov,dens" and e["model_env"] == "LUMEN_LOS_PRIOR_N=50"
