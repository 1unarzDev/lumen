"""Sensor-combination ablation regressions (run/ablate.py): adding, removing or moving a sensor must change what the
robot can sense, not break the belief. One test per root cause found 2026-12-06."""
import jax.numpy as jnp
import numpy as np

from lumen.belief import model as M
from lumen.belief import pmb
from lumen.phys import thermal
from lumen.plan import tables as TB
from lumen.platform import robot as R
from lumen.run import suites
from lumen.world import gen


def test_thermal_ttpf_finite_at_close_range():
    """x^E / (1 + x^E) overflowed to NaN for x > ~33 (thermal within ~10 m of a ball)."""
    n = jnp.asarray([0.0, 1.5, 15.0, 50.0, 100.0, 1e3, 1e5])
    p = np.asarray(thermal.ttpf(n, 1.5))
    assert np.all(np.isfinite(p))
    assert p[0] == 0.0 and abs(p[1] - 0.5) < 1e-6 and p[-1] == 1.0
    assert np.all(np.diff(p) >= 0)


def test_asv_thermal_suite_tables_and_intensity_finite():
    """With the thermal slot, every capability table and the belief's undetected intensity after one update of each
    slot stay finite (the NaN table made lam NaN and no track could ever be born: ablation auc 0.000 on 16 seeds)."""
    cfg = gen.ASV_CFG
    suite = suites.real_suite("asv", with_thermal=True)
    robot = suites.real_robot("asv", thermal=True)
    rs = R.init_state(robot.hull, jnp.array([100.0, 30.0, 0.0]), yaw=jnp.pi / 2)
    med = M.MediumEst(jnp.float32(0.0), jnp.float32(1e-4), jnp.float32(0.01))
    tabs = TB.build_suite(suite, robot, rs, med, 0.0, True)
    for slot, tab in zip(suite, tabs):
        for f in ("pd", "p_shape", "p_colour", "p_warm", "sig_xr", "sig_r", "sig_z"):
            assert np.all(np.isfinite(np.asarray(getattr(tab, f)))), (slot.name, f)
    th = tabs[[s.name for s in suite].index("thermal")]
    assert float(th.pd[M.C.PERSON, 3, 0, 0]) > 0.5          # a warm head at ~6 m is seen
    bc = pmb.BeliefCfg()
    b = pmb.init(cfg, bc, med)
    for si, slot in enumerate(suite):
        lpd = pmb.lam_pd(b, bc, cfg, slot, robot, rs, tabs[si], TB.is_omni(slot))
        assert np.all(np.isfinite(np.asarray(lpd))), slot.name


# ---------------------------------------------------------------------------------------------- camera-only robot
def _rov_setup(**kw):
    import jax
    cfg = gen.ROV_CFG
    world = jax.tree.map(jnp.asarray, gen.make_world(cfg, 0, t_max=60))
    robot = suites.real_robot("rov", **kw)
    home = jnp.asarray(world.home)
    fl = world.geom.floor[int(home[1] / cfg.h), int(home[0] / cfg.h)]
    rs = R.init_state(robot.hull, home.at[2].set(fl + 1.0), yaw=jnp.pi / 4)
    rs = rs._replace(lamp_level=jnp.ones(R.NL), cam_pt=jnp.array([0.0, -0.5]))
    return cfg, world, robot, rs


def test_lit_camera_gives_free_space_and_absent_sensors_report_nothing():
    """SYSTEM D7: the lit camera clears the occupancy it views; in darkness with lamps off it gives nothing; a removed
    sonar gives no rays and no false alarms."""
    import jax
    from lumen.sense import measure as S
    cfg, world, robot, rs = _rov_setup(sonar=False)
    cam, son = suites.real_suite("rov")
    assert cam.maps
    mr = S.map_rays(cam, world, robot, rs, cfg, jax.random.PRNGKey(0), S.robot_lights(robot, rs))
    assert 2.0 < float(mr.rng.max()) < 20.0
    dark = rs._replace(lamp_level=jnp.zeros(R.NL))
    mr0 = S.map_rays(cam, world, robot, dark, cfg, jax.random.PRNGKey(0), S.robot_lights(robot, dark))
    if float(world.medium.ambient_lux) < 0.05:
        assert float(mr0.rng.max()) == 0.0
    ms = S.map_rays(son, world, robot, rs, cfg, jax.random.PRNGKey(0))
    assert float(ms.rng.max()) == 0.0 and not bool(ms.hit.any())
    for k in range(20):
        d = S.look(son, world, robot, rs, S.robot_lights(robot, rs), jax.random.PRNGKey(k), cfg)
        assert not bool(d.valid.any())


def test_unexplored_cells_are_not_coin_flip_walls_for_line_of_sight():
    from lumen.world.raycast import ray_pclear
    cfg = gen.ROV_CFG
    bc = pmb.BeliefCfg()
    b = pmb.init(cfg, bc, M.MediumEst(jnp.float32(0.15), jnp.float32(1e-5), jnp.float32(0.001)))
    p0, p1 = jnp.array([20.0, 20.0, -5.0]), jnp.array([24.0, 20.0, -6.0])
    los = float(ray_pclear(pmb.los_occ(b, bc, cfg.h), cfg.h, p0, p1))
    assert 0.6 < los < 0.95                  # was 0.5^n ~ 0.01 with sigmoid(occ) on unexplored cells
    i, j = int(20.0 / cfg.h), int(22.0 / cfg.h)
    wall = b._replace(occ=b.occ.at[i - 1:i + 2, j].set(4.0))
    assert float(ray_pclear(pmb.los_occ(wall, bc, cfg.h), cfg.h, p0, p1)) < 0.05    # a mapped wall stays opaque
    free = b._replace(occ=b.occ.at[i - 2:i + 3, j - 8:j + 8].set(-4.0))
    assert float(ray_pclear(pmb.los_occ(free, bc, cfg.h), cfg.h, p0, p1)) > 0.97


def test_camera_only_rov_starts_a_track_from_a_camera_detection():
    """A robot with only a lit camera must be able to register a target it sees 2 m ahead (the ablation's cam+lamps
    ROV scored 0 for lumen and stack because nu ~ 0 under the coin-flip LOS kept every new-track existence < 1e-3)."""
    from lumen.sense import measure as S
    cfg, world, robot, rs = _rov_setup(sonar=False)
    suite = suites.real_suite("rov")
    bc = pmb.BeliefCfg()
    med = M.MediumEst(jnp.float32(0.15), jnp.float32(1e-5), jnp.float32(0.001))
    b = pmb.init(cfg, bc, med)
    tabs = TB.build_suite(suite, robot, rs, med, 1.0, False, 1.0)
    cam = suite[0]
    fwd = jnp.array([jnp.cos(rs.yaw), jnp.sin(rs.yaw), 0.0])
    p = rs.pos + 2.0 * fwd - jnp.array([0.0, 0.0, 1.0])
    nd = 8
    dets = S.Dets(valid=jnp.zeros(nd, bool).at[0].set(True), pos=jnp.tile(p, (nd, 1)),
                  attr=jnp.full((nd, 3), -1, jnp.int32).at[0, :2].set(jnp.array([0, 0])), gid=jnp.full(nd, -1))
    lpd = pmb.lam_pd(b, bc, cfg, cam, robot, rs, tabs[0], False, alt=1.0)
    b2 = pmb.update_sensor(b, bc, cfg, cam, 0, robot, rs, dets, lpd, 1.0, tabs[0], False)
    assert float(b2.tr.r.max()) > 0.01


# ---------------------------------------------------------------------------------------------- lamp boom
def test_tables_aim_lamps_only_as_far_as_their_mounts_allow():
    """A fixed lamp on a 0.75 m side boom cannot swing onto a seabed target 0.5 m ahead and 2.5 m down; the tables
    credited it with on-axis light (pD 0.30 at c 2.2 /m vs 0.05 in truth). On a pan/tilt the same lamp can."""
    med = M.MediumEst(jnp.float32(2.2), jnp.float32(1e-5), jnp.float32(0.001))
    slot = suites.real_suite("rov")[0]
    out = {}
    for pt in (False, True):
        robot = suites.real_robot("rov", boom_m=0.75, lamp_pan_tilt=pt)
        rs = R.init_state(robot.hull, jnp.array([0.0, 0.0, -8.0]))
        tab = TB.build(slot, robot, rs, med, 1.0, False, 20.0, 0.6, 2.5)
        out[pt] = float(tab.pd[M.C.BALL, 0, 0, -1])
    assert out[False] < 0.1 and out[True] > 2 * out[False]
