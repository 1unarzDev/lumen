import jax.numpy as jnp
import numpy as np

from lumen.belief import model as M
from lumen.belief import pmb
from lumen.plan import macro, nav
from lumen.world import gen


def _b(occ=None):
    cfg = gen.ASV_CFG
    b = pmb.init(cfg, pmb.BeliefCfg(), M.MediumEst(jnp.asarray(0.0), jnp.asarray(1e-4), jnp.asarray(0.01)))
    return cfg, (b if occ is None else b._replace(occ=occ))


def test_route_goes_around_a_believed_wall():
    cfg, b = _b()
    occ = b.occ.at[40:160, 100:103].set(3.0)                 # wall x=100..103, y=40..160 (fine cells, h=1 m)
    b = b._replace(occ=occ)
    me, goal = jnp.array([80.0, 100.0]), jnp.array([120.0, 100.0])
    wp, ok = nav.route(b, cfg.h, me, goal, look=30.0)
    assert bool(ok)
    wp = np.asarray(wp)
    assert abs(wp[1] - 100.0) > 15.0                          # heads for an end of the wall, not straight through
    D, s = nav.path_dist_from(b, cfg.h, me)
    gi, gj = int(100 // s), int(120 // s)
    assert float(D[gi, gj]) > 100.0                           # detour, not the 40 m straight line


def test_route_straight_in_open_water_and_fallback_when_enclosed():
    cfg, b = _b()
    me, goal = jnp.array([50.0, 50.0]), jnp.array([90.0, 50.0])
    wp, ok = nav.route(b, cfg.h, me, goal)
    assert bool(ok) and abs(float(wp[1]) - 50.0) < 2.5 and float(wp[0]) > 50.0
    occ = b.occ.at[80:121, 80:121].set(3.0).at[84:117, 84:117].set(0.0)   # closed box around the goal
    wp2, ok2 = nav.route(b._replace(occ=occ), cfg.h, me, jnp.array([100.0, 100.0]))
    assert not bool(ok2)
    assert float(np.hypot(*(np.asarray(wp2) - 100.0))) < float(np.hypot(50.0, 50.0)) - 4.0   # moves toward the box
    from lumen.plan import nav as N
    D, s = N.path_dist_from(b._replace(occ=occ), cfg.h, me)
    assert not np.isfinite(float(D[50, 50]))                  # the goal cell itself is never a target


def test_frontier_choice_uses_path_distance():
    cfg, b = _b()
    occ = jnp.full_like(b.occ, -2.0)
    occ = occ.at[0:30, 0:200].set(0.0)                        # unknown band south: frontier at y~30, 50 m away
    occ = occ.at[60:64, 0:200].set(3.0)                       # ...but behind a believed wall (unreachable)
    occ = occ.at[150:200, 0:200].set(0.0)                     # unknown band north, reachable
    b = b._replace(occ=occ)
    goal, found = macro.nearest_frontier(b, cfg.h, jnp.array([100.0, 80.0]))
    assert bool(found) and float(goal[1]) > 140.0


def test_bump_marks_only_the_contact_cell():
    cfg, b = _b()
    b2 = nav.mark_bump(b, cfg.h, jnp.array([51.3, 50.2]), jnp.asarray(True))
    assert bool(b2.stall[50, 51]) and int(b2.stall.sum()) == 1
    assert bool(nav.blocked_mask(b2)[25, 25])
    b3 = nav.mark_bump(b, cfg.h, jnp.array([51.3, 50.2]), jnp.asarray(False))
    assert not bool(b3.stall.any())


def test_robot_gets_out_of_a_corner_pocket():
    """Integration (robot dynamics + autopilot + stall memory, no lidar): an ASV whose map believes everything free
    is sent at a goal behind a concave corner; it must escape the pocket and reach the goal's side."""
    import jax
    from lumen.platform import robot as R, specs
    cfg, b = _b()
    occ = np.zeros((200, 200), bool)
    occ[:14, :] = True                       # shore to the south
    occ[:30, 81:91] = True                   # pier x 81..91, y < 30 -> concave corner at (80, 14)
    geom = jax.tree.map(jnp.asarray, gen.make_world(cfg, 0, t_max=10).geom._replace(occ=occ))
    hull, lay = specs.hull_asv(), specs.layout_asv()
    rs = R.init_state(hull, jnp.array([70.0, 20.0, 0.0]), yaw=-0.5, key=jax.random.PRNGKey(0))
    goal = jnp.array([97.0, 20.0])           # east of the pier: reached only by going north around it
    step = jax.jit(lambda rs, cmd, k: R.step(rs, cmd, hull, lay["cam"], lay["lamps"], 0.0, jnp.zeros(R.NL), geom,
                                             cfg.h, jnp.zeros(2), 0.0, 0.0, 0.5, k))
    route = jax.jit(lambda b, me: nav.route(b, cfg.h, me, goal)[0])
    mark = jax.jit(lambda b, rs: nav.mark_bump(b, cfg.h, rs.bump_xy + rs.nav_err[:2], rs.bump))
    key = jax.random.PRNGKey(1)
    log = []
    for t in range(600):                     # 300 s
        if t % 8 == 0:
            wp = route(b, (rs.pos + rs.nav_err)[:2])
        cmd = R.Command(goal=jnp.concatenate([wp, jnp.zeros(1)]), speed=jnp.asarray(0.6), gaze=rs.pos,
                        lamp_aim=jnp.tile(rs.pos, (R.NL, 1)), lamp_level=jnp.zeros(R.NL), lamp_duty=jnp.ones(R.NL))
        key, k = jax.random.split(key)
        rs = step(rs, cmd, k)
        b = mark(b, rs)
    assert float(rs.pos[0]) > 91.0, f"stuck at {np.asarray(rs.pos)}"


def test_goal_just_behind_obstacle_is_not_rammed():
    cfg, b = _b()
    b = b._replace(occ=b.occ.at[90:111, 54:57].set(3.0))     # short wall between me (50,100) and goal (59,100)
    wp, ok = nav.route(b, cfg.h, jnp.array([50.0, 100.0]), jnp.array([59.0, 100.0]))
    assert bool(ok) and abs(float(wp[1]) - 100.0) > 2.5


def test_any_angle_open_water_goal_is_taken_directly_and_off_is_unchanged():
    # LUMEN_NAV_ANY: toward an off-axis open-water goal (grid path heading quantized to 45 deg) the waypoint lies on the
    # straight line to the goal, at the grid waypoint's distance (same arrival braking); any_angle=False = grid waypoint
    cfg, b = _b()
    me, goal = jnp.array([50.0, 50.0]), jnp.array([90.0, 66.0])           # 22 deg off the x axis, 43 m
    wp_grid, ok = nav.route(b, cfg.h, me, goal, any_angle=False)
    wp_def, _ = nav.route(b, cfg.h, me, goal)
    wp_any, ok2 = nav.route(b, cfg.h, me, goal, any_angle=True)
    assert bool(ok) and bool(ok2)
    hd = lambda w: np.degrees(np.arctan2(float(w[1]) - 50.0, float(w[0]) - 50.0))
    assert abs(hd(wp_any) - 21.8) < 0.5                                    # on the straight line to the goal
    assert abs(hd(wp_grid) - 21.8) > 5.0                                   # the grid waypoint is off the line
    dist = lambda w: float(np.hypot(float(w[0]) - 50.0, float(w[1]) - 50.0))
    assert abs(dist(wp_any) - dist(wp_grid)) < 1e-3                        # same carrot distance
    np.testing.assert_array_equal(np.asarray(wp_def), np.asarray(wp_any if nav.ANY_ANGLE else wp_grid))
    near = jnp.array([53.0, 52.0])                                          # goal inside the carrot distance: the goal
    np.testing.assert_allclose(np.asarray(nav.route(b, cfg.h, me, near, any_angle=True)[0]), np.asarray(near), atol=1e-4)


def test_any_angle_goal_behind_believed_wall_falls_back_to_grid_path():
    cfg, b = _b()
    occ = b.occ.at[40:160, 100:103].set(3.0)
    b = b._replace(occ=occ)
    me, goal = jnp.array([80.0, 100.0]), jnp.array([120.0, 100.0])
    wp, ok = nav.route(b, cfg.h, me, goal, any_angle=True)
    assert bool(ok)
    wp = np.asarray(wp)
    assert abs(wp[1] - 100.0) > abs(wp[0] - 80.0) and wp[0] < 98.0      # toward an end of the wall, never through it
    w = nav.cost_grid(b, cfg.h)
    assert bool(nav._los_clear(w, cfg.h * nav.COARSE, me, jnp.asarray(wp)))   # the waypoint is in clear believed sight
    assert not bool(nav._los_clear(w, cfg.h * nav.COARSE, me, goal))
