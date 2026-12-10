"""Truth-path camera capability for lamp-lit targets at night: p_colour, clip per band, p_shape, by colour.
Target on the camera axis at range r (camera aimed at it, lamps aimed at it as far as their pan/tilt allow)."""
import sys
import numpy as np
import jax
import jax.numpy as jnp
from lumen.run import suites
from lumen.platform import robot as R
from lumen.platform.robot import _aim_pt, mount_pose
from lumen.sense.measure import medium_from, robot_lights
from lumen.core.types import TargetPhys
from lumen.world import catalog as C

dom = sys.argv[1]
is_asv = dom == "asv"
suite = suites.real_suite(dom)
robot = suites.real_robot(dom)
slot = suite[0]
assert slot.name == "cam"
cam = slot.module
m = getattr(robot, slot.mount)
z0 = 0.0 if is_asv else -10.0
rs0 = R.init_state(robot.hull, jnp.array([0.0, 0.0, z0]), yaw=0.0, key=jax.random.PRNGKey(0))
COLS = [c for c in range(C.N_COLOUR) if C.COLOURS[c] != "black"] + [C.COLOURS.index("black")]


def tphys(colour):
    r = C.phys_row(C.BALL, colour)
    return TargetPhys(width=jnp.float32(r["width"]), height=jnp.float32(r["height"]), rho=jnp.asarray(r["rho"], jnp.float32),
                      rho_nir=jnp.float32(r["rho_nir"]), retro=jnp.float32(0.0), ts_db=jnp.float32(r["ts_db"]),
                      dT_K=jnp.float32(r["dT_K"]), shape=jnp.int32(C.BALL), colour=jnp.int32(colour), warm=jnp.int32(0))


def run(rng, lev, lux, c530):
    st = rs0._replace(lamp_level=jnp.full_like(rs0.lamp_level, lev), lamp_duty=jnp.ones_like(rs0.lamp_duty))
    cam_pos = mount_pose(st, m, jnp.zeros(2)).pos
    out = {}
    for col in COLS:
        ph = tphys(col)
        zt = 0.5 * ph.height if is_asv else cam_pos[2]
        p3 = jnp.array([cam_pos[0] + rng, cam_pos[1], zt])
        elev = jnp.arctan2(zt - cam_pos[2], rng)
        tilt = jnp.clip(elev - m.pitch0, m.tilt_lim[0], m.tilt_lim[1])
        pose = mount_pose(st, m, jnp.array([0.0, tilt]))
        lamp_pt = jax.vmap(lambda lm: _aim_pt(st, lm, p3, jnp.zeros(2)))(robot.lamps)
        lights = robot_lights(robot, st._replace(lamp_pt=lamp_pt))
        med = medium_from(0.0 if is_asv else 1.0, jnp.float32(c530), jnp.float32(1 / 20000.0), jnp.float32(lux))
        cap, dg = cam.capability(slot.spec, pose, lights, jnp.ones(lights.pos.shape[0]), p3, ph, med, return_diag=True)
        sat = slot.spec.fw_e / dg["gain"]
        out[C.COLOURS[col]] = (float(cap.p_attr[1]), np.asarray(dg["clip"]).astype(int), float(cap.p_attr[0]), float(cap.p_det),
                               np.asarray(dg["e_t"] / sat), np.asarray(dg["e_b"] / sat))
    return out


DAY = len(sys.argv) > 2 and sys.argv[2] == "day"
LIT = len(sys.argv) > 2 and sys.argv[2] == "lit"
cs = (0.0,) if is_asv else (0.151, 0.4, 1.5)
RNG = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0) if DAY else (2.0, 3.0, 5.0, 8.0, 12.0)
for c530 in (cs[:1] if DAY else cs):
    for lev in ((0.0,) if DAY else (1.0, 0.5, 0.0) if LIT else (1.0, 0.5)):
        for lux in ((1000.0, 10000.0) if DAY else (10.0,) if LIT else (0.001, 0.1, 3.0)):
            print(f"== {dom} c530 {c530} lamp {lev} ambient {lux} lx")
            for rng in RNG:
                o = run(rng, lev, lux, c530)
                s = "  ".join(f"{k[:3]} {v[0]:.2f} c{''.join(map(str, v[1]))}" for k, v in o.items())
                ps = np.mean([v[2] for v in o.values()])
                print(f"  r {rng:4.1f}  p_shape {ps:.2f}  p_det {np.mean([v[3] for v in o.values()]):.2f} | {s}", flush=True)
                if rng in (RNG[0], RNG[2]):
                    print("      target/bg level (fraction of full scale) per band R,G,B: " + "  ".join(
                        f"{k[:3]} t{np.round(v[4], 2).tolist()} b{np.round(v[5], 2).tolist()}" for k, v in o.items() if k in ("red", "green", "white", "yellow")), flush=True)
