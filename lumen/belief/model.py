"""The robot's own sensor model: capability evaluated on BELIEVED quantities (SYSTEM.md D2).

Believed pose (navigation error included, extrinsic bias unknown), estimated medium, believed occupancy for line of
sight, and nominal target physics per shape hypothesis (class unknown: grey reflectance, catalogue size). Used by
the belief update (missed-detection and attribute likelihoods) and by the planner's expected-belief rollouts.
Never touches truth arrays.
"""
from __future__ import annotations

import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..core.types import TargetPhys
from ..platform.robot import mount_pose
from ..sense.measure import medium_from, robot_lights
from ..world import catalog as C
from ..world.raycast import ray_pclear


def nominal_phys(shapes=tuple(range(C.N_SHAPE))):
    """TargetPhys with leaves [len(shapes)]: catalogue size/TS/dT, grey (mean) reflectance."""
    rows = [C.phys_row(s, C.WHITE) for s in shapes]
    grey = C.RHO.mean(0)
    f = lambda k: jnp.asarray(np.array([r[k] for r in rows], np.float32))
    return TargetPhys(width=f("width"), height=f("height"), rho=jnp.asarray(np.tile(grey, (len(rows), 1))),
                      rho_nir=jnp.full(len(rows), float(C.RHO_NIR.mean())), retro=jnp.zeros(len(rows)),
                      ts_db=f("ts_db"), dT_K=f("dT_K"), shape=jnp.asarray(np.array(shapes, np.int32)),
                      colour=jnp.full(len(rows), -1, jnp.int32), warm=f("warm").astype(jnp.int32))


NOMINAL = nominal_phys()


def dark_phys(shapes=tuple(range(C.N_SHAPE))):
    """Nominal size/TS per shape with BLACK reflectance (camera RGB and lidar 905 nm): the dark mode of the robot's
    colour prior. A grey target stands for every other catalogue colour (predcheck 2026-12-06: red/green/yellow ball
    truth pD = grey-nominal pD within 0.05 at every range; black balls 0.00-0.06 against grey 0.72-0.79)."""
    n = nominal_phys(shapes)
    k = len(shapes)
    return n._replace(rho=jnp.asarray(np.tile(C.RHO[C.BLACK], (k, 1))), rho_nir=jnp.full(k, float(C.RHO_NIR[C.BLACK])),
                      colour=jnp.full(k, C.BLACK, jnp.int32))


DARK = dark_phys()
# The robot's colour prior: P(target is black | shape) per domain = the scenario catalogue's palette per class (a
# design input of the study, docs/SOURCES.md belief.dark_prior; the same palette the world generator draws from,
# NOT any world's realised colours). ASV: balls {yellow, black, red, green, orange} 1/5, debris {white, orange,
# black} 1/3, people {orange, red, yellow, black} 1/4; markers, panels, vehicles have no black. ROV: cans {black,
# white, yellow} 1/3, debris 1/3, divers {black, yellow, orange} 1/3; balls and vehicles none. SWEPT x {0, 1, 2}.
#                                 ball  tall  can   person debris panel vehicle
DARK_PRIOR = {"asv": np.array([0.20, 0.0, 1 / 3, 0.25, 1 / 3, 0.0, 0.0], np.float32),
              "rov": np.array([0.0, 0.0, 1 / 3, 1 / 3, 1 / 3, 0.0, 0.0], np.float32)}
DARK_PRIOR_SCALE = float(os.environ.get("LUMEN_DARK_PRIOR_SCALE", "1.0"))   # sweep knob (clipped to [0, 1] per class)

# The robot's uncertainty in its own turbidity estimate (2026-12-07). Its camera-based attenuation reading carries a
# per-mission calibration error (world truth: gen.med_bias) that the EMA over readings cannot remove, and the robot
# has no independent evidence that shrinks it within a mission (no contrast-vs-range fits across targets), so the
# belief holds c530 as lognormal around its estimate with a constant sigma (natural log) C_SIG: 0.25, the same
# ASSUMED calibration uncertainty the world draws its bias from (SOURCES sense.med_bias / belief.c_sig), SWEPT 0-0.5
# (env LUMEN_C_SIG). The capability tables carry the expectation over it (3-point Gauss-Hermite in log c, exact for
# polynomials of degree 5 in log c): plan/tables.build. LUMEN_MODEL_OLD=csig: point estimate.
C_SIG = float(os.environ.get("LUMEN_C_SIG", "0.25"))
C_NODES = np.sqrt(3.0) * np.array([-1.0, 0.0, 1.0], np.float32)
C_WEIGHTS = np.array([1 / 6, 2 / 3, 1 / 6], np.float32)


MODEL_VARS = ("LUMEN_MODEL_OLD", "LUMEN_DARK_PRIOR_SCALE", "LUMEN_LOS_PRIOR_N", "LUMEN_DENS_LO", "LUMEN_DENS_HI",
              "LUMEN_MED_BIAS_SIG", "LUMEN_C_SIG", "LUMEN_COLOURLIK", "LUMEN_DENS_K", "LUMEN_LOS_DECORR",
              "LUMEN_ASSOC", "LUMEN_HFOV", "LUMEN_WORLD_OLD", "LUMEN_NAV_ANY", "LUMEN_TABS_CMD_ALT")


def model_env():
    """The robot-model switches active in this process, for every output row/JSON (a box with a stale environment
    must not silently change the model): model_old = LUMEN_MODEL_OLD, model_env = the other set overrides."""
    return dict(model_old=os.environ.get("LUMEN_MODEL_OLD", "").replace(" ", ""),
                model_env=";".join(f"{k}={os.environ[k]}" for k in MODEL_VARS[1:] if k in os.environ))


def old(name):
    """Robot-model A/B switches (2026-12-06 predcheck fixes). LUMEN_MODEL_OLD=comma list restores the old behaviour:
    vfov   world-frame soft vertical-FOV factor (tables.vfov_factor) instead of the sensor-frame gate
    colour tables carry a grey target only (no black mode, no colour-prior expectation)
    los    fixed line-of-sight prior los_block_m instead of the hazard learned from the robot's own map
    medview robot's turbidity reading at its own position (in its wash) instead of along the camera's view
    dens   Gamma site-density prior (prior_density worth dens_area m^2) instead of the log-uniform hyperprior
    navq   constant nav-frame drift (nav_drift x 0.5 v_max)^2 instead of the robot's own odometry law
    csig   capability tables at the point turbidity estimate instead of the expectation over its uncertainty (C_SIG)
    colourlik colour-report errors spread uniformly over the other colours instead of the illuminant-biased law at
           the believed ambient share (pmb._colour_lik_illum, ASV; only read when LUMEN_COLOURLIK=1)
    assoc  (only read when LUMEN_ASSOC=1) detection noise with the whole range sigma on the horizontal plane and the pixel height sigma (not split
           along the pitched line of sight), vertical-FOV gate at the track's point height (not its expectation over
           the height uncertainty, per pair)
    hfov   (only read when LUMEN_HFOV=1) table reads beyond the table's last angle bin give pD 0 even inside the sensor-frame horizontal FOV
           (tables.eval_points hv)
    rhoriz (with assoc on) the horizontal detection covariance keeps the whole range sigma (only the height variance
           takes the line-of-sight split)
    losmix independent per-look line-of-sight misses instead of the track's persistent blockage state (pmb Tracks.pb)
    blurw  camera tables without the rotation-rate axis: the belief reads the no-turn table whatever the camera's own
           rotation rate (tables.W_GRID / rate_view, 2026-12-07)
    Read at trace time."""
    return name in os.environ.get("LUMEN_MODEL_OLD", "").replace(" ", "").split(",")
# shapes representing an undetected target of unknown class, and their prior weights (SOURCES belief.prior_mix)
LAM_SHAPES = np.array([C.BALL, C.PERSON, C.DEBRIS])
LAM_W = jnp.asarray(np.array([0.5, 0.25, 0.25], np.float32))


class MediumEst(NamedTuple):
    c530: jnp.ndarray
    inv_vis: jnp.ndarray
    ambient_lux: jnp.ndarray


def hyp_point(p_xy, z, is_asv, height):
    zz = jnp.where(is_asv, 0.5 * height, z)
    return jnp.concatenate([p_xy, zz[None]])


def cap_at(slot, robot, rs, lights, med: MediumEst, occ_p, h, p3, phys, is_water):
    """Capability of one sensor slot for one hypothesis point p3 with physics phys; p_det includes believed LOS."""
    m = getattr(robot, slot.mount)
    pt = rs.cam_pt if slot.pt == "cam" else jnp.zeros(2)
    pose = mount_pose(rs, m, pt, believed=True)
    los = ray_pclear(occ_p, h, pose.pos, p3)
    lv = jax.vmap(lambda lp: ray_pclear(occ_p, h, lp, p3, 48))(lights.pos)
    amb = med.ambient_lux
    medium = medium_from(is_water, med.c530, med.inv_vis, amb)
    cap = slot.module.capability(slot.spec, pose, lights, lv, p3, phys, medium)
    return cap._replace(p_det=cap.p_det * los * (m.present > 0))


def believed_lights(robot, rs):
    return robot_lights(robot, rs, believed=True)
