"""Truth -> measurements (SYSTEM.md D1, D3): one look per sensor per step.

For each sensor slot of a robot and each target slot: true sensor pose (with the unknown extrinsic bias), truth
line of sight and path-averaged medium by ray cast, lamp-to-target visibility per lamp, the sensor module's
capability, a Bernoulli draw, noise in the sensor frame, attribute reports drawn from p_attr. Detections are
reported in the robot's BELIEVED frame (navigation error added) and carry no truth id except in a diagnostic field.
False alarms are drawn from the module's clutter density over its footprint. Map evidence: horizontal beams of
range-capable sensors return first-hit ranges against true geometry.

A `Suite` is static: a tuple of SensorSlot(name, module, spec, mount). Modules follow the protocol in
core/types.py plus fov(spec) and power_w(spec).
"""
from __future__ import annotations

import os as _os
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.types import ClutterCtx, Lights, Medium, N_ATTR, SurfacePhys, TargetPhys
from ..platform.robot import los_rate, mount_pose
from ..world import catalog as C
from ..world.raycast import ray_first_hit, ray_vis
from . import colour as _COL
from . import medium_jax as _MJ

NF = 8          # false-alarm slots per sensor per look (default)
# Per-module slot counts. Lidar: the recalibrated fog clutter (phys/lidar.py, CHECK_lidar_fog_stf.md §10) gives up
# to ~23 false clusters per look on the ASV VLP-16 (V_K ~100 m); with 8 slots the cap bound with P ~1 at V_K 44-130 m.
# 40 slots keep P(cap binds) <= 6e-4 at every V_K 15-200 m with rain/sea clutter added (tests/test_world_items.py).
NF_BY_MODULE = {"lidar": 40}
# Camera false alarms: apparent size of a detector false alarm, as a fraction of frame height (sqrt(w h) / n_v),
# log-uniform between the 5th and 95th percentiles of unmatched YOLO11s-PoLaRIS detections on Pohang (conf >= 0.25,
# left camera, 2048 x 1080; day n = 4587: 16.6-162 px; night n = 356: 28-243 px; CDF ~linear in log size over that
# decade). Range follows from the reported class's catalog size, as a monocular ranger would place it:
# r = sqrt(w h)_class / (q * 2 tan(half_v)). SWEPT Q_LO [0.01, 0.03], Q_HI [0.1, 0.25].
FA_Q_LO, FA_Q_HI = 0.015, 0.15
R_HULL = 0.5    # m: no camera false alarm is placed inside the robot (ASSUMED hull half-length, BlueROV2/WAM-V class)
NR_GRID = 48    # log-spaced range bins for false-alarm sampling (clutter piles up just beyond the crop)
N_BEAMS = 90    # map-evidence beams per range sensor per look


class SensorSlot(NamedTuple):
    name: str       # 'cam' | 'lidar' | 'sonar' | 'thermal'
    module: object  # python module with the sensor protocol
    spec: object
    mount: str      # attribute of platform.robot.Robot holding the Mount
    pt: str         # 'cam' (uses RobotState.cam_pt) or 'fixed'
    maps: bool      # contributes map evidence (lidar, sonar)
    crop_r: float = 0.0   # processing crop: detections/clusters closer than this are discarded (hull, spray, fog
                          # halo). Field-practice point-cloud stacks crop a box around the boat before clustering.


class Dets(NamedTuple):
    valid: jnp.ndarray      # [M] bool
    pos: jnp.ndarray        # [M, 3] believed world frame
    attr: jnp.ndarray       # [M, N_ATTR] int, -1 = not reported
    gid: jnp.ndarray        # [M] diagnostic truth id (-1 false alarm); NEVER read by belief or planners


class MapRays(NamedTuple):
    origin: jnp.ndarray     # [3] believed sensor position
    dirs: jnp.ndarray       # [B, 3] unit directions (believed)
    rng: jnp.ndarray        # [B] measured first-hit range or max range
    hit: jnp.ndarray        # [B] bool


def medium_from(domain_is_water, c530, inv_vis, ambient_lux):
    """Path medium from the truth/believed fields via lumen/sense/medium_jax.py (W2 optics, traceable)."""
    return _MJ.medium_from(domain_is_water, c530, inv_vis, ambient_lux)


def robot_lights(robot, rs, believed=False) -> Lights:
    poses = jax.vmap(lambda m, pt: mount_pose(rs, m, pt, believed))(robot.lamps, rs.lamp_pt)
    axis = poses.R[:, :, 0]
    on = (robot.lamps.present > 0) & (rs.lamp_level > 0)
    return Lights(pos=poses.pos, axis=axis, half_angle=robot.lamp_half, flux_lm=robot.lamp_flux * rs.lamp_level,
                  duty=rs.lamp_duty, sync_id=jnp.zeros(robot.lamp_half.shape, jnp.int32), on=on.astype(jnp.float32))


def target_point(T, is_asv):
    up = jnp.where(is_asv, 0.5 * T.phys.height, 0.0)
    return T.pos + jnp.stack([jnp.zeros_like(up), jnp.zeros_like(up), up], axis=-1)


def true_spec(slot, world):
    """The world's sensor: the slot's nominal spec x the world's per-seed multipliers (world.sens, gen.SENS_NAMES).
    Truth only; the robot's tables keep slot.spec."""
    sv = getattr(world, "sens", None)
    if sv is None:
        return slot.spec
    sp, mod = slot.spec, slot.module.__name__.rsplit(".", 1)[-1]
    if mod == "camera":
        return sp._replace(n50_det=sp.n50_det * sv[0], p_max=jnp.minimum(sp.p_max * sv[1], 1.0),
                           k_struct=sp.k_struct * sv[2])
    if mod == "thermal":
        return sp._replace(n50_det=sp.n50_det * sv[3], n50_rec=sp.n50_rec * sv[3],
                           sigma_clutter=sp.sigma_clutter * sv[4])
    if mod == "sonar":
        return sp._replace(disc_q=sp.disc_q * sv[5])
    return sp


def nf_of(slot):
    return NF_BY_MODULE.get(slot.module.__name__.rsplit(".", 1)[-1], NF)


def _fields(world):
    return jnp.stack([world.medium.c530, 1.0 / jnp.maximum(world.medium.vis_m, 1.0)])


def ambient_at(world, z):
    return world.medium.ambient_lux * jnp.exp(world.medium.kd * jnp.minimum(z, 0.0))


# Motion blur (2026-12-07, Liam: fix before the tag). The camera's image of a target smears by the line-of-sight
# angular rate x exposure x focal length (phys/camera.capability ang_rate): hull yaw rate, wave roll/pitch rates,
# pan/tilt slew and relative translation (platform/robot.los_rate). Before this change truth passed no rate (zero
# blur). LUMEN_WORLD_OLD=blur restores zero blur in truth and in the robot's tables (A/B only).
BLUR_OFF = "blur" in _os.environ.get("LUMEN_WORLD_OLD", "").split(",")


def _cur3(world):
    """Water current as a 3-vector: the hull moves at vel + current over ground, targets' vel is over ground."""
    return jnp.concatenate([world.medium.current, jnp.zeros(1)])


def camera_blur_kw(slot):
    """True if this slot's module takes a motion-blur rate (the visible camera)."""
    return (not BLUR_OFF) and slot.module.__name__.rsplit(".", 1)[-1] == "camera"


def look(slot: SensorSlot, world, robot, rs, lights, key, cfg):
    """One look of one sensor at every target + false alarms. Returns Dets with NT + nf_of(slot) slots."""
    is_asv = cfg.domain == "asv"
    is_water = 0.0 if is_asv else 1.0
    T = world.targets
    m = getattr(robot, slot.mount)
    pt = rs.cam_pt if slot.pt == "cam" else jnp.zeros(2)
    pose = mount_pose(rs, m, pt)
    pose_b = mount_pose(rs, m, pt, believed=True)
    fields = _fields(world)
    tp = target_point(T, is_asv)
    spec_t = true_spec(slot, world)

    blur_kw = camera_blur_kw(slot)

    def one(p_t, phys_t, v_t):
        clear, fm = ray_vis(world.geom, fields, cfg.h, pose.pos, p_t, cfg.ray_samples)
        lv = jax.vmap(lambda lp: ray_vis(world.geom, fields, cfg.h, lp, p_t, cfg.ray_samples // 2)[0])(lights.pos)
        e_amb = ambient_at(world, p_t[2])
        med = medium_from(is_water, fm[0], fm[1], e_amb)
        kw = dict(ang_rate=los_rate(rs.cam_w, pose.pos, rs.vel + _cur3(world), p_t, v_t)) if blur_kw else {}
        cap = slot.module.capability(spec_t, pose, lights, lv, p_t, phys_t, med, **kw)
        # illuminant of the target for the colour-error law (sense/colour.py): ambient share and ambient colour
        e_lamp = _COL.lamp_lux(lights, lv, p_t, med.c[1])
        share = e_amb / jnp.maximum(e_amb + e_lamp, 1e-12)
        cct = _COL.CCT_DEFAULT if world.medium.amb_cct is None else world.medium.amb_cct
        rgb = _COL.ambient_rgb(cct, -p_t[2], med.c, world.medium.kd, med.omega) if is_water else _COL.ambient_rgb(cct)
        return cap, clear, share, rgb

    cap, clear, amb_share, amb_rgb = jax.vmap(one)(tp, T.phys, T.vel)
    seen_ok = T.alive & (T.exposed | (not is_asv))
    p = cap.p_det * clear * seen_ok * (m.present > 0)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    det = (jax.random.uniform(k1, p.shape) < p) & (jnp.linalg.norm(tp - pose.pos, axis=1) >= slot.crop_r)
    # noise in the true sensor frame: range along LOS, horizontal cross-range, vertical
    d = tp - pose.pos
    r = jnp.linalg.norm(d, axis=1, keepdims=True)
    u = d / jnp.maximum(r, 1e-6)
    zhat = jnp.array([0.0, 0.0, 1.0])
    xr = jnp.cross(zhat, u)
    xr = xr / jnp.maximum(jnp.linalg.norm(xr, axis=1, keepdims=True), 1e-6)
    n = jax.random.normal(k2, (u.shape[0], 3))
    meas = tp + u * (cap.sigma_r * n[:, 0])[:, None] + xr * (cap.sigma_xr * n[:, 1])[:, None] \
        + zhat[None, :] * (cap.sigma_z * n[:, 2])[:, None]
    # extrinsic misalignment: the robot interprets the true-frame direction with its nominal (unbiased) frame
    rel = jnp.einsum("ij,nj->ni", pose.R.T, meas - pose.pos)
    meas_b = pose_b.pos + jnp.einsum("ij,nj->ni", pose_b.R, rel)
    if is_asv:
        meas_b = meas_b.at[:, 2].set(0.0)          # ASV: picture lives on the surface plane
    # attributes
    truth_attr = jnp.stack([T.phys.shape, T.phys.colour, T.phys.warm], axis=1)
    nvals = jnp.array([7, 7, 2])
    ua = jax.random.uniform(k3, truth_attr.shape)
    wrong = (truth_attr + 1 + jax.random.randint(k4, truth_attr.shape, 0, 64) % (nvals - 1)) % nvals
    # colour errors lean toward the illuminant's colour when the target is ambient-lit (lamp-lit: uniform as above)
    pw = jax.vmap(_COL.wrong_colour_probs)(jnp.clip(T.phys.colour, 0, C.N_COLOUR - 1), amb_rgb, amb_share)
    wcol = jax.random.categorical(jax.random.fold_in(k4, 11), jnp.log(pw + 1e-30))
    wrong = wrong.at[:, 1].set(wcol.astype(wrong.dtype))
    attr = jnp.where(ua < cap.p_attr, truth_attr, wrong)
    attr = jnp.where(cap.p_attr > 0, attr, -1)
    dets = Dets(valid=det, pos=meas_b, attr=attr.astype(jnp.int32), gid=jnp.where(det, T.gid, -1))
    fa = false_alarms(slot, pose, pose_b, world, cfg, jax.random.fold_in(key, 7), is_water,
                      jnp.linalg.norm(rs.vel[:2]), robot)
    return jax.tree.map(lambda a, b: jnp.concatenate([a, b]), dets, fa)


_REPORTS = {"camera": (True, True, False), "thermal": (False, False, True), "stub": (True, True, False)}


def false_alarms(slot, pose, pose_b, world, cfg, key, is_water, speed=0.0, robot=None):
    NFs = nf_of(slot)
    modname = slot.module.__name__.rsplit(".", 1)[-1]
    half_h, half_v, r_min, r_max = slot.module.fov(slot.spec)
    r0 = jnp.maximum(jnp.maximum(r_min, slot.crop_r), R_HULL)   # no false alarm inside the hull (all modules)
    r = r0 * (r_max / r0) ** jnp.linspace(0.0, 1.0, NR_GRID + 1)
    rc = 0.5 * (r[1:] + r[:-1])
    dr = r[1:] - r[:-1]
    # clutter from the medium AT the sensor (a fog bank or plume around the robot is what makes clutter)
    ny, nx = world.medium.c530.shape
    jj = jnp.clip((pose.pos[0] / cfg.h).astype(jnp.int32), 0, nx - 1)
    ii = jnp.clip((pose.pos[1] / cfg.h).astype(jnp.int32), 0, ny - 1)
    med = medium_from(is_water, world.medium.c530[ii, jj], 1.0 / jnp.maximum(world.medium.vis_m[ii, jj], 1.0),
                      world.medium.ambient_lux)
    ctx = ClutterCtx(sea_state=world.medium.sea_state, rain_mm_h=world.medium.rain_mm_h,
                     bottom_depth=jnp.asarray(1e3), bottom_sb_db=world.geom.sb_db, clutter_density=jnp.asarray(0.0),
                     speed_mps=jnp.asarray(speed, jnp.float32))
    dens = slot.module.clutter_density(true_spec(slot, world), pose, med, ctx, rc)
    lam = dens * 2 * jnp.minimum(half_h, jnp.pi) * rc * dr
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    lam_tot = jnp.sum(lam)
    rb = jax.random.categorical(k2, jnp.log(lam + 1e-12), shape=(NFs,))
    rr = rc[rb] + (jax.random.uniform(k3, (NFs,)) - 0.5) * dr[rb]
    # a false alarm reports exactly the attributes this sensor type reports (camera: shape+colour, thermal: warm;
    # lidar/sonar: none), with uniformly random values
    rep = _REPORTS.get(modname, (False, False, False))
    nvals = jnp.array([C.N_SHAPE, C.N_COLOUR, 2])
    ra = (jax.random.uniform(jax.random.fold_in(k5, 7), (NFs, N_ATTR)) * nvals[None]).astype(jnp.int32)
    if modname == "camera":
        # a camera false alarm is a detector box: count = the detector's per-frame budget (clutter_density is
        # fa / (Omega r^2), so dens * Omega * r^2 recovers fa per frame; integrating it over a range sector instead
        # multiplied the budget by ln(r_max / r0) / (2 half_v), ~9-10x), apparent size log-uniform (FA_Q_LO..HI of the
        # frame height), range = the reported class's size over that angular size (monocular size cue). Before
        # 2026-12-06: log-uniform in range from 0.1 m, so ~20-25 % sat inside the robot (< 0.5 m).
        om = 4.0 * jnp.minimum(half_h, jnp.pi) * half_v
        lam_tot = dens[0] * om * rc[0] ** 2
        q = jnp.exp(jnp.log(FA_Q_LO) + jax.random.uniform(k3, (NFs,)) * (jnp.log(FA_Q_HI) - jnp.log(FA_Q_LO)))
        s_cls = jnp.sqrt(jnp.asarray([C.SHAPE_PHYS[i]["width"] * C.SHAPE_PHYS[i]["height"] for i in range(C.N_SHAPE)],
                                     jnp.float32))[jnp.clip(ra[:, 0], 0, C.N_SHAPE - 1)]
        rr = jnp.clip(s_cls / (q * 2.0 * jnp.tan(half_v)), jnp.maximum(r0, R_HULL), r_max)
    count = jnp.minimum(jax.random.poisson(k1, lam_tot), NFs)
    az = (jax.random.uniform(k4, (NFs,)) * 2 - 1) * jnp.minimum(half_h, jnp.pi)
    el = (jax.random.uniform(k5, (NFs,)) * 2 - 1) * half_v * 0.5
    dirs = jnp.stack([jnp.cos(el) * jnp.cos(az), jnp.cos(el) * jnp.sin(az), jnp.sin(el)], axis=1)
    # underwater, no return comes from beyond the seabed: a downward-looking sensor's clutter lies in the water column
    # up to where its ray meets the floor (UATD measured FLS clutter on the insonified seabed). Before 2026-12-06 sonar
    # false alarms sat up to 40 m out, metres below the seabed, outside every predicted footprint, so they became
    # permanent false tracks that camera detections then classed (LOG). Truth side: reads the true floor.
    dw = jnp.einsum("ij,nj->ni", pose.R, dirs)
    hgt = pose.pos[2] - world.geom.floor[ii, jj]
    r_hit = jnp.where(dw[:, 2] < -1e-3, hgt / jnp.maximum(-dw[:, 2], 1e-3), jnp.inf)
    rr = jnp.where(is_water > 0, jnp.minimum(rr, r_hit), rr)
    p = pose_b.pos + rr[:, None] * jnp.einsum("ij,nj->ni", pose_b.R, dirs)
    p = jnp.where(is_water > 0, p, p.at[:, 2].set(0.0))
    attr = jnp.where(jnp.asarray(rep)[None], ra, -1)
    # an absent sensor reports nothing, false alarms included (before 2026-12-06 a removed camera still reported
    # random-class false alarms that could class lidar tracks, and a removed sonar kept reporting clutter)
    present = getattr(robot, slot.mount).present > 0 if robot is not None else True
    return Dets(valid=(jnp.arange(NFs) < count) & present, pos=p, attr=attr.astype(jnp.int32), gid=jnp.full(NFs, -1))


def map_rays(slot: SensorSlot, world, robot, rs, cfg, key, lights=None):
    """Horizontal fan of beams across the sensor's horizontal FOV (level in the world frame), first-hit ranges.
    Range sensors (lidar, sonar) reach max_map_range. A camera (module with map_range_lit) gives free space out to
    where it would have seen a large surface under its own lamps and ambient light, and no farther than the seabed
    seen at the top edge of its view (SYSTEM.md D7): without it a robot with no range sensor never had free space in
    its map, believed line of sight through unknown cells (p_occ 0.5 each) was ~0.5^n, its camera could not start a
    track and frontier methods had no goals (ROV cam+lamps ablation, auc 0 for lumen and stack, 2026-12-06)."""
    m = getattr(robot, slot.mount)
    pt = rs.cam_pt if slot.pt == "cam" else jnp.zeros(2)
    pose = mount_pose(rs, m, pt)
    pose_b = mount_pose(rs, m, pt, believed=True)
    half_h, half_v, r_min, r_max = slot.module.fov(slot.spec)
    is_water = 0.0 if cfg.domain == "asv" else 1.0
    # clutter from the medium AT the sensor (a fog bank or plume around the robot is what makes clutter)
    ny, nx = world.medium.c530.shape
    jj = jnp.clip((pose.pos[0] / cfg.h).astype(jnp.int32), 0, nx - 1)
    ii = jnp.clip((pose.pos[1] / cfg.h).astype(jnp.int32), 0, ny - 1)
    med = medium_from(is_water, world.medium.c530[ii, jj], 1.0 / jnp.maximum(world.medium.vis_m[ii, jj], 1.0),
                      world.medium.ambient_lux)
    surf = SurfacePhys(rho_nir=world.geom.rho_nir, ts_db_m2=world.geom.sb_db)
    rmax = jnp.minimum(slot.module.max_map_range(true_spec(slot, world), pose, med, surf), r_max)
    if hasattr(slot.module, "map_range_lit"):
        lights = robot_lights(robot, rs) if lights is None else lights
        # slant range along the boresight from the full camera model (lamps + ambient). The module's ambient-only
        # max_map_range is not used: it ignores the detector's DN gate and claims 20-30 m at 0.001-0.01 lux, where
        # the full model detects nothing
        r_s = slot.module.map_range_lit(true_spec(slot, world), pose, lights, med)
        el_up = jnp.arcsin(jnp.clip(pose.R[2, 0], -1.0, 1.0)) + half_v                      # top edge of the view
        hgt = pose.pos[2] - world.geom.floor[ii, jj]
        d_floor = jnp.where((is_water > 0) & (el_up < -1e-3), hgt / jnp.tan(jnp.maximum(-el_up, 1e-3)), jnp.inf)
        rmax = jnp.minimum(r_s * jnp.cos(jnp.clip(el_up, -jnp.pi / 2, jnp.pi / 2)), d_floor)
        rmax = jnp.minimum(rmax, r_max)
    hh = jnp.minimum(half_h, jnp.pi * (1 - 1.0 / N_BEAMS))
    az = jnp.linspace(-hh, hh, N_BEAMS)
    fwd = pose.R[:, 0]
    yaw = jnp.arctan2(fwd[1], fwd[0])
    a = yaw + az
    dirs = jnp.stack([jnp.cos(a), jnp.sin(a), jnp.zeros_like(a)], axis=1)
    origin = pose.pos.at[2].set(jnp.where(is_water > 0, pose.pos[2], 0.3))
    rng, hit = jax.vmap(lambda d: ray_first_hit(world.geom, cfg.h, origin, d, rmax, cfg.ray_samples))(dirs)
    rng = rng + 0.05 * jax.random.normal(key, rng.shape)
    valid = (m.present > 0) & (rmax > 0)
    return MapRays(origin=pose_b.pos, dirs=dirs, rng=jnp.where(valid, rng, 0.0), hit=hit & valid)


R_VIEW = 5.0    # m: path over which the robot's camera-based turbidity reading averages (ASSUMED, SWEPT 2-8; see below)


def view_turbidity(world, robot, rs, cfg, r_view=R_VIEW):
    """The robot's turbidity reading (beam attenuation c530, 1/m) along its camera's view, a measurement it takes
    (SYSTEM.md D2, D7). Stand-in for estimating attenuation from its own images: the decay of scene contrast with
    range across the view and the backscatter veil under its own lamps both integrate the water IN FRONT of the camera
    out to its working range, so the reading is the path mean of the true c530 field along the camera's horizontal
    heading from the camera out to r_view (ray_vis path means, like truth sensing). It replaced a point reading at
    the robot's own position (2026-12-06; LUMEN_MODEL_OLD=medview), which sat in the robot's thruster wash (stirred
    sediment centred 0.5 m aft, world/sediment.py): believed c 0.30 vs 0.17 on the camera's path at 1.75 m altitude,
    1.04 vs 0.64 at 1 m, and the camera table's pD at 6 m drops from 0.79 to 0.05 between c 0.18 and 0.32 (predcheck).
    A hovering robot whose wash surrounds it still reads it, as a real camera would. r_view 5 m: the camera's
    identification-to-detection range in harbour water (ASSUMED, SWEPT 2-8). The reading carries the world's
    per-mission calibration offset world.med_bias (gen.MED_BIAS_SIG; None = 1); per-reading noise is added by the
    runner (EpisodeCfg.med_noise)."""
    m = robot.cam
    pose = mount_pose(rs, m, rs.cam_pt)
    fwd = pose.R[:, 0]
    hz = jnp.sqrt(fwd[0] ** 2 + fwd[1] ** 2)
    yaw = jnp.where(hz > 1e-3, jnp.arctan2(fwd[1], fwd[0]), rs.yaw)
    p1 = pose.pos + r_view * jnp.array([jnp.cos(yaw), jnp.sin(yaw), 0.0])
    _, fm = ray_vis(world.geom, _fields(world), cfg.h, pose.pos, p1, 32)
    mb = getattr(world, "med_bias", None)       # per-mission calibration offset of the reading (gen.med_bias)
    return fm[0] if mb is None else fm[0] * mb
