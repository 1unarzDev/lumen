"""Capability tables: the planner's cheap sensor model (SYSTEM.md D9; SCOUT §0 note on lookahead cost).

Once per decision, each sensor slot's capability is evaluated on a grid of (nominal shape, range, off-axis angle,
lamp level) with the robot's BELIEVED medium estimate and its own mount geometry: camera at the origin looking
along +x, target at (r cos a, r sin a, z), lamps aimed at the target within their pan/tilt limits at the given level. ASV wave attitude is
averaged over a few phases (rings move with roll/pitch). Rollouts then use table lookups instead of the full
physics. The table is also the "capability fingerprint" the learned policy will read (D14).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.types import SensorPose
from ..platform.robot import _aim_pt, body_R, camera_omega, los_rate, mount_pose
from ..sense.measure import camera_blur_kw, medium_from, robot_lights
from ..belief import model as M
from ..world import catalog as C
import numpy as np

LEVELS = jnp.array([0.0, 0.25, 0.5, 1.0])    # lamp level options (fraction of max flux)
ROV_ALT = 2.5          # m; default ROV altitude hold (EpisodeCfg.altitude): tables place ROV targets on the believed seabed
ALT_OPTIONS = (1.0, 1.75, 2.5, 3.5)   # ROV altitude choices (m) for capability-optimal altitude (alt_auto)
NR, NA = 24, 7


class CapTable(NamedTuple):
    r_grid: jnp.ndarray      # [NR]
    a_grid: jnp.ndarray      # [NA] off-axis angle (rad), >= 0
    pd: jnp.ndarray          # [NS, NR, NA, NLV]
    p_shape: jnp.ndarray     # [NS, NR, NA, NLV]
    p_colour: jnp.ndarray
    p_warm: jnp.ndarray
    sig_xr: jnp.ndarray      # [NS, NR, NA, NLV]
    sig_r: jnp.ndarray
    sig_z: jnp.ndarray
    # colour modes (2026-12-06): pd above is the expectation over the robot's colour prior (model.DARK_PRIOR) of a
    # grey target (pd_nom) and a black one (pd_dark); tracks condition on their own colour posterior instead.
    # None: table without colour modes (tests, LUMEN_MODEL_OLD=colour builds pd_nom = pd_dark = pd)
    pd_nom: jnp.ndarray = None
    pd_dark: jnp.ndarray = None
    # vertical beam (2026-12-06): pd = pd_beam x the vertical-FOV gate of a target on the table's assumed seabed
    # (the planner's view: targets on the believed seabed at the commanded altitude). pd_beam, pd_nom and pd_dark are
    # the same capability with the target moved vertically into the beam (beam_view); the belief multiplies them by
    # the gate at the hypothesis' own believed point (vfov), so the beam is applied once, with the real geometry.
    # None: no separate in-beam table (LUMEN_MODEL_OLD=vfov, omni sensors and the ASV: pd_beam = pd)
    pd_beam: jnp.ndarray = None
    # rotation-rate axis (blur-aware robot model, 2026-12-07): the same table at extra camera rotation rates W_GRID
    # (rad/s, added in quadrature to the table's nominal line-of-sight rate), every field stacked on a leading axis.
    # The fields above are the W_GRID[0] = 0 slice (no turn, no slew: the table before). rate_view interpolates.
    # None: no rate axis (sensors without motion blur; LUMEN_MODEL_OLD=blurw)
    wv: "CapTable" = None


# camera rotation rates of the table's rate axis (rad/s): 0 = the nominal table (wave + own speed); 0.3 ~ the ASV's
# median course-over-ground turn rate while moving (0.145) to its p90 (0.67); 1.0 ~ the ROV's yaw-to-gaze limit (0.8)
W_GRID = np.array([0.0, 0.3, 1.0], np.float32)


def blur_aware(slot):
    """The camera's table carries the rotation-rate axis (blur in truth and LUMEN_MODEL_OLD lacks blurw)."""
    return camera_blur_kw(slot) and not M.old("blurw")


def wave_rate2(robot):
    """Mean square camera rotation rate from the nominal wave roll/pitch the tables already contain (phases averaged,
    sea state 1.5 as in build): the part of the gyro rate that is not turn or slew."""
    wv = 2.0 * jnp.pi / robot.hull.wave_T
    return 0.5 * ((robot.hull.roll_amp * 1.5 * wv) ** 2 + (robot.hull.pitch_amp * 1.5 * 1.13 * wv) ** 2)


def extra_rate(robot, rs):
    """The robot's own camera rotation rate beyond the table's nominal (proprioceptive: gyro + gimbal encoders,
    rs.cam_w), sqrt(max(|cam_w|^2 - wave_rate2, 0)): hull turn + pan/tilt slew."""
    return jnp.sqrt(jnp.maximum(jnp.sum(rs.cam_w ** 2) - wave_rate2(robot), 0.0))


_RATE_FIELDS = ("pd", "p_shape", "p_colour", "p_warm", "sig_xr", "sig_r", "sig_z", "pd_nom", "pd_dark", "pd_beam")


def rate_view(tab, w):
    """The table at extra camera rotation rate w (rad/s): linear in w between W_GRID nodes, clamped at the ends.
    Tables without a rate axis are returned unchanged."""
    if tab.wv is None:
        return tab
    W = jnp.asarray(W_GRID)
    i = jnp.clip(jnp.searchsorted(W, w) - 1, 0, W.shape[0] - 2)
    t = jnp.clip((w - W[i]) / (W[i + 1] - W[i]), 0.0, 1.0)
    upd = {}
    for f in _RATE_FIELDS:
        a = getattr(tab.wv, f)
        if a is not None:
            upd[f] = (1.0 - t) * a[i] + t * a[i + 1]
    return tab._replace(**upd)


def rate_mix(tab, w, frac):
    """A rollout point whose looks are a share frac at extra rotation rate w and the rest at 0: the table mixture
    (pD and attribute probabilities are linear in the table, so this is the expected look). No rate axis: unchanged."""
    if tab.wv is None:
        return tab
    hi = rate_view(tab, w)
    return tab._replace(**{f: (1.0 - frac) * getattr(tab, f) + frac * getattr(hi, f)
                           for f in _RATE_FIELDS if getattr(tab, f) is not None})


def beam_view(tab):
    """The table the belief reads: in-beam pD (to be gated by vfov at the believed point) when the table has one."""
    return tab if tab.pd_beam is None else tab._replace(pd=tab.pd_beam)


def hview(slot, robot, rs):
    """(believed sensor rotation, horizontal half-angle): the sensor-frame horizontal FOV test of eval_points (hfov)."""
    from ..platform.robot import mount_pose
    m = getattr(robot, slot.mount)
    pt = rs.cam_pt if slot.pt == "cam" else jnp.zeros(2)
    return mount_pose(rs, m, pt, believed=True).R, slot.module.fov(slot.spec)[0]


def belief_points(tab, omni, sensor_pos, bore_yaw, pts, shape_idx, lev_idx, pd=None, hv=None):
    """eval_points as the belief uses it: the in-beam table (beam_view; pd overrides the pD array, e.g. a colour
    mode) interpolated linearly in range. The lower envelope (lo) guarded against interpolating across a vertical-beam
    edge baked into the table; the in-beam table has no such edge (the gate is applied exactly at the point), and the
    envelope under-predicted every falling stretch of the curve (camera 6-8 m: 0.31 vs truth 0.56, predcheck
    2026-12-06). Tables without pd_beam (ASV, omni sensors, LUMEN_MODEL_OLD=vfov) keep the envelope."""
    t = beam_view(tab)
    if pd is not None:
        t = t._replace(pd=pd)
    return eval_points(t, omni, sensor_pos, bore_yaw, pts, shape_idx, lev_idx, pd_lo=tab.pd_beam is None, hv=hv)


def _into_beam(spos, R, half_v, p, margin=0.97, n_iter=30):
    """p [3] moved vertically (same horizontal position) to the nearest sensor-frame elevation inside +-half_v
    (x margin); unchanged if it is already inside. Bisection on z: elevation rises monotonically with z."""
    def el(z):
        v = (p.at[2].set(z) - spos) @ R
        return jnp.arctan2(v[2], jnp.sqrt(v[0] ** 2 + v[1] ** 2))
    e0 = el(p[2])
    tgt = jnp.clip(e0, -margin * half_v, margin * half_v)

    def body(_, lh):
        lo, hi = lh
        mid = 0.5 * (lo + hi)
        up = el(mid) < tgt
        return jnp.where(up, mid, lo), jnp.where(up, hi, mid)
    lo, hi = jax.lax.fori_loop(0, n_iter, body, (spos[2] - 100.0, spos[2] + 100.0))
    return jnp.where(jnp.abs(e0) <= half_v, p, p.at[2].set(0.5 * (lo + hi)))


def r_grid_for(r_max):
    # denser at short range, where identity lives
    u = jnp.linspace(0.0, 1.0, NR)
    return 0.5 + (r_max - 0.5) * u ** 1.6


COLOUR_SLOTS = ("cam", "lidar")     # sensors whose detection depends on surface reflectance (RGB / 905 nm)


def build(slot, robot, rs, med_est, is_water, is_asv, r_max, half_h, alt=ROV_ALT):
    m = getattr(robot, slot.mount)
    r_grid = r_grid_for(r_max)
    a_grid = jnp.linspace(0.0, jnp.minimum(half_h, jnp.pi), NA)
    medium = medium_from(is_water, med_est.c530, med_est.inv_vis, med_est.ambient_lux)
    # expectation over the robot's turbidity uncertainty (model.C_SIG; water optics only: sonar ignores c530)
    c_exp = bool(is_water) and slot.module.__name__.rsplit(".", 1)[-1] != "sonar" and M.C_SIG > 0 and not M.old("csig")
    if c_exp:
        c_nodes = med_est.c530 * jnp.exp(M.C_SIG * jnp.asarray(M.C_NODES))
        media = jax.vmap(lambda c: medium_from(is_water, c, med_est.inv_vis, med_est.ambient_lux))(c_nodes)
    # canonical robot: at origin, yaw 0; keep the true mount offsets and the robot's depth
    z0 = (rs.pos + rs.nav_err)[2]
    phases = jnp.array([0.0, 1.6, 3.2, 4.8]) if is_asv else jnp.array([0.0])
    half_v = slot.module.fov(slot.spec)[1]
    split_beam = (not M.old("vfov")) and not is_omni(slot) and not (isinstance(is_asv, bool) and is_asv)
    blur = camera_blur_kw(slot)
    nw = W_GRID.shape[0] if blur_aware(slot) else 1
    ws = jnp.asarray(W_GRID[:nw])

    def at(shape_k, r, a, lev, ph, phys, wx):
        st = rs._replace(pos=jnp.array([0.0, 0.0, z0]), yaw=jnp.zeros(()), nav_err=jnp.zeros(3),
                         roll=rs.roll * 0 + robot.hull.roll_amp * jnp.sin(ph) * 1.5,
                         pitch=rs.pitch * 0 + robot.hull.pitch_amp * jnp.cos(ph) * 1.5)
        Rb = body_R(st)
        cam_pos = Rb @ m.offset + st.pos
        ph_t = jax.tree.map(lambda x: x[shape_k], phys)
        # ASV targets float at the surface; ROV targets lie on the believed seabed (altitude hold), not at the robot's
        # depth: near seabed targets are 20-70 deg below the horizon (real4 ROV traces)
        zt = jnp.where(is_asv, 0.5 * ph_t.height, z0 - alt + 0.5 * ph_t.height)
        p3 = jnp.array([cam_pos[0] + r * jnp.cos(a), cam_pos[1] + r * jnp.sin(a), zt])   # range from the sensor (W10)
        # azimuth: vehicle yaw or pan points the sensor (off-axis angle a is the table axis); elevation: the mount's
        # own pitch plus, for a tilt gimbal, tilt toward the target within its limits (fixed mounts: tilt range 0)
        elev = jnp.arctan2(zt - cam_pos[2], r)
        tilt = jnp.clip(elev - m.pitch0, m.tilt_lim[0], m.tilt_lim[1])
        pose = mount_pose(st, m, jnp.array([0.0, tilt]), believed=True)
        gate = jnp.ones(())
        if split_beam:      # in-beam capability + the assumed-seabed gate (ASV under a traced flag: unchanged)
            gate = jnp.where(is_asv, 1.0, vfov_gate(pose.pos, pose.R, half_v, p3[None])[0])
            p3 = jnp.where(is_asv, p3, _into_beam(pose.pos, pose.R, half_v, p3))
        # lamps aimed at the target as far as each lamp's own pan/tilt allows (a fixed lamp keeps its mount axis).
        # Before 2026-12-06 every lamp was co-aimed at every table target, so a fixed lamp on a 0.75 m side boom was
        # credited with on-axis light on a seabed target 0.5 m ahead and 2.5 m down (table pD 0.30, truth 0.05 at
        # c 2.2 /m): the belief predicted detections the hardware could not deliver
        lamp_pt = jax.vmap(lambda lm: _aim_pt(st, lm, p3, jnp.zeros(2)))(robot.lamps)
        lights = robot_lights(robot, st._replace(lamp_level=jnp.full_like(st.lamp_level, lev),
                                                 lamp_duty=jnp.ones_like(st.lamp_duty), lamp_pt=lamp_pt))
        # motion blur (sense/measure.camera_blur_kw): the robot's nominal line-of-sight rate for a look from this
        # table pose: the wave roll/pitch rates of the same nominal sea state as the attitude above, and its own
        # current speed along the heading (nav). Yaw turns and gimbal slew are not in the tables (no turn is assumed)
        kw = {}
        if blur:
            wv = 2.0 * jnp.pi / robot.hull.wave_T
            r_rate = robot.hull.roll_amp * 1.5 * wv * jnp.cos(ph)
            p_rate = -robot.hull.pitch_amp * 1.5 * 1.13 * wv * jnp.sin(ph)
            cw = camera_omega(st._replace(yaw_rate=jnp.zeros(())), m, jnp.array([0.0, tilt]), r_rate, p_rate,
                              jnp.zeros(2))
            v_own = jnp.array([1.0, 0.0, 0.0]) * jnp.linalg.norm(rs.vel[:2])
            l0 = los_rate(cw, pose.pos, v_own, p3, jnp.zeros(3))
            # rotation-rate axis: extra turn / slew rate wx in quadrature (nw == 1: the table before, exactly)
            kw = dict(ang_rate=l0 if nw == 1 else jnp.sqrt(l0 ** 2 + wx ** 2))
        cap_in = lambda md: slot.module.capability(slot.spec, pose, lights, jnp.ones(lights.pos.shape[0]), p3, ph_t, md,
                                                   **kw)
        if c_exp:
            cap = jax.tree.map(lambda x: jnp.tensordot(jnp.asarray(M.C_WEIGHTS), x, 1), jax.vmap(cap_in)(media))
        else:
            cap = cap_in(medium)
        return cap, gate

    def caps_for(phys, shapes):
        def over_phase(s, r, a, lev, wx):
            caps = jax.vmap(lambda ph: at(s, r, a, lev, ph, phys, wx))(phases)
            return jax.tree.map(lambda x: x.mean(0), caps)

        # only the camera sees the lamps (lidar, sonar, LWIR do not): lamp-independent sensors are evaluated at one
        # level and broadcast (4x fewer evaluations)
        levs = LEVELS if slot.name == "cam" else LEVELS[:1]
        # the (shape, range, angle, level) grid as ONE flat batch axis (same points, same per-point computation as
        # four nested vmaps). Nested vmaps gave rank-9 intermediates, on which XLA's GPU priority fusion ran for tens
        # of minutes (ASV camera tables > 1 h, speed worker 2026-12-07)
        g = jnp.meshgrid(shapes, r_grid, a_grid, levs, indexing="ij")
        flat = tuple(x.ravel() for x in g)
        grid = lambda wx: jax.tree.map(lambda x: x.reshape(g[0].shape + x.shape[1:]),
                                       jax.vmap(lambda s, r, a, lv: over_phase(s, r, a, lv, wx))(*flat))
        if nw == 1:
            caps = jax.tree.map(lambda x: x[None], grid(ws[0]))
        else:
            # the rotation-rate axis one rate at a time (lax.map: one copy of the graph, the flat grid's memory; as
            # a fifth factor of the flat axis the ASV build needed 26.6 GB at E 32)
            caps = jax.lax.map(grid, ws)                     # [NW, NS, NR, NA, NLV, ...]
        if slot.name == "cam":
            return caps
        return jax.tree.map(lambda x: jnp.repeat(x, LEVELS.shape[0], axis=4), caps)

    n0 = M.NOMINAL.width.shape[0]
    ds = ()
    if slot.name in COLOUR_SLOTS and not M.old("colour"):
        # black mode, evaluated only for the classes the prior gives a black member (fewer evaluations)
        w = np.clip(np.where(is_asv, M.DARK_PRIOR["asv"], M.DARK_PRIOR["rov"]) * M.DARK_PRIOR_SCALE, 0.0, 1.0) \
            if isinstance(is_asv, bool) else None
        if w is None:                       # traced domain flag: evaluate every class, select the prior by domain
            ds = np.arange(C.N_SHAPE)
            wj = jnp.where(is_asv, M.DARK_PRIOR["asv"], M.DARK_PRIOR["rov"]) * M.DARK_PRIOR_SCALE
            wj = jnp.clip(wj, 0.0, 1.0)
        else:
            ds = np.nonzero(w > 0)[0]
            wj = jnp.asarray(w)
    if len(ds):
        # grey rows and black rows in ONE batched evaluation (rows n0.. of the stacked physics are the black mode):
        # one copy of the capability graph instead of two. Same per-element computation; a second copy doubled the
        # camera table graph and its GPU compile grew superlinearly (ASV tables > 1 h on a 3090, speed worker 12-07)
        both = jax.tree.map(lambda x, y: jnp.concatenate([x, y]), M.NOMINAL, M.DARK)
        ca_w, ga_w = caps_for(both, jnp.concatenate([jnp.arange(n0), n0 + jnp.asarray(ds)]))
    else:
        ca_w, ga_w = caps_for(M.NOMINAL, jnp.arange(n0))
    pres = (m.present > 0).astype(jnp.float32) * (r_grid >= slot.crop_r)[None, :, None, None]

    def finish(ca, ga):
        if len(ds):
            caps, gate = jax.tree.map(lambda x: x[:n0], ca), ga[:n0]
            cd = jax.tree.map(lambda x: x[n0:], ca)
        else:
            caps, gate = ca, ga
        pd_nom = caps.p_det * pres
        pd_dark, pd = pd_nom, pd_nom
        if len(ds):
            pd_dark = pd_nom.at[jnp.asarray(ds)].set(cd.p_det * pres)
            pd = (1.0 - wj)[:, None, None, None] * pd_nom + wj[:, None, None, None] * pd_dark
        pd_beam = None
        if split_beam:
            pd_beam, pd = pd, pd * gate
        return CapTable(r_grid=r_grid, a_grid=a_grid, pd=pd, p_shape=caps.p_attr[..., 0],
                        p_colour=caps.p_attr[..., 1], p_warm=caps.p_attr[..., 2], sig_xr=caps.sigma_xr,
                        sig_r=caps.sigma_r, sig_z=caps.sigma_z, pd_nom=pd_nom, pd_dark=pd_dark, pd_beam=pd_beam)

    # per rotation rate (cheap array ops on the evaluated grid); the W_GRID[0] slice is the table itself
    tabs = [finish(jax.tree.map(lambda x: x[k], ca_w), ga_w[k]) for k in range(nw)]
    if nw == 1:
        return tabs[0]
    return tabs[0]._replace(wv=jax.tree.map(lambda *xs: jnp.stack(xs), *tabs))


def lookup(tab: CapTable, field, shape_idx, r, a, lev_idx, lo=False):
    """Bilinear in range, nearest in angle and level. shape_idx/r/a broadcast together.
    lo=True: lower envelope of the two range bins instead of interpolation. The belief's miss and clearing updates use
    it: linear interpolation smears a fixed sonar's vertical-beam edges (table 0.31 where truth is 0, LOG 2026-12-06),
    and a predicted miss that cannot happen erases a track or unexplored intensity."""
    arr = getattr(tab, field)
    ir = jnp.clip(jnp.searchsorted(tab.r_grid, r) - 1, 0, NR - 2)
    r0, r1 = tab.r_grid[ir], tab.r_grid[ir + 1]
    w = jnp.clip((r - r0) / (r1 - r0), 0.0, 1.0)
    ia = jnp.clip(jnp.round(a / jnp.maximum(tab.a_grid[-1], 1e-6) * (NA - 1)).astype(jnp.int32), 0, NA - 1)
    out_a = a > tab.a_grid[-1] + 1e-6
    a0, a1 = arr[shape_idx, ir, ia, lev_idx], arr[shape_idx, ir + 1, ia, lev_idx]
    v = jnp.minimum(a0, a1) if lo else (1 - w) * a0 + w * a1
    beyond = r > tab.r_grid[-1]
    return jnp.where(out_a | beyond, 1e3 if field.startswith("sig") else 0.0, v)


def level_index(level):
    return jnp.argmin(jnp.abs(LEVELS - level))


def eval_points(tab: CapTable, omni, sensor_pos, bore_yaw, pts, shape_idx, lev_idx, pd_lo=False, hv=None):
    """Table capability at world points pts [N, 3] for a sensor at sensor_pos looking along bore_yaw.
    hv = (R, half_h) (hview, belief): a point inside the sensor-frame horizontal FOV is read at the table's last
    angle bin when its world azimuth lies beyond it. The table's angle axis is the world azimuth of seabed points and
    ends at the sensor's horizontal half-angle, but a pitched sensor sees farther round at close range (a target 1 m
    ahead and 2 m below a -40 deg camera at 50 deg world azimuth is in its +-35 deg image): the belief gave those
    detections pD 0 and sigma 10 m, so they never reached their track (ROV dev seeds: 6-14 % of the camera's detections
    of tracked targets, run/assoc.py). LUMEN_MODEL_OLD=hfov: no test (pD 0 beyond the last bin)."""
    d = pts[:, :2] - sensor_pos[None, :2]
    r = jnp.sqrt(jnp.sum(d * d, axis=1))          # table range axis is horizontal (target depth is built in)
    az = jnp.arctan2(d[:, 1], d[:, 0]) - bore_yaw
    a = jnp.abs(jnp.arctan2(jnp.sin(az), jnp.cos(az)))
    if hv is not None:
        Rs, half_h = hv
        v = (pts - sensor_pos[None]) @ Rs
        inh = (v[:, 0] > 0) & (jnp.abs(jnp.arctan2(v[:, 1], v[:, 0])) <= half_h)
        a = jnp.where(inh, jnp.minimum(a, tab.a_grid[-1]), a)
    a = jnp.where(omni, 0.0, a)
    f = lambda k: lookup(tab, k, shape_idx, r, a, lev_idx)
    return dict(pd=lookup(tab, "pd", shape_idx, r, a, lev_idx, lo=pd_lo), p_shape=f("p_shape"), p_colour=f("p_colour"), p_warm=f("p_warm"),
                sig_xr=f("sig_xr"), sig_r=f("sig_r"), sig_z=f("sig_z"), r=r)


def is_omni(slot):
    return slot.name == "lidar"


def build_suite(suite, robot, rs, med_est, is_water, is_asv, alt=ROV_ALT):
    """One CapTable per slot (tuple aligned with suite). Built once per decision epoch; used by belief and planner.
    alt: ROV altitude above the seabed the tables assume (targets on the seabed)."""
    out = []
    for slot in suite:
        hh, hv, rmin, rmax = slot.module.fov(slot.spec)
        out.append(build(slot, robot, rs, med_est, is_water, is_asv, jnp.minimum(rmax, 150.0), jnp.minimum(hh, jnp.pi),
                         alt))
    return tuple(out)


def coverage_score(tabs, r_max=20.0, cue_id=False):
    """Seabed coverage of a suite's tables (nominal ball, full light): area (m^2) where any sensor detects plus area
    where the camera identifies (shape x colour), on a common polar grid (both sides of the boresight). Used to choose
    the ROV altitude: the camera wants to fly low, the sonar wants grazing height.
    cue_id (EpisodeCfg.alt_mode 2): the detection area counts as cues, each worth the probability that a look at the
    cued contact identifies it beyond chance: det_area x p_id + ident_area, p_id = max over the grid of
    pD x (p_shape - 1/K_s)/(1 - 1/K_s) x (p_colour - 1/K_c)/(1 - 1/K_c) (the best single identifying look this altitude
    offers; 0 for a sensor that does not identify). The class-aware picture counts a target only once its class is
    right, so detection area the camera cannot follow up is worth nothing; in water where the camera still identifies
    at every option p_id is ~equal and the choice is the old one. Before (False): detection area at full weight, so in
    turbid water (camera term ~0 everywhere) the sonar's grazing footprint chose 1.75 m, where the camera cannot
    identify a seabed contact at all and Q-hat is flat (stress rov_harbour / crowded / kitchen_sink, 2026-12-07)."""
    import math
    from ..world import catalog as C
    r = jnp.linspace(0.25, r_max, 80)
    a = jnp.linspace(0.0, math.pi / 2, 19)
    R_, A_ = jnp.meshgrid(r, a, indexing="ij")
    miss = jnp.ones_like(R_)
    ident = jnp.zeros_like(R_)
    p_id = jnp.zeros(())
    L = LEVELS.shape[0] - 1
    ks, kc = C.N_SHAPE, C.N_COLOUR
    for tab in tabs:
        pd = lookup(tab, "pd", C.BALL, R_, A_, L)
        miss = miss * (1.0 - pd)
        ps = lookup(tab, "p_shape", C.BALL, R_, A_, L)
        pc = lookup(tab, "p_colour", C.BALL, R_, A_, L)
        ident = jnp.maximum(ident, pd * ps * pc)
        above = pd * jnp.clip((ps - 1.0 / ks) / (1.0 - 1.0 / ks), 0.0, 1.0) * \
            jnp.clip((pc - 1.0 / kc) / (1.0 - 1.0 / kc), 0.0, 1.0)
        p_id = jnp.maximum(p_id, jnp.max(above))
    w = (r * (r[1] - r[0]))[:, None] * (a[1] - a[0]) * 2.0
    det_area = jnp.sum((1.0 - miss) * w)
    if cue_id:
        return det_area * p_id + jnp.sum(ident * w)
    return det_area + jnp.sum(ident * w)


def sensor_elev(slot, robot, rs):
    """Believed boresight elevation (rad) and half vertical FOV of a slot as it actually points now (mount pitch +
    current tilt). The tables assume a tilt gimbal points at each target; the belief must apply the real tilt."""
    from ..platform.robot import mount_pose
    m = getattr(robot, slot.mount)
    pt = rs.cam_pt if slot.pt == "cam" else jnp.zeros(2)
    pose = mount_pose(rs, m, pt, believed=True)
    return jnp.arcsin(jnp.clip(pose.R[2, 0], -1.0, 1.0)), slot.module.fov(slot.spec)[1]


def vfov_factor(spos, elev_b, half_v, pts, soft=0.03):
    """OLD (LUMEN_MODEL_OLD=vfov): soft indicator that points pts [N, 3] lie inside the vertical FOV around boresight
    elevation elev_b, in world-frame elevation. Wrong off-axis for a pitched sensor (predcheck 2026-12-06: the -25 deg
    sonar at 1.75 m altitude sees a seabed point 10 m out at 40-60 deg azimuth, sensor-frame elevation 9.4 / 3.0 deg
    inside its +-10 deg beam, while this factor gave 0.05) and the soft edge cut in-beam targets (1.3 deg margin ->
    0.68)."""
    d = jnp.sqrt(jnp.sum((pts[:, :2] - spos[None, :2]) ** 2, axis=1))
    el = jnp.arctan2(pts[:, 2] - spos[2], jnp.maximum(d, 1e-3))
    return jax.nn.sigmoid((half_v - jnp.abs(el - elev_b)) / soft)


def vfov_gate(spos, R, half_v, pts):
    """Points pts [N, 3] inside the vertical FOV of a sensor at spos with believed rotation R (columns: boresight,
    left, up): sensor-frame elevation within +-half_v, the same hard edge as truth (phys/camera._in_view,
    phys/sonar.capability). Azimuth is the table's own axis. The belief multiplies it onto the in-beam table
    (beam_view), so the beam counts once, at the hypothesis' believed point rather than the table's assumed seabed."""
    v = (pts - spos[None]) @ R
    el = jnp.arctan2(v[:, 2], jnp.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2))
    return (jnp.abs(el) <= half_v).astype(jnp.float32)


def vfov(slot, robot, rs, pts):
    """The robot's vertical-FOV factor for points pts [N, 3] with its sensor as it points now (believed pose)."""
    from ..platform.robot import mount_pose
    m = getattr(robot, slot.mount)
    pt = rs.cam_pt if slot.pt == "cam" else jnp.zeros(2)
    pose = mount_pose(rs, m, pt, believed=True)
    half_v = slot.module.fov(slot.spec)[1]
    if M.old("vfov"):
        return vfov_factor(pose.pos, jnp.arcsin(jnp.clip(pose.R[2, 0], -1.0, 1.0)), half_v, pts)
    return vfov_gate(pose.pos, pose.R, half_v, pts)


def sensor_frame(slot, robot, rs):
    """Believed sensor position and boresight yaw (the robot's own view of where its sensor points)."""
    from ..platform.robot import mount_pose
    m = getattr(robot, slot.mount)
    pt = rs.cam_pt if slot.pt == "cam" else jnp.zeros(2)
    pose = mount_pose(rs, m, pt, believed=True)
    return pose.pos, jnp.arctan2(pose.R[1, 0], pose.R[0, 0])
