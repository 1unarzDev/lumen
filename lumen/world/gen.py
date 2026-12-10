"""Procedural truth worlds for the ASV (night harbour/lake) and ROV (turbid harbour seabed) families (SYSTEM.md D5).

`make_world(cfg, seed, **overrides) -> World` (numpy leaves on the host); `stack(worlds)` -> batched jnp World.
Every world draws its own target count, motion, births and medium; none of it reaches planners (REALITY §2).
Distributions are rows in docs/SOURCES.md (world.gen.*); most are scenario-design choices and are swept.
"""
from __future__ import annotations

import math
import os as _os

import jax
import jax.numpy as jnp
import numpy as np

from ..core.types import TargetPhys
from . import catalog as C
from .state import (MOT_DRIFT, MOT_MOORED, MOT_STATIC, MOT_SWIM, Geometry, MediumField, Targets, World, WorldCfg)

ASV_CFG = WorldCfg(domain="asv", nx=200, ny=200, h=1.0, nt=40, ray_samples=192)
ROV_CFG = WorldCfg(domain="rov", nx=160, ny=160, h=0.5, nt=32, ray_samples=160)

# scenario distributions
AMBIENT_LUX_NIGHT = (0.001, 0.01, 0.1)     # moonless, quarter moon, full moon (SOURCES world.gen.ambient)
# Lit harbour night (ASV): quay/area lighting spills onto the water. Spatially uniform ambient, log-uniform between
# 0.3 lx (CHECK_camera_maritime.md §5: Pohang canal at night, effective ambient on targets >= 0.3-3 lx) and 10 lx
# (EN 12464-2 outdoor work places, harbour quays / waiting quays / gangways: maintained Em 10 lx, Uo 0.25; on the
# quay itself, so the upper end for the water). Drawn with probability P_LIT_HARBOUR (ASSUMED scenario mix, SWEPT
# {0, 0.5, 1}) from its own RNG stream, so every other world draw is unchanged by this option.
AMBIENT_LUX_HARBOUR = (0.3, 10.0)
P_LIT_HARBOUR = 0.5
# illuminant colour temperatures (K): moonlight 4100 (camera.AMBIENT_CCT_K, ASSUMED); high-pressure sodium ~2000 K
# (HPS lamps 1900-2200 K CCT, e.g. Philips SON-T datasheets; Planckian approximation of a near-Planckian source);
# white LED area lighting 4000 K (ASSUMED common outdoor LED, SWEPT 3000-5700). HPS:LED share 50:50 (ASSUMED).
CCT_MOON, CCT_HPS, CCT_LED = 4100.0, 2000.0, 4000.0
FOG_VIS_M = (20000.0, 1000.0, 200.0, 50.0)  # clear, haze, light fog, fog
WATER_C530 = (0.151, 0.25, 0.398, 0.8, 1.5, 2.19)  # Petzold clear .. harbour (water.yaml bands)


def _smooth_noise(rng, ny, nx, scale_cells, amp):
    k = max(2, int(nx / scale_cells))
    coarse = rng.normal(size=(k + 1, k + 1))
    yi = np.linspace(0, k, ny)
    xi = np.linspace(0, k, nx)
    y0 = np.floor(yi).astype(int).clip(0, k - 1)
    x0 = np.floor(xi).astype(int).clip(0, k - 1)
    fy = (yi - y0)[:, None]
    fx = (xi - x0)[None, :]
    fy = fy * fy * (3 - 2 * fy)
    fx = fx * fx * (3 - 2 * fx)
    a = coarse[y0][:, x0]
    b = coarse[y0][:, x0 + 1]
    c = coarse[y0 + 1][:, x0]
    d = coarse[y0 + 1][:, x0 + 1]
    return amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)


def _blob(occ, top, cx, cy, r, h, z_top):
    ny, nx = occ.shape
    ys, xs = np.mgrid[0:ny, 0:nx]
    m = ((xs + 0.5) * h - cx) ** 2 + ((ys + 0.5) * h - cy) ** 2 <= r * r
    occ[m] = True
    top[m] = np.maximum(top[m], z_top) if np.any(occ[m]) else z_top
    return m


def _rect(occ, top, x0, y0, x1, y1, h, z_top):
    j0, j1 = int(max(0, min(x0, x1) / h)), int(math.ceil(max(x0, x1) / h))
    i0, i1 = int(max(0, min(y0, y1) / h)), int(math.ceil(max(y0, y1) / h))
    occ[i0:i1, j0:j1] = True
    top[i0:i1, j0:j1] = z_top


def _free(occ, h, x, y, margin=1.0):
    ny, nx = occ.shape
    r = int(math.ceil(margin / h))
    j, i = int(x / h), int(y / h)
    if not (r <= i < ny - r and r <= j < nx - r):
        return False
    return not occ[i - r:i + r + 1, j - r:j + r + 1].any()


class _T:
    """Target list builder."""

    def __init__(self, nt):
        self.rows = []
        self.nt = nt

    def add(self, rng, shape, colour, pos, motion, speed=0.0, t_birth=0.0, t_death=np.inf, hide=0.0, show=0.0,
            anchor=None, height=None):
        if len(self.rows) >= self.nt:
            return
        self.rows.append(dict(phys=C.phys_row(shape, colour, height=height), pos=np.asarray(pos, np.float32),
                              anchor=np.asarray(pos if anchor is None else anchor, np.float32), motion=motion,
                              speed=speed, t_birth=t_birth, t_death=t_death, hide=hide, show=show))

    def build(self):
        nt = self.nt
        n = len(self.rows)
        z3 = np.zeros((nt, 3), np.float32)
        pos, anchor = z3.copy(), z3.copy()
        f = lambda v=0.0: np.full(nt, v, np.float32)
        i32 = lambda v=0: np.full(nt, v, np.int32)
        width, height, rho_nir, retro, ts, dT = f(1), f(1), f(), f(), f(-60), f()
        rho = np.zeros((nt, 3), np.float32)
        shape, colour, warm, motion, gid = i32(), i32(), i32(), i32(MOT_STATIC), i32(-1)
        speed, tb, td, hide, show = f(), f(np.inf), f(np.inf), f(), f()
        used = np.zeros(nt, bool)
        for k, r in enumerate(self.rows):
            p = r["phys"]
            pos[k], anchor[k] = r["pos"], r["anchor"]
            width[k], height[k], rho[k], rho_nir[k], retro[k] = p["width"], p["height"], p["rho"], p["rho_nir"], p["retro"]
            ts[k], dT[k], shape[k], colour[k], warm[k] = p["ts_db"], p["dT_K"], p["shape"], p["colour"], p["warm"]
            motion[k], speed[k], tb[k], td[k], hide[k], show[k] = r["motion"], r["speed"], r["t_birth"], r["t_death"], r["hide"], r["show"]
            gid[k] = k
            used[k] = True
        phys = TargetPhys(width, height, rho, rho_nir, retro, ts, dT, shape, colour, warm)
        alive = used & (tb <= 0.0)
        return Targets(pos=pos, vel=z3.copy(), anchor=anchor, alive=alive, exposed=np.ones(nt, bool), t_birth=tb,
                       t_death=td, motion=motion, speed=speed, hide_rate=hide, show_rate=show, gid=gid, used=used,
                       phys=phys), n


def _lit_harbour(seed, amb, ov):
    """(ambient lux, illuminant CCT) for the ASV: a lit harbour (P_LIT_HARBOUR) replaces the sky-only ambient.
    Overrides: lit=True/False, ambient_lux (kept as given when lit is not forced), amb_cct."""
    r = np.random.default_rng([seed, 1, 5])
    lit = r.random() < P_LIT_HARBOUR
    lux_lit = float(np.exp(r.uniform(np.log(AMBIENT_LUX_HARBOUR[0]), np.log(AMBIENT_LUX_HARBOUR[1]))))
    cct_lit = CCT_HPS if r.random() < 0.5 else CCT_LED
    lit = bool(ov.get("lit", lit and "ambient_lux" not in ov))
    if lit:
        amb = float(ov.get("ambient_lux", lux_lit)) if "lit" in ov else lux_lit
    return amb, float(ov.get("amb_cct", cct_lit if lit else CCT_MOON))


def make_asv(cfg: WorldCfg, seed: int, t_max: float = 900.0, **ov) -> World:
    rng = np.random.default_rng([seed, 1])
    ny, nx, h = cfg.ny, cfg.nx, cfg.h
    W, H = nx * h, ny * h
    occ = np.zeros((ny, nx), bool)
    top = np.zeros((ny, nx), np.float32)
    # lake shoreline: radial boundary with smooth noise
    ys, xs = np.mgrid[0:ny, 0:nx]
    cx, cy = W / 2, H / 2
    th = np.arctan2((ys + 0.5) * h - cy, (xs + 0.5) * h - cx)
    rr = np.hypot((ys + 0.5) * h - cy, (xs + 0.5) * h - cx)
    harm = sum(rng.normal(0, 0.06) * np.cos(k * th + rng.uniform(0, 2 * np.pi)) for k in range(2, 7))
    R = 0.45 * min(W, H) * (1 + harm)
    land = rr > R
    occ |= land
    top[land] = 2.0
    # islands
    for _ in range(rng.integers(0, 4)):
        r = rng.uniform(3, 9)
        a, d = rng.uniform(0, 2 * np.pi), rng.uniform(0.2, 0.7) * 0.45 * min(W, H)
        _blob(occ, top, cx + d * np.cos(a), cy + d * np.sin(a), r, h, 1.5)
    # home: on the water near the south shore
    home = None
    for d in np.linspace(0.85, 0.5, 20):
        x, y = cx, cy - d * 0.45 * min(W, H)
        if _free(occ, h, x, y, 3.0):
            home = np.array([x, y, 0.0], np.float32)
            break
    if home is None:
        home = np.array([cx, cy, 0.0], np.float32)
    # dock from the shore (east or west), signs on its face
    side = rng.choice([-1, 1])
    dy = rng.uniform(-0.25, 0.25) * H
    x_sh = cx + side * R[int((cy + dy) / h), :].min() * 0.95
    x_end = x_sh - side * 15.0
    _rect(occ, top, min(x_sh, x_end), cy + dy - 1.0, max(x_sh, x_end), cy + dy + 1.0, h, 1.0)
    T = _T(cfg.nt)
    for k in range(rng.integers(2, 4)):
        sx = min(x_sh, x_end) + (k + 1) * abs(x_sh - x_end) / 4.0
        T.add(rng, C.PANEL, rng.choice([C.RED, C.GREEN, C.BLUE, C.YELLOW]), (sx, cy + dy - 1.0 - 0.3, 0.6), MOT_STATIC)
    # gate channel: pairs of tall markers (red left, green right heading north from home)
    gx, gy = home[0], home[1] + 15.0
    heading = rng.uniform(-0.6, 0.6) + np.pi / 2
    for g in range(rng.integers(2, 5)):
        hx, hy = math.cos(heading), math.sin(heading)
        px, py = -hy, hx
        half = rng.uniform(3.0, 5.0)
        for sgn, col in ((1, C.RED), (-1, C.GREEN)):
            x, y = gx + sgn * half * px, gy + sgn * half * py
            if _free(occ, h, x, y, 1.5):
                T.add(rng, C.TALL, col, (x, y, 0.0), MOT_MOORED)
        step = rng.uniform(12, 20)
        gx, gy = gx + step * hx, gy + step * hy
        heading += rng.uniform(-0.5, 0.5)
    # obstacle / task balls scattered over the lake
    def free_pt(margin=2.0):
        for _ in range(200):
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            if _free(occ, h, x, y, margin) and np.hypot(x - home[0], y - home[1]) > 8:
                return x, y
        return cx, cy
    for _ in range(rng.integers(3, 9)):
        x, y = free_pt()
        T.add(rng, C.BALL, rng.choice([C.YELLOW, C.BLACK, C.RED, C.GREEN, C.ORANGE]), (x, y, 0.0), MOT_MOORED)
    # drifting debris
    for _ in range(rng.integers(1, 5)):
        x, y = free_pt()
        T.add(rng, C.DEBRIS, rng.choice([C.WHITE, C.ORANGE, C.BLACK]), (x, y, 0.0), MOT_DRIFT, speed=0.02,
              t_birth=float(rng.choice([0.0, rng.uniform(0, 0.6 * t_max)])))
    # people in water: swim slowly, dive intermittently, some appear later
    for _ in range(rng.integers(0, 4)):
        x, y = free_pt(3.0)
        T.add(rng, C.PERSON, rng.choice([C.ORANGE, C.RED, C.YELLOW, C.BLACK]), (x, y, 0.0), MOT_SWIM,
              speed=rng.uniform(0.05, 0.3), t_birth=float(rng.choice([0.0, rng.uniform(0, 0.5 * t_max)])),
              hide=rng.choice([0.0, 1 / 60.0]), show=1 / 15.0)
    # another vessel crossing
    if rng.random() < 0.5:
        x, y = free_pt(4.0)
        T.add(rng, C.VEHICLE, rng.choice([C.WHITE, C.BLUE]), (x, y, 0.0), MOT_SWIM, speed=rng.uniform(0.5, 1.5))
    tg, _ = T.build()
    vis = np.full((ny, nx), ov.get("vis_m", rng.choice(FOG_VIS_M)), np.float32)
    if rng.random() < 0.3:  # fog bank
        bank = np.exp(-((xs * h - rng.uniform(0, W)) ** 2) / (2 * 30.0 ** 2))
        vis = np.minimum(vis, (vis * (1 - bank) + 40.0 * bank)).astype(np.float32)
    cur_dir = rng.uniform(0, 2 * np.pi)
    wind_dir = rng.uniform(0, 2 * np.pi)
    cur = rng.uniform(0, 0.2)
    wnd = rng.uniform(0, 8)
    amb = float(ov.get("ambient_lux", rng.choice(AMBIENT_LUX_NIGHT)))
    amb, cct = _lit_harbour(seed, amb, ov)
    med = MediumField(c530=np.zeros((ny, nx), np.float32), vis_m=vis, fog_kind=np.int32(0),
                      ambient_lux=np.float32(amb),
                      kd=np.float32(0.0), sea_state=np.float32(ov.get("sea_state", rng.integers(0, 3))),
                      rain_mm_h=np.float32(ov.get("rain_mm_h", rng.choice([0.0, 0.0, 2.0, 8.0]))),
                      current=np.array([cur * np.cos(cur_dir), cur * np.sin(cur_dir)], np.float32),
                      wind=np.array([wnd * np.cos(wind_dir), wnd * np.sin(wind_dir)], np.float32),
                      c_stir=np.zeros((ny, nx), np.float32), amb_cct=np.float32(cct))
    floor = np.full((ny, nx), -1e3, np.float32)
    geom = Geometry(occ=occ, top=top, floor=floor, rho_nir=np.float32(0.3), sb_db=np.float32(-27.0))
    return World(geom=geom, medium=med, targets=tg, t=np.float32(0.0), home=home)


def make_rov(cfg: WorldCfg, seed: int, t_max: float = 900.0, **ov) -> World:
    rng = np.random.default_rng([seed, 2])
    ny, nx, h = cfg.ny, cfg.nx, cfg.h
    W, H = nx * h, ny * h
    ys, xs = np.mgrid[0:ny, 0:nx]
    depth0 = rng.uniform(8, 16)
    floor = (-depth0 + _smooth_noise(rng, ny, nx, 20, 0.5)).astype(np.float32)   # gentle harbour floor (SOURCES world.gen.seabed)
    occ = np.zeros((ny, nx), bool)
    top = np.zeros((ny, nx), np.float32)
    # pier pilings along one edge region
    px0 = rng.uniform(0.1, 0.5) * W
    for a in range(rng.integers(3, 7)):
        for b in range(2):
            x, y = px0 + a * rng.uniform(4, 6), 0.75 * H + b * 5.0
            if x < W - 2:
                _blob(occ, top, x, y, max(0.25, 0.75 * h), h, 0.0)
    # wreck
    if rng.random() < 0.7:
        wx, wy = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.6) * H
        wocc = np.zeros_like(occ)
        _rect(wocc, top, wx - 2, wy - 6, wx + 2, wy + 6, h, 0.0)
        occ |= wocc
        top[wocc] = floor[wocc] + rng.uniform(1.5, 3.0)
    # rocks
    for _ in range(rng.integers(2, 7)):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        mask = ((xs + 0.5) * h - x) ** 2 + ((ys + 0.5) * h - y) ** 2 <= rng.uniform(0.8, 2.5) ** 2
        occ |= mask
        top[mask] = floor[mask] + rng.uniform(0.5, 2.0)
    home = np.array([3.0, 3.0, -1.0], np.float32)
    occ[: int(6 / h), : int(6 / h)] = False

    def free_pt(margin=1.5):
        for _ in range(200):
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            if _free(occ, h, x, y, margin) and np.hypot(x - home[0], y - home[1]) > 6:
                return x, y
        return W / 2, H / 2

    def fl(x, y):
        return float(floor[min(int(y / h), ny - 1), min(int(x / h), nx - 1)])

    T = _T(cfg.nt)
    for _ in range(rng.integers(2, 6)):   # moored marker balls mid-water
        x, y = free_pt()
        z = fl(x, y) + rng.uniform(1.0, 4.0)
        T.add(rng, C.BALL, rng.choice([C.RED, C.GREEN, C.YELLOW, C.ORANGE]), (x, y, z), MOT_MOORED)
    for _ in range(rng.integers(2, 6)):   # mine-like cans on the seabed
        x, y = free_pt()
        T.add(rng, C.CAN, rng.choice([C.BLACK, C.WHITE, C.YELLOW]), (x, y, fl(x, y) + 0.5), MOT_STATIC)
    for _ in range(rng.integers(1, 5)):   # debris on seabed
        x, y = free_pt()
        T.add(rng, C.DEBRIS, rng.choice([C.WHITE, C.ORANGE, C.BLACK]), (x, y, fl(x, y) + 0.15), MOT_STATIC)
    for _ in range(rng.integers(0, 3)):   # divers
        x, y = free_pt()
        z = fl(x, y) + rng.uniform(1.5, 4.0)
        T.add(rng, C.PERSON, rng.choice([C.BLACK, C.YELLOW, C.ORANGE]), (x, y, z), MOT_SWIM,
              speed=rng.uniform(0.2, 0.5), t_birth=float(rng.choice([0.0, rng.uniform(0, 0.5 * t_max)])),
              height=C.DIVER_HEIGHT)
    if rng.random() < 0.4:                # another vehicle
        x, y = free_pt()
        T.add(rng, C.VEHICLE, C.YELLOW, (x, y, fl(x, y) + 3.0), MOT_SWIM, speed=rng.uniform(0.3, 0.7))
    tg, _ = T.build()
    base = ov.get("c530", rng.choice(WATER_C530))
    c = np.full((ny, nx), base, np.float32)
    for _ in range(rng.integers(0, 3)):    # turbidity plumes
        x, y, s = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(5, 15)
        c += (base * rng.uniform(0.5, 2.0) * np.exp(-(((xs + .5) * h - x) ** 2 + ((ys + .5) * h - y) ** 2) / (2 * s * s))).astype(np.float32)
    cur_dir = rng.uniform(0, 2 * np.pi)
    cur = rng.uniform(0, 0.15)
    med = MediumField(c530=c, vis_m=np.full((ny, nx), 1e5, np.float32), fog_kind=np.int32(0),
                      ambient_lux=np.float32(ov.get("ambient_lux", rng.choice(AMBIENT_LUX_NIGHT))),
                      kd=np.float32(0.1 + 0.5 * base), sea_state=np.float32(rng.integers(0, 3)),
                      rain_mm_h=np.float32(0.0),
                      current=np.array([cur * np.cos(cur_dir), cur * np.sin(cur_dir)], np.float32),
                      wind=np.zeros(2, np.float32), c_stir=np.zeros((ny, nx), np.float32),
                      amb_cct=np.float32(ov.get("amb_cct", CCT_MOON)))
    geom = Geometry(occ=occ, top=top, floor=floor, rho_nir=np.float32(0.2), sb_db=np.float32(-27.0))
    return World(geom=geom, medium=med, targets=tg, t=np.float32(0.0), home=home)


# Per-world true detector parameters relative to the robot's nominal (calibrated) model. The robot's capability
# tables use the nominal spec; the world's sensors use nominal x these multipliers, drawn per seed from the sourced
# uncertainty of each fit (SOURCES camera/thermal section, CHECK_camera_maritime.md §10; sonar disc_scale sweep).
# A fielded robot plans with a calibration that is off by about the calibration's own uncertainty. Own RNG stream,
# so every other world draw is unchanged. Overrides: sens_bias=False (all 1), sens=[6 values].
SENS_NAMES = ("cam_n50", "cam_pmax", "cam_kstruct", "th_n50", "th_clutter", "son_disc")
SENS_LO = (0.67, 0.88, 0.80, 0.63, 0.70, 0.30)   # log-uniform bounds except cam_pmax (uniform; p_max capped at 1)
SENS_HI = (1.50, 1.12, 1.26, 1.53, 1.40, 3.00)


def sens_bias(cfg: WorldCfg, seed: int, **ov):
    if "sens" in ov:
        return np.asarray(ov["sens"], np.float32)
    if not ov.get("sens_bias", True):
        return np.ones(len(SENS_NAMES), np.float32)
    r = np.random.default_rng([seed, 9, 1 if cfg.domain == "asv" else 2])
    lo, hi = np.asarray(SENS_LO), np.asarray(SENS_HI)
    v = np.exp(r.uniform(np.log(lo), np.log(hi)))
    v[1] = r.uniform(lo[1], hi[1])
    return v.astype(np.float32)


# Per-mission calibration offset of the robot's camera-based turbidity reading (sense.measure.view_turbidity). The
# per-reading noise (EpisodeCfg.med_noise, 20 % per reading) averages away in the belief's EMA; an attenuation
# estimate from the robot's own images also carries an error that is fixed for the mission (the camera's radiometric
# calibration, the assumed target/background reflectance, the lamp model), which no averaging removes. Drawn per
# world as a median-1 lognormal multiplier, sigma (natural log) MED_BIAS_SIG: ASSUMED 0.25 (about +/-25 % at 1 sigma),
# SWEPT 0-0.5 (env LUMEN_MED_BIAS_SIG). Own RNG stream: every other world draw is unchanged. Overrides:
# med_bias=False (1, the old perfect calibration), med_bias=<float> (that value).
MED_BIAS_SIG = float(_os.environ.get("LUMEN_MED_BIAS_SIG", "0.25"))


def med_bias(cfg: WorldCfg, seed: int, **ov):
    v = ov.get("med_bias", True)
    if v is False:
        return np.float32(1.0)
    if v is not True:
        return np.float32(v)
    r = np.random.default_rng([seed, 9, 1 if cfg.domain == "asv" else 2, 7])
    return np.float32(np.exp(MED_BIAS_SIG * r.standard_normal()))


def make_world(cfg: WorldCfg, seed: int, **ov) -> World:
    sv = {k: ov.pop(k) for k in ("sens", "sens_bias") if k in ov}
    mv = {k: ov.pop(k) for k in ("med_bias",) if k in ov}
    w = (make_asv if cfg.domain == "asv" else make_rov)(cfg, seed, **ov)
    return w._replace(sens=sens_bias(cfg, seed, **sv), med_bias=med_bias(cfg, seed, **mv))


def stack(worlds):
    return jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *worlds)
