"""C1 F2 confined cross-check (push 6h, K1(4)): does F0 (grid LOS + direct photometry, sigma = 0) rank light
placements the way a path tracer with walls and interreflection does?

Geometries: 2-D occupancy grids (h = 0.25 m) of three confined kinds, walls extruded into boxes (scene.extrude_grid)
between a floor and a ceiling: `bend` (corridor bend), `room` (room seen through a door from a corridor), `void`
(drift opening into an irregular cave/rubble void). Clear medium (sigma = 0), lamp 1000 lm nominal, beam half-angle
40 deg (swarm.yaml), target = Lambertian sphere (dark clothing, albedo 0.07, 0.5 m), walls/floor/ceiling albedo 0.2
(PLAN.md frozen C1 levels). Camera, lamps and the target centre lie in the plane z = 0 (0.26 m above the floor).

Placements per geometry (one lamp each, aimed at the target): colo (headlamp, s0 = 0.12 m), boom (1 m from the
camera), station (light robot parked at the bend corner / in the room / in the void) and rnd0..rnd2 (seeded free cells
1.5-6 m from the target, with or without light LOS). Per placement: F0 (lumen.photometry.f0.camera_pd with the grid
LOS table, incidence 'sphere' = env default) and F2 renders of the target disc, interreflection on (path max_depth 128)
and off (max_depth 2 = direct only). Both tiers go through f0ref.detect (same camera/noise model); the ranking metric
is camera SNR (P3-gate pattern), P_d reported too. F2 disc-mean radiance x 1.5 = F0's sphere convention (Lambert
sphere geometric albedo 2/3 rho: Phi_L(0) = 1 calibration). Kendall tau-b F0 vs F2-full per geometry; verdict
statistic = mean per-geometry tau (P3-gate pattern), pooled within-geometry tau reported alongside.

  python -m lumen.f2.confined plan --out CELLS.json [--n-per-kind 8 --seed 0 --jobs 6]
  python -m lumen.f2.confined run --cells CELLS.json --job J --out DIR      (-> DIR/f2c_jobJJJJ.jsonl, metrics.json)
  python -m lumen.f2.confined analyze DIR [DIR ...] [--json OUT] [--csv OUT]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import zlib

import numpy as np

H = 0.25                 # grid cell (m)
Z_FLOOR = -0.26          # floor below the robot plane (m); sphere radius 0.25 sits on it
R_T = 0.25               # target sphere radius (m)
KINDS = ("bend", "room", "void")
PLACEMENTS = ("colo", "boom", "station", "rnd0", "rnd1", "rnd2")
FLUX_LEVELS = (1000.0, 100.0, 300.0, 1500.0, 3000.0)     # 1000 nominal; others = linear rescale (sensitivity)
LEVELS = {"flux_lm": 1000.0, "theta_deg": 40.0, "rho_target": 0.07, "rho_wall": 0.2, "s0_m": 0.12}
VARIANT = "llvm_ad_mono"
MI_DEPS = ["mitsuba==3.9.1", "drjit==1.5.0"]


# ============================================================================================ geometries
def _free_clear(occ):
    """Free cells whose 8 neighbours are free (room for the 0.5 m target / a robot)."""
    p = np.pad(occ, 1, constant_values=True)
    bad = np.zeros_like(occ)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            bad |= p[1 + di:1 + di + occ.shape[0], 1 + dj:1 + dj + occ.shape[1]]
    return ~bad


def _c(m, lo=1):
    return max(lo, int(round(m / H)))


def gen_bend(rng):
    w, la, lb = _c(rng.uniform(1.25, 2.5), 4), _c(rng.uniform(6, 10)), _c(rng.uniform(4, 8))
    ny, nx = w + lb + 2, la + 2
    occ = np.ones((ny, nx), bool)
    occ[1:1 + w, 1:1 + la] = False                       # leg A along +x
    occ[1:1 + w + lb, 1 + la - w:1 + la] = False         # leg B up (+y) at the far end
    if rng.random() < 0.5:                               # a pillar/crate in leg A sometimes
        s = _c(rng.uniform(0.3, 0.6))
        i0 = 1 + int(rng.integers(0, max(1, w - s)))
        j0 = 1 + int(rng.integers(la // 3, max(la // 3 + 1, la - w - s - 2)))
        occ[i0:i0 + s, j0:j0 + s] = True
    cam = (1 + w // 2, 1 + _c(1.0))
    junction = [(i, j) for i in range(1, 1 + w) for j in range(1 + la - w, 1 + la)]
    station_region = [(i, j) for i in range(1 + w + _c(1.0), 1 + w + lb - 1) for j in range(1 + la - w, 1 + la)]
    return occ, cam, junction, station_region, 2.4


def gen_room(rng):
    wc, lc = _c(rng.uniform(1.5, 2.5), 6), _c(rng.uniform(9, 13))
    rw, rd = _c(rng.uniform(4, 7)), _c(rng.uniform(4, 7))
    door = _c(rng.uniform(0.9, 1.25), 4)
    off = int(rng.integers(_c(2.0), max(_c(2.0) + 1, lc - rw)))
    ny, nx = 1 + wc + 1 + rd + 1, lc + 2
    occ = np.ones((ny, nx), bool)
    occ[1:1 + wc, 1:1 + lc] = False                      # corridor
    r0 = 2 + wc                                          # room rows r0 .. r0+rd-1
    j0r, j1r = 1 + off, min(1 + off + rw, nx - 1)
    occ[r0:r0 + rd, j0r:j1r] = False
    d0 = int(rng.integers(j0r + 1, max(j0r + 2, j1r - door - 1)))
    occ[1 + wc, d0:d0 + door] = False                    # door in the dividing wall
    for _ in range(int(rng.integers(0, 3))):             # furniture
        s1, s2 = _c(rng.uniform(0.5, 1.2)), _c(rng.uniform(0.5, 1.2))
        i = int(rng.integers(r0 + 2, max(r0 + 3, r0 + rd - s1 - 1)))
        j = int(rng.integers(j0r + 1, max(j0r + 2, j1r - s2 - 1)))
        occ[i:i + s1, j:j + s2] = True
    occ[1 + wc - 1:1 + wc + 2, d0:d0 + door] = occ[1 + wc - 1:1 + wc + 2, d0:d0 + door] & False
    dx = int(rng.choice([-1, 1])) * _c(rng.uniform(1.0, 3.0))
    cam = (1 + max(1, wc // 3), int(np.clip(d0 + door // 2 + dx, 2, nx - 3)))
    room = [(i, j) for i in range(r0 + _c(1.0), r0 + rd - 1) for j in range(j0r + 1, j1r - 1)]
    return occ, cam, room, room, 2.4


def gen_void(rng):
    dw, dl = _c(rng.uniform(1.0, 1.5), 4), _c(rng.uniform(3, 6))
    ax, ay = rng.uniform(2.5, 4.0), rng.uniform(2.0, 3.5)
    nyc, nxc = _c(2 * ay) + 4, _c(2 * ax) + 4
    ny, nx = max(nyc, dw + 4), dl + nxc + 1
    occ = np.ones((ny, nx), bool)
    yc = ny // 2
    occ[yc - dw // 2:yc - dw // 2 + dw, 1:dl + 2] = False              # drift along +x
    ii, jj = np.mgrid[0:ny, 0:nx]
    X, Y = (jj + 0.5) * H, (ii + 0.5) * H
    cx, cy = (dl + 1) * H + ax, (yc + 0.5) * H
    ang = np.arctan2(Y - cy, X - cx)
    rr = 1.0 + sum(rng.uniform(-0.12, 0.12) * np.cos(k * ang + rng.uniform(0, 2 * math.pi)) for k in (2, 3, 5))
    chamber = ((X - cx) / ax) ** 2 + ((Y - cy) / ay) ** 2 <= rr ** 2
    occ &= ~chamber
    for _ in range(int(rng.integers(1, 4))):                           # rubble blobs / rock intrusions
        bx, by = cx + rng.uniform(-0.6, 0.6) * ax, cy + rng.uniform(-0.6, 0.6) * ay
        br = rng.uniform(0.3, 0.8)
        occ |= (X - bx) ** 2 + (Y - by) ** 2 <= br * br
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    cam = (yc, 1 + _c(0.75))
    void = [(i, j) for i in range(ny) for j in range(dl + 2, nx) if chamber[i, j]]
    return occ, cam, void, void, float(rng.uniform(1.2, 2.5))


GENERATORS = {"bend": gen_bend, "room": gen_room, "void": gen_void}


def _xy(c):
    return ((c[1] + 0.5) * H, (c[0] + 0.5) * H)


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1]) * H


def make_geometry(kind: str, seed: int, max_tries: int = 50) -> dict:
    """Occupancy grid + camera/target/placement cells for one confined geometry (deterministic in kind, seed)."""
    from ..world.grid import Grid
    for t in range(max_tries):
        rng = np.random.default_rng([int(seed), zlib.crc32(kind.encode()), t])
        occ, cam, tgt_region, st_region, ceil_h = GENERATORS[kind](rng)
        ok = _free_clear(occ)
        if occ[cam] or not ok[cam]:
            continue
        g = Grid(occ, H)
        cands = [c for c in tgt_region if ok[c] and g.visible(cam, c) and 2.0 <= _d(cam, c) <= 12.0]
        if not cands:
            continue
        tgt = cands[int(rng.integers(len(cands)))]
        st = [c for c in st_region if ok[c] and c != tgt and g.visible(c, tgt) and 1.2 <= _d(c, tgt) <= 5.0]
        if not st:
            continue
        cen = np.mean(np.array(st_region, float), axis=0)
        station = min(st, key=lambda c: (c[0] - cen[0]) ** 2 + (c[1] - cen[1]) ** 2)
        if kind == "bend":                          # "parked at the corner": nearest the junction in leg B
            station = min(st, key=lambda c: c[0])
        # boom: a free cell ~1 m from the camera, most perpendicular to the view direction
        v = np.array(_xy(tgt)) - np.array(_xy(cam))
        v /= np.linalg.norm(v)
        boom = [(i, j) for i in range(occ.shape[0]) for j in range(occ.shape[1])
                if not occ[i, j] and abs(_d((i, j), cam) - 1.0) <= 0.2 and g.visible(cam, (i, j))]
        if not boom:
            continue
        boom = max(boom, key=lambda c: (g.visible(c, tgt), abs(v[0] * (_xy(c)[1] - _xy(cam)[1]) - v[1] * (_xy(c)[0] - _xy(cam)[0]))))
        taken = {cam, tgt, station, boom}
        pool = [(i, j) for i in range(occ.shape[0]) for j in range(occ.shape[1])
                if ok[i, j] and (i, j) not in taken and 1.5 <= _d((i, j), tgt) <= 6.0 and _d((i, j), cam) >= 0.75]
        if len(pool) < 3:
            continue
        rnd = [pool[k] for k in rng.choice(len(pool), 3, replace=False)]
        cells = {"colo": cam, "boom": boom, "station": station, "rnd0": rnd[0], "rnd1": rnd[1], "rnd2": rnd[2]}
        return {"id": f"{kind}-{seed:03d}", "kind": kind, "seed": int(seed), "try": t, "occ": occ,
                "ny": occ.shape[0], "nx": occ.shape[1], "cam": cam, "tgt": tgt, "cells": cells,
                "light_los": {k: bool(c == cam or g.visible(c, tgt)) for k, c in cells.items()},
                "z_ceil": Z_FLOOR + ceil_h}
    raise RuntimeError(f"no valid {kind} geometry for seed {seed}")


def placement_light(geo: dict, name: str, flux: float = None, theta_deg: float = None) -> dict:
    """Light dict (x, y, aim, theta, flux) for a placement, aimed at the target centre."""
    flux = LEVELS["flux_lm"] if flux is None else flux
    th = math.radians(LEVELS["theta_deg"] if theta_deg is None else theta_deg)
    cx, cy = _xy(geo["cam"])
    tx, ty = _xy(geo["tgt"])
    if name == "colo":
        v = np.array([tx - cx, ty - cy]) / math.hypot(tx - cx, ty - cy)
        x, y = cx - v[1] * LEVELS["s0_m"], cy + v[0] * LEVELS["s0_m"]   # s0 to the left of the lens
    else:
        x, y = _xy(geo["cells"][name])
    return {"x": float(x), "y": float(y), "aim": float(math.atan2(ty - y, tx - x)), "theta": th, "flux": float(flux)}


# ============================================================================================ F0
def _camp():
    from ..params import load_domain
    from ..photometry import f0 as ph
    dom = load_domain("swarm")
    return ph.camera_params(dom.modality("camera"), dom.sim.get("ambient_e", 0.0))


def f0_signal(geo: dict, name: str, grid=None) -> dict:
    """F0 (grid LOS, sigma = 0, sphere incidence) per-pixel signal electrons at the target for one placement."""
    from ..photometry import f0 as ph
    from ..world.grid import Grid
    grid = grid or Grid(geo["occ"], H)
    camp = _camp()
    L = placement_light(geo, name)
    lc = geo["cam"] if name == "colo" else geo["cells"][name]
    lig = ph.make_lights(L["x"], L["y"], L["aim"], L["theta"], L["flux"], cells=[grid.idx(*lc)])
    tgt = ph.target_params(LEVELS["rho_target"], 0.0, math.radians(2.0), 2 * R_T, 1.0, incidence="sphere")
    out = ph.camera_pd(_xy(geo["cam"]), np.array([_xy(geo["tgt"])]), lig, ph.medium_vec(0.0), camp, tgt,
                       grid=grid, cells_idx=np.array([grid.idx(*geo["tgt"])]), n_quad=16, pd_floor=0.0,
                       force_b=True)
    return {"n_sig": float(out.n_sig[0]), "b": float(out.b[0]), "pd": float(out.pd[0]), "snr": float(out.snr[0])}


def detect_from(n_sig: float, b: float, r: float, scale: float = 1.0) -> dict:
    from . import f0ref
    camp = _camp()
    npx = (2 * R_T * camp[3] / max(r, 0.1)) ** 2
    return f0ref.detect(n_sig * scale, b * scale, camp, npx)


# ============================================================================================ F2
def _mi():
    from . import scene as S
    mi = S.mi_init(variant=VARIANT, threads=int(os.environ.get("LUMEN_THREADS", os.environ.get("OMP_NUM_THREADS",
                                                                                              "4"))))
    assert mi.variant() == VARIANT, f"F2 confined needs {VARIANT}, got {mi.variant()}"
    return mi


def scene_dict(geo: dict, lights: list, sensor: dict, max_depth: int, rho_wall: float = None,
               target: bool = True, rho_target: float = None, rr_depth: int = 1000) -> dict:
    from . import scene as S
    mi = _mi()
    rw = LEVELS["rho_wall"] if rho_wall is None else rho_wall
    V, F = S.extrude_grid(geo["occ"], H, Z_FLOOR, geo["z_ceil"])
    d = {"type": "scene", "integrator": {"type": "path", "max_depth": int(max_depth), "rr_depth": int(rr_depth)},
         "walls": S.wall_mesh("walls", V, F, rw), "sensor": sensor}
    for k, L in enumerate(lights):
        for tag, e in S.spot_emitters(L, z=0.0).items():
            d[f"light{k}{tag}"] = e
    if target:
        tx, ty = _xy(geo["tgt"])
        d["target"] = {"type": "sphere", "center": [tx, ty, 0.0], "radius": R_T,
                       "bsdf": {"type": "diffuse", "reflectance": {"type": "uniform", "value": float(
                           LEVELS["rho_target"] if rho_target is None else rho_target)}}}
    return d


FOV_PAD = 1.15            # film half-width / disc angular radius (tangent space)


def _target_sensor(geo, film):
    """Narrow camera on the target disc. Returns (sensor dict, disc fraction of the film, range r)."""
    from . import scene as S
    cx, cy = _xy(geo["cam"])
    tx, ty = _xy(geo["tgt"])
    r = math.hypot(tx - cx, ty - cy)
    half = math.asin(R_T / r)
    fov = math.degrees(2 * math.atan(FOV_PAD * math.tan(half)))
    sens = {"type": "perspective", "fov": fov, "fov_axis": "x", "near_clip": 1e-3, "far_clip": 1e4,
            "to_world": S._look((cx, cy, 0.0), (tx, ty, 0.0)),
            "film": {"type": "hdrfilm", "width": film, "height": film, "rfilter": {"type": "box"},
                     "pixel_format": "luminance"},
            "sampler": {"type": "independent", "sample_count": 16}}
    return sens, math.pi / (4 * FOV_PAD ** 2), r


def render_target(geo: dict, name: str, max_depth: int, *, film: int = 24, spp: int = 16, rel_tol: float = 0.03,
                  min_passes: int = 4, max_passes: int = 256, time_cap_s: float = 60.0,
                  rho_wall: float = None) -> dict:
    """Adaptive render of one placement -> disc-mean target-borne radiance L (cd/m^2): the film is rendered with
    the target at its albedo (L1) and black (L0) with identical seeds; L = mean(L1 - L0) / disc fraction (the
    background and the disc edge cancel; P3-gate pattern). Passes of `spp` until rse(L) < rel_tol."""
    mi = _mi()
    sens, frac, r = _target_sensor(geo, film)
    L = [placement_light(geo, name)]
    s1 = mi.load_dict(scene_dict(geo, L, sens, max_depth, rho_wall=rho_wall))
    s0 = mi.load_dict(scene_dict(geo, L, sens, max_depth, rho_wall=rho_wall, rho_target=0.0))
    t0 = time.time()
    vals, k, rse = [], 0, np.inf
    while k < max_passes:
        a = np.asarray(mi.render(s1, spp=spp, seed=k), dtype=np.float64)
        b = np.asarray(mi.render(s0, spp=spp, seed=k), dtype=np.float64)
        vals.append(float((a - b).mean()) / frac)
        k += 1
        if k >= min_passes:
            x = np.asarray(vals)
            m = x.mean()
            if k < 2:
                rse = np.inf
            else:
                rse = float(x.std(ddof=1) / math.sqrt(k) / abs(m)) if m != 0 else (0.0 if x.std() == 0 else np.inf)
            if rse < rel_tol or time.time() - t0 > time_cap_s:
                break
    sec = time.time() - t0
    del s0, s1
    return {"L": float(np.mean(vals)), "rse": float(rse), "spp": k * spp, "sec": sec, "r": r,
            "frames": 2 * k, "sec_per_frame": sec / (2 * k)}


def run_geometry(geo: dict, rho_wall: float = None, **kw) -> list:
    from ..world.grid import Grid
    grid = Grid(geo["occ"], H)
    rows = []
    for name in PLACEMENTS:
        f0 = f0_signal(geo, name, grid)
        on = render_target(geo, name, 128, rho_wall=rho_wall, **kw)
        off = render_target(geo, name, 2, rho_wall=rho_wall, **kw)
        rw = LEVELS["rho_wall"] if rho_wall is None else float(rho_wall)
        rows.append({"id": f"{geo['id']}-w{rw:g}", "geo": geo["id"], "rho_wall": rw, "kind": geo["kind"],
                     "seed": geo["seed"], "placement": name,
                     "light_los": geo["light_los"][name], "r": on["r"], "light": placement_light(geo, name),
                     "f0": f0, "f2": on, "f2_direct": off, "levels": LEVELS, "variant": VARIANT})
    return rows


# ============================================================================================ plan / run
def make_plan(n_per_kind: int = 8, seed: int = 0, jobs: int = 6, sec_per_geo: float = 600.0,
              rho_walls=(0.2,), render: dict = None) -> dict:
    geos = [(k, seed + i) for i in range(n_per_kind) for k in KINDS]
    sizes = {}
    for k, s in geos:
        g = make_geometry(k, s)
        sizes[g["id"]] = int(g["ny"] * g["nx"])
    order = sorted([(k, s, w) for k, s in geos for w in rho_walls], key=lambda x: -sizes[f"{x[0]}-{x[1]:03d}"])
    cells = []
    for n, (k, s, w) in enumerate(order):
        cells.append({"id": f"{k}-{s:03d}-w{w:g}", "kind": k, "seed": s, "rho_wall": float(w), "job": n % jobs,
                      "cells": sizes[f"{k}-{s:03d}"]})
    jl = [{"job": j, "geos": [c["id"] for c in cells if c["job"] == j],
           "est_s": sec_per_geo * sum(1 for c in cells if c["job"] == j)} for j in range(jobs)]
    return {"meta": {"study": "lumen C1 F2 confined cross-check (K1(4))", "levels": LEVELS, "variant": VARIANT,
                     "placements": PLACEMENTS, "n_geometries": len(cells), "seed": seed, "render": dict(render or {})},
            "cells": cells, "jobs": jl}


def _ensure_pkgs(pkgs: dict) -> str:
    """{import name: pip spec}. Install missing ones into this interpreter (cluster venvs from lumen.cluster.submit
    carry only numpy/scipy/numba/pyyaml); flock-guarded; pip, else system `python3 -m uv`, else ensurepip + pip."""
    import importlib

    def missing():
        out = []
        for mod, spec in pkgs.items():
            try:
                importlib.import_module(mod)
            except ImportError:
                out.append(spec)
        return out

    if not missing():
        return "present"
    import fcntl
    with open(os.path.join(sys.prefix, ".lumen-f2deps.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        need = missing()
        if not need:
            return "present"
        pipc = [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir"] + need
        tries = [pipc, ["python3", "-m", "uv", "pip", "install", "-q", "--python", sys.executable] + need,
                 [sys.executable, "-m", "ensurepip", "-q"]]
        err = ""
        for cmd in tries:
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0 and cmd[2] == "ensurepip":
                r = subprocess.run(pipc, capture_output=True, text=True)
            if r.returncode == 0:
                importlib.invalidate_caches()
                return "installed"
            err += (r.stderr or r.stdout)[-300:]
        raise SystemExit(f"install of {need} failed: " + err)


def _ensure_mitsuba():
    return _ensure_pkgs({"mitsuba": MI_DEPS[0], "drjit": MI_DEPS[1]})


def preflight() -> dict:
    """Fail fast (the lumen-f2gate-2 lesson): variant must be llvm_ad_mono and one tiny wall render must work."""
    t0 = time.time()
    how = _ensure_mitsuba()
    mi = _mi()
    geo = make_geometry("bend", 0)
    q = render_target(geo, "colo", 8, film=8, spp=4, min_passes=1, max_passes=1)
    if not (q["L"] > 0 and math.isfinite(q["L"])):
        raise SystemExit(f"preflight render gave L = {q['L']}")
    return {"variant": mi.variant(), "mitsuba": how, "preflight_s": time.time() - t0,
            "libllvm": os.environ.get("DRJIT_LIBLLVM_PATH", "default")}


def run_job(cells_path: str, job: int, out: str, **kw):
    with open(cells_path) as fh:
        plan = json.load(fh)
    ids = [c for c in plan["cells"] if c["job"] == job]
    os.makedirs(out, exist_ok=True)
    kw = {**plan.get("meta", {}).get("render", {}), **kw}          # plan-pinned render settings win over defaults
    pf = preflight()
    print(f"[f2c] preflight {pf}", flush=True)
    path = os.path.join(out, f"f2c_job{job:04d}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            done = {json.loads(l)["id"] for l in fh if l.strip()}
    t0, frames, fsec = time.time(), 0, 0.0
    for c in ids:
        if c["id"] in done:
            continue
        if c.get("fig"):                                  # figure-draft job (Fig 1 / Fig 2) -> PNG + npz in out
            from . import confined_figs as CF
            pth = (CF.fig1 if c["fig"] == "fig1" else CF.fig2)(out, os.path.join(out, "npz"))
            with open(path, "a") as fh:
                fh.write(json.dumps({"id": c["id"], "fig": c["fig"], "png": os.path.basename(pth),
                                     "placement": "fig"}) + "\n")
            print(f"[f2c] job {job} {c['id']} {time.time() - t0:.0f}s", flush=True)
            continue
        geo = make_geometry(c["kind"], c["seed"])
        rows = run_geometry(geo, rho_wall=c.get("rho_wall"), **kw)
        with open(path, "a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        frames += sum(r["f2"]["frames"] + r["f2_direct"]["frames"] for r in rows)
        fsec += sum(r["f2"]["sec"] + r["f2_direct"]["sec"] for r in rows)
        print(f"[f2c] job {job} {c['id']} {time.time() - t0:.0f}s", flush=True)
    m = {"f2c_geos": len(ids), "f2c_wall_s": time.time() - t0, "f2c_frames": frames,
         "f2c_sec_per_frame": fsec / max(frames, 1), "f2c_preflight_s": pf["preflight_s"],
         "f2c_variant_llvm": float(pf["variant"] == VARIANT)}
    with open(os.path.join(out, "metrics.json"), "w") as fh:
        json.dump(m, fh)
    print(f"[f2c] job {job} done {m}", flush=True)


# ============================================================================================ analysis
def load_rows(dirs) -> list:
    import glob
    rows, seen = [], set()
    for d in dirs:
        for f in (sorted(glob.glob(os.path.join(d, "**", "f2c_job*.jsonl"), recursive=True))
                  if os.path.isdir(d) else [d]):
            with open(f) as fh:
                for l in fh:
                    if l.strip():
                        r = json.loads(l)
                        if r.get("fig"):
                            continue
                        k = (r["id"], r["placement"])
                        if k not in seen:
                            seen.add(k)
                            rows.append(r)
    return rows


def tier_detect(row: dict, tier: str, flux: float = 1000.0) -> dict:
    from . import f0ref
    s = flux / row["light"]["flux"]
    if tier == "f0":
        return detect_from(row["f0"]["n_sig"], row["f0"]["b"], row["r"], s)
    camp = _camp()
    n, b, npx = f0ref.electrons(1.5 * row[tier]["L"], 0.0, {"r": row["r"], "size": 2 * R_T}, camp, s)
    return f0ref.detect(n, b, camp, npx)


def _tau(a, b):
    from scipy.stats import kendalltau
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(kendalltau(a, b).statistic)


def _pairs(a, b):
    """(concordant - discordant, pairs untied in a, pairs untied in b) for a pooled within-geometry tau-b."""
    cd = ta = tb = 0
    n = len(a)
    for i in range(n):
        for j in range(i + 1, n):
            da, db = np.sign(a[i] - a[j]), np.sign(b[i] - b[j])
            cd += da * db
            ta += da != 0
            tb += db != 0
    return cd, ta, tb


def analyze(rows: list, metric: str = "snr", flux: float = 1000.0, rho_wall: float = 0.2) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})[r["placement"]] = r
    per, pool = {}, {"f2": [0, 0, 0], "f2_direct": [0, 0, 0]}
    for gid, d in sorted(by.items()):
        if set(d) != set(PLACEMENTS) or abs(d["colo"].get("rho_wall", 0.2) - rho_wall) > 1e-9:
            continue
        rr = [d[p] for p in PLACEMENTS]
        f0 = [tier_detect(r, "f0", flux)[metric] for r in rr]
        e = {"kind": rr[0]["kind"], "f0": f0}
        for t in ("f2", "f2_direct"):
            v = [tier_detect(r, t, flux)[metric] for r in rr]
            e[t] = v
            e["tau_" + t] = _tau(f0, v)
            cd, ta, tb = _pairs(f0, v)
            pool[t][0] += cd
            pool[t][1] += ta
            pool[t][2] += tb
            e["top1_" + t] = bool(PLACEMENTS[int(np.argmax(f0))] == PLACEMENTS[int(np.argmax(v))])
            e["colo_vs_best_sep_" + t] = bool((max(f0[1:]) > f0[0]) == (max(v[1:]) > v[0]))
        e["max_rse_f2"] = max(r["f2"]["rse"] for r in rr)
        e["ms_over_direct"] = [r["f2"]["L"] / r["f2_direct"]["L"] if r["f2_direct"]["L"] > 0 else None for r in rr]
        per[gid] = e
    out = {"metric": metric, "flux": flux, "rho_wall": rho_wall, "n_geometries": len(per), "per_geometry": per}
    for t in ("f2", "f2_direct"):
        taus = [e["tau_" + t] for e in per.values() if math.isfinite(e["tau_" + t])]
        out["mean_tau_" + t] = float(np.mean(taus)) if taus else float("nan")
        out["min_tau_" + t] = float(np.min(taus)) if taus else float("nan")
        cd, ta, tb = pool[t]
        out["pooled_tau_" + t] = float(cd / math.sqrt(ta * tb)) if ta and tb else float("nan")
        out["top1_" + t] = float(np.mean([e["top1_" + t] for e in per.values()])) if per else float("nan")
        out["colo_sign_" + t] = float(np.mean([e["colo_vs_best_sep_" + t] for e in per.values()])) if per else \
            float("nan")
        for k in KINDS:
            tk = [e["tau_" + t] for e in per.values() if e["kind"] == k and math.isfinite(e["tau_" + t])]
            out[f"mean_tau_{t}_{k}"] = float(np.mean(tk)) if tk else float("nan")
    out["K1_4_pass"] = bool(out["n_geometries"] >= 20 and out["mean_tau_f2"] >= 0.8)
    return out


def tidy_csv(rows: list, path: str):
    import csv
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "kind", "placement", "light_los", "r_m", "flux_lm", "tier", "L_or_nsig", "rse", "snr",
                    "pd", "sec"])
        for r in rows:
            for t in ("f0", "f2", "f2_direct"):
                q = tier_detect(r, t)
                val = r["f0"]["n_sig"] if t == "f0" else r[t]["L"]
                w.writerow([r["id"], r["kind"], r["placement"], int(r["light_los"]), f"{r['r']:.3f}",
                            r["light"]["flux"], t, f"{val:.6g}", "" if t == "f0" else f"{r[t]['rse']:.4f}",
                            f"{q['snr']:.6g}", f"{q['pd']:.4f}", "" if t == "f0" else f"{r[t]['sec']:.2f}"])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv.pop(0) if argv and argv[0] in ("plan", "run", "analyze") else "run"
    ap = argparse.ArgumentParser(prog="lumen.f2.confined")
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--cells")
    ap.add_argument("--job", type=int)
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--csv")
    ap.add_argument("--n-per-kind", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--film", type=int, default=None)
    ap.add_argument("--spp", type=int, default=None)
    ap.add_argument("--max-passes", type=int, default=None)
    ap.add_argument("--rel-tol", type=float, default=None)
    ap.add_argument("--time-cap", type=float, default=None)
    ap.add_argument("--rho-walls", default="0.2", help="wall/floor/ceiling albedos (plan), e.g. 0.1,0.2,0.3")
    ap.add_argument("--sec-per-geo", type=float, default=600.0)
    ap.add_argument("--only-largest", action="store_true", help="plan: canary = the largest geometry only")
    ap.add_argument("--figs", action="store_true", help="plan: add one job each for the Fig 1 and Fig 2 drafts")
    a = ap.parse_args(argv)
    if cmd == "plan":
        rend = {k: v for k, v in dict(film=a.film, spp=a.spp, max_passes=a.max_passes, rel_tol=a.rel_tol,
                                      time_cap_s=a.time_cap).items() if v is not None}
        p = make_plan(a.n_per_kind, a.seed, a.jobs, a.sec_per_geo,
                      tuple(float(x) for x in a.rho_walls.split(",")), rend)
        if a.figs:
            nj = len(p["jobs"])
            for k, f in enumerate(("fig1", "fig2")):
                p["cells"].append({"id": f, "fig": f, "kind": "fig", "seed": 0, "job": nj + k, "cells": 0})
                p["jobs"].append({"job": nj + k, "geos": [f], "est_s": 900.0})
        if a.only_largest:
            big = max(p["cells"], key=lambda c: (c["cells"], abs(c["rho_wall"] - 0.2) < 1e-9))
            big = dict(big, job=0)
            p["cells"] = [big]
            p["jobs"] = [{"job": 0, "geos": [big["id"]], "est_s": a.sec_per_geo}]
            p["meta"]["canary"] = "largest shape only"
        with open(a.out, "w") as fh:
            json.dump(p, fh, indent=1)
        print(f"{len(p['cells'])} geometries over {a.jobs} jobs -> {a.out}")
        return
    if cmd == "analyze":
        rows = load_rows(a.dirs)
        res = analyze(rows)
        res["by_flux"] = {str(f): {k: v for k, v in analyze(rows, flux=f).items() if k != "per_geometry"}
                          for f in FLUX_LEVELS}
        res["by_metric"] = {m: {k: v for k, v in analyze(rows, metric=m).items() if k != "per_geometry"}
                            for m in ("pd", "contrast")}
        res["by_rho_wall"] = {str(w): {k: v for k, v in analyze(rows, rho_wall=w).items() if k != "per_geometry"}
                              for w in sorted({r.get("rho_wall", 0.2) for r in rows})}
        print(json.dumps({k: v for k, v in res.items() if k not in ("per_geometry", "by_flux")}, indent=1))
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(res, fh, indent=1, default=float)
        if a.csv:
            tidy_csv(rows, a.csv)
        return
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    try:
        os.nice(int(os.environ.get("LUMEN_F2_NICE", "15")))
    except OSError:
        pass
    given = {k: v for k, v in dict(film=a.film, spp=a.spp, max_passes=a.max_passes, rel_tol=a.rel_tol,
                                   time_cap_s=a.time_cap).items() if v is not None}
    run_job(a.cells, a.job, a.out, **given)


if __name__ == "__main__":
    main()
