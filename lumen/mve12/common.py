"""Shared helpers for MVE-1/MVE-2: provenance, F0 batch evaluation over light placements, light-position arms,
detection-range (r50) search.

Geometry (MVE-1): camera at the origin looking along +x, target on the axis at (R, 0). One light at p = (x, y)
(y >= 0 by symmetry), always aimed at the target, beam half-angle theta from the domain beam set, flux Phi.
Target: 3-D Lambertian object whose visible face points at the camera, so the irradiance seen by the camera is
scaled by the Lambert-sphere phase law Phi_L(alpha) = (sin a + (pi - a) cos a) / pi, alpha = angle at the target
between the light and the camera (ASSUMPTION; Phi_L(0) = 1 recovers the co-located F0 convention c_inc = 1).

Light-position arms (each a superset of the previous where noted):
  s0        light at (0, s0): the built-in offset of a real "co-located" robot.
  boom      any p with s0 <= |p| <= s_max (onboard boom/mast, B3), superset of s0.
  free_far  separate light robot no closer to the target than the camera (|p - T| >= R): isolates the backscatter
            geometry mechanism from the inverse-square light-path advantage; superset of s0.
  free      separate light robot anywhere (incl. forward, near the target), superset of all the others.
Feasibility rules for every arm (ASSUMPTION, stated in the run metadata):
  patch     the beam must cover a patch of radius w around the target: |p - T| tan(theta) >= w (search needs the
            target's uncertainty patch lit; w = target radius by default, i.e. the beam covers the object);
  glare     excluded if the light is inside the camera FOV and the camera is inside the light's beam (2 theta);
  body      a light robot may not sit on the camera-target segment (|y| < r_body for 0 < x < R), nor overlap the
            target (|p - T| >= r_body), nor sit inside the camera body (|p| >= s0), nor directly behind it
            (x < 0, |y| < r_cam).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass, field

import numba as nb
import numpy as np

from lumen.params import load_domain
from lumen.photometry.f0 import (NLCOL, _pd_one, camera_params, gauss_legendre_01, medium_vec_for, omega_cached,
                                 target_params)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN_ROOT = os.path.expanduser("~/.cache/lumen-runs/mve12")
ARMS = ("s0", "boom", "free_far", "free")

# Robot-body sizes per domain (ASSUMPTION: BlueROV2 ~0.3 m half-width, 2 kg quad ~0.3 m, rover ~0.15 m).
R_BODY = {"water": 0.3, "drone": 0.3, "swarm": 0.15}
R_CAM = 0.1   # ASSUMPTION: camera housing radius (a light directly behind the camera is shadowed by it)


# ----------------------------------------------------------------------------------------------------------
# provenance
# ----------------------------------------------------------------------------------------------------------
def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "-C", REPO, "rev-parse", "--short=12", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--", "lumen"], capture_output=True,
                               text=True).stdout.strip()
        return (sha or "unknown") + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def config_hash(cfg) -> str:
    s = json.dumps(cfg, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def make_run_dir(tag: str, cfg: dict, out_root: str | None = None) -> str:
    ts = time.strftime("%Y%m%dT%H%M%S")
    d = os.path.join(out_root or RUN_ROOT, f"{ts}-{tag}")
    os.makedirs(d, exist_ok=True)
    meta = dict(tag=tag, config=cfg, config_hash=config_hash(cfg), git_sha=git_sha(), started=ts)
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    return d


def finish_meta(run_dir: str, **extra):
    p = os.path.join(run_dir, "meta.json")
    meta = json.load(open(p))
    meta.update(extra)
    with open(p, "w") as fh:
        json.dump(meta, fh, indent=1, default=str)


# ----------------------------------------------------------------------------------------------------------
# domain / scene
# ----------------------------------------------------------------------------------------------------------
def get_domain(name: str, contrast_th: float | None = None):
    ov = {"modalities": {"camera": {"contrast_th": float(contrast_th)}}} if contrast_th is not None else None
    return load_domain(name, overrides=ov)


def lambert_sphere_phase(alpha):
    """Normalised Lambert-sphere phase law: 1 at alpha = 0, 1/pi at 90 deg, 0 at 180 deg."""
    a = np.clip(np.asarray(alpha, float), 0.0, math.pi)
    return (np.sin(a) + (math.pi - a) * np.cos(a)) / math.pi


@dataclass
class Ctx:
    """Everything needed to evaluate P_d for one (domain, medium, target class, C_L, power, patch)."""
    domain: str
    med: np.ndarray
    camp: np.ndarray
    tgt: np.ndarray
    flux: float
    thetas: np.ndarray
    s0: float
    s_max: float
    w: float
    fov_half: float
    r_body: float
    size: float
    f_px: float
    n50: float
    n_quad: int = 16
    pd_floor: float = 1e-3
    cinc_one: bool = False      # True: F0 convention c_inc = 1 (target faces every light; upper bound for separation)
    meta: dict = field(default_factory=dict)

    @property
    def r_pix(self) -> float:
        """Johnson pixel limit a f / sqrt(n50) (TTPF = 0.5)."""
        return self.size * self.f_px / math.sqrt(self.n50)


def make_ctx(domain_name: str, band, target_class: str = "dark", contrast_th: float | None = None,
             power_frac: float = 1.0, w: float | None = None, thetas_deg=None, medium_override: dict | None = None,
             forward: bool = True) -> Ctx:
    d = get_domain(domain_name, contrast_th)
    m = dict(d.medium(band)) if medium_override is None else d.medium(medium_override)
    cam = d.modality("camera")
    light = d.modality("light")
    size = float(d.data["targets"]["size_m"])
    tgt = target_params(d.albedo(target_class), d.retro_gain(target_class), math.radians(d.retro_cone_deg()), size,
                        1.0)
    th = np.radians(np.asarray(thetas_deg if thetas_deg is not None else light["beam_half_deg"], float))
    return Ctx(domain=domain_name, med=medium_vec_for(m, forward=forward), camp=camera_params(cam, 0.0), tgt=tgt,
               flux=float(light["flux_lm_max"]) * power_frac, thetas=th, s0=float(light["s0_m"]),
               s_max=float(light.get("s_max_m", light["s0_m"])), w=size / 2.0 if w is None else float(w),
               fov_half=math.radians(cam["fov_deg"]) / 2.0, r_body=R_BODY.get(domain_name, 0.3), size=size,
               f_px=float(cam["f_px"]), n50=float(cam["n50_px"]),
               meta=dict(band=band if isinstance(band, str) else "custom", target_class=target_class,
                         contrast_th=float(cam.get("contrast_th", 0.0) or 0.0), power_frac=power_frac,
                         sigma=float(m["sigma"]), omega=float(m.get("omega", 0.9)), g=float(m.get("g", 0.9))))


# ----------------------------------------------------------------------------------------------------------
# numba batch evaluation: one light per configuration, camera (0,0), target (R,0)
# ----------------------------------------------------------------------------------------------------------
@nb.njit(cache=True, parallel=True)
def _eval_configs(R, ty, xs, ys, aims, ths, i0s, cincs, med, camp, tgt, qu, qw, pd_floor):
    n = xs.shape[0]
    pd = np.zeros(n)
    nsig = np.zeros(n)
    bb = np.zeros(n)
    los = np.ones((1, 1), dtype=np.uint8)
    for k in nb.prange(n):
        lights = np.empty((1, NLCOL))
        lights[0, 0] = xs[k]
        lights[0, 1] = ys[k]
        lights[0, 2] = aims[k]
        lights[0, 3] = ths[k]
        lights[0, 4] = i0s[k]
        lights[0, 5] = -1.0
        t = tgt.copy()
        t[4] = cincs[k]
        p, s, ns, b = _pd_one(0.0, 0.0, R, ty, -1, lights, los, False, 1.0, 1, 1, med, camp, t, qu, qw,
                              pd_floor, False)
        pd[k] = p
        nsig[k] = ns
        bb[k] = b
    return pd, nsig, bb


def eval_configs(ctx: Ctx, R: float, xs, ys, ths, ty: float = 0.0, aim_at=None, cinc=None, aims=None):
    """P_d, N_sig, B for a batch of single-light configurations; target at (R, ty). Lights aimed at `aim_at`
    (default the target) unless explicit per-config `aims` (rad) are given. cinc: per-config incidence factor
    (default Lambert-sphere phase at the target)."""
    xs = np.ascontiguousarray(xs, float)
    ys = np.ascontiguousarray(ys, float)
    ths = np.ascontiguousarray(np.broadcast_to(ths, xs.shape), float)
    if aims is None:
        ax, ay = (R, ty) if aim_at is None else aim_at
        aims = np.arctan2(ay - ys, ax - xs)
    else:
        aims = np.ascontiguousarray(np.broadcast_to(aims, xs.shape), float)
    om = {t: omega_cached(t) for t in np.unique(ths)}
    i0s = ctx.flux / np.array([om[t] for t in ths])
    if cinc is None and ctx.cinc_one:
        cinc = 1.0
    if cinc is None:
        cinc = lambert_sphere_phase(light_camera_angle(R, xs, ys, ty))
    cinc = np.ascontiguousarray(np.broadcast_to(cinc, xs.shape), float)
    qu, qw = gauss_legendre_01(ctx.n_quad)
    return _eval_configs(float(R), float(ty), xs, ys, aims, ths, i0s, cinc, ctx.med, ctx.camp, ctx.tgt, qu, qw,
                         float(ctx.pd_floor))


def light_camera_angle(R, xs, ys, ty=0.0):
    """Angle at the target (R, ty) between the direction to the light and the direction to the camera (origin)."""
    lx, ly = np.asarray(xs, float) - R, np.asarray(ys, float) - ty
    cx, cy = -R, -ty
    num = lx * cx + ly * cy
    den = np.hypot(lx, ly) * math.hypot(cx, cy)
    return np.arccos(np.clip(num / np.maximum(den, 1e-12), -1.0, 1.0))


# ----------------------------------------------------------------------------------------------------------
# arms: candidate positions and feasibility
# ----------------------------------------------------------------------------------------------------------
def _boom_points(ctx: Ctx, n_r: int = 6, n_phi: int = 13):
    rr = np.linspace(ctx.s0, max(ctx.s_max, ctx.s0), n_r)
    ph = np.linspace(0.0, math.pi, n_phi)
    Rr, Pp = np.meshgrid(rr, ph)
    return np.concatenate([[0.0], (Rr * np.cos(Pp)).ravel()]), np.concatenate([[ctx.s0], (Rr * np.sin(Pp)).ravel()])


def _target_polar(R, d_lo, d_hi, n_d, n_a):
    dd = np.geomspace(max(d_lo, 1e-3), max(d_hi, d_lo * 1.01), n_d)
    aa = np.linspace(0.0, math.pi, n_a)
    D, A = np.meshgrid(dd, aa)
    return (R - D * np.cos(A)).ravel(), (D * np.sin(A)).ravel()


def candidates(ctx: Ctx, arm: str, R: float, n_d: int = 24, n_a: int = 25):
    """Candidate light positions (xs, ys) for an arm at target range R (before feasibility)."""
    s0x, s0y = np.array([0.0]), np.array([ctx.s0])
    if arm == "s0":
        return s0x, s0y
    bx, by = _boom_points(ctx)
    if arm == "boom":
        return bx, by
    if arm == "free_far":
        fx, fy = _target_polar(R, R, 2.5 * R + 5.0, max(n_d // 2, 8), n_a)
        return np.concatenate([s0x, fx]), np.concatenate([s0y, fy])
    if arm == "free":
        fx, fy = _target_polar(R, ctx.r_body, 2.5 * R + 5.0, n_d, n_a)
        gx, gy = _target_polar(R, R, 2.5 * R + 5.0, max(n_d // 2, 8), n_a)
        return np.concatenate([s0x, bx, fx, gx]), np.concatenate([s0y, by, fy, gy])
    raise KeyError(arm)


def feasible(ctx: Ctx, arm: str, R: float, xs, ys, th):
    """Boolean mask of feasible (position, beam) configurations; see the module docstring."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    th = np.broadcast_to(np.asarray(th, float), xs.shape)
    dT = np.hypot(xs - R, ys)
    ok = dT * np.tan(th) >= ctx.w - 1e-9                                   # patch
    in_fov = (xs > 0) & (np.abs(np.arctan2(ys, xs)) <= ctx.fov_half)
    aim = np.arctan2(-ys, R - xs)
    to_cam = np.arctan2(-ys, -xs)
    off = np.abs((to_cam - aim + math.pi) % (2 * math.pi) - math.pi)
    ok &= ~(in_fov & (off < 2.0 * th))                                       # glare
    if arm != "s0":
        ok &= ~((xs > 0) & (xs < R) & (np.abs(ys) < ctx.r_body))             # body on the line of sight
        ok &= dT >= ctx.r_body
        ok &= np.hypot(xs, ys) >= ctx.s0 - 1e-9
        ok &= ~((xs < 0) & (np.abs(ys) < R_CAM))
        if arm == "boom":
            ok &= np.hypot(xs, ys) <= ctx.s_max + 1e-9
        if arm == "free_far":
            s0pt = (np.abs(xs) < 1e-12) & (np.abs(ys - ctx.s0) < 1e-12)
            ok &= (dT >= R - 1e-9) | s0pt
    return ok


def best_pd(ctx: Ctx, arm: str, R: float, n_d: int = 24, n_a: int = 25):
    """max P_d over the arm's feasible (position, beam) set at target range R. Returns (pd, info dict)."""
    xs, ys = candidates(ctx, arm, R, n_d, n_a)
    nT = len(ctx.thetas)
    X = np.repeat(xs, nT)
    Y = np.repeat(ys, nT)
    T = np.tile(ctx.thetas, len(xs))
    m = feasible(ctx, arm, R, X, Y, T)
    if arm == "s0" and not m.any():
        m = np.zeros_like(m)
        m[np.argmax(T)] = True       # fall back to the widest beam
    # onboard positions (|p| <= s_max) may also aim parallel to the camera axis (vehicle-headlamp geometry; keeps
    # the beam axis off the camera ray, which lowers the near-field veil); the target must lie within theta/2
    onb = m & (np.hypot(X, Y) <= max(ctx.s_max, ctx.s0) + 1e-9) & (X >= 0)
    onb &= np.abs(np.arctan2(Y, R - X)) <= T / 2.0
    A = np.concatenate([np.arctan2(-Y[m], R - X[m]), np.zeros(int(onb.sum()))])
    par = np.concatenate([np.zeros(int(m.sum()), bool), np.ones(int(onb.sum()), bool)])
    X, Y, T = np.concatenate([X[m], X[onb]]), np.concatenate([Y[m], Y[onb]]), np.concatenate([T[m], T[onb]])
    if X.size == 0:
        return 0.0, {}
    pd, ns, bb = eval_configs(ctx, R, X, Y, T, aims=A)
    k = int(np.argmax(pd))
    return float(pd[k]), dict(x=float(X[k]), y=float(Y[k]), theta_deg=float(np.degrees(T[k])), parallel=bool(par[k]),
                              n_sig=float(ns[k]),
                              B=float(bb[k]), contrast=float(ns[k] / max(ns[k] + bb[k], 1e-300)),
                              d_light_target=float(math.hypot(X[k] - R, Y[k])),
                              alpha_deg=float(np.degrees(light_camera_angle(R, X[k], Y[k]))))


def r50(ctx: Ctx, arm: str, R_lo: float = 0.2, R_hi: float | None = None, n_grid: int = 48, n_bisect: int = 18,
        **kw):
    """Detection range: largest R with best-arm P_d >= 0.5 (grid scan for the last crossing, then bisection)."""
    R_hi = R_hi or 1.02 * ctx.r_pix
    Rs = np.geomspace(R_lo, R_hi, n_grid)
    pds = np.array([best_pd(ctx, arm, R, **kw)[0] for R in Rs])
    ok = np.nonzero(pds >= 0.5)[0]
    if ok.size == 0:
        return 0.0, {}
    k = ok[-1]
    if k == n_grid - 1:
        return float(Rs[-1]), best_pd(ctx, arm, Rs[-1], **kw)[1]
    a, b = Rs[k], Rs[k + 1]
    for _ in range(n_bisect):
        mid = math.sqrt(a * b)
        if best_pd(ctx, arm, mid, **kw)[0] >= 0.5:
            a = mid
        else:
            b = mid
    return float(a), best_pd(ctx, arm, a, **kw)[1]


def lateral_r50(ctx: Ctx, s: float, R_lo: float = 0.2, R_hi: float | None = None, n_grid: int = 48,
                n_bisect: int = 16) -> float:
    """r50 for a light at lateral offset s from the camera (aimed at the target, best beam; patch+glare rules)."""
    R_hi = R_hi or 1.02 * ctx.r_pix

    def pd_at(R):
        X = np.zeros(len(ctx.thetas))
        Y = np.full(len(ctx.thetas), s)
        m = feasible(ctx, "s0", R, X, Y, ctx.thetas)
        if not m.any():
            m[np.argmax(ctx.thetas)] = True
        return float(eval_configs(ctx, R, X[m], Y[m], ctx.thetas[m])[0].max())

    Rs = np.geomspace(R_lo, R_hi, n_grid)
    pds = np.array([pd_at(R) for R in Rs])
    ok = np.nonzero(pds >= 0.5)[0]
    if ok.size == 0:
        return 0.0
    k = ok[-1]
    if k == n_grid - 1:
        return float(Rs[-1])
    a, b = Rs[k], Rs[k + 1]
    for _ in range(n_bisect):
        mid = math.sqrt(a * b)
        if pd_at(mid) >= 0.5:
            a = mid
        else:
            b = mid
    return float(a)


def set_threads(n: int = 4):
    try:
        nb.set_num_threads(min(n, nb.config.NUMBA_NUM_THREADS))
    except Exception:
        pass
