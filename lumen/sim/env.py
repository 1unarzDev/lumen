"""F0 search environment (f0_spec §3, §4, §7).

    env = Env(scene, TeamSpec.from_codes(["LC", "L", "S", "C"], domain), domain, band="turbid", seed=0)
    state = env.reset()
    state, info = env.step(actions)          # actions: (N, 6) array, columns ACTION_COLS
    env.pd_map(who=0, actions=hypothetical)  # camera P_d map of robot 0 if everyone executed `hypothetical`

Action columns: move (0 stay, 1..8 = E, NE, N, NW, W, SW, S, SE in grid (i=y, j=x) coordinates), light_on (0/1),
light_aim (rad, NaN = heading), beam_idx (int into the domain beam set), power_frac [0, 1], cam_aim (rad,
NaN = heading). Diagonal moves are blocked if either orthogonal neighbour is occupied. Robots may share cells.

Physics options (PHYS-F0; keyword arguments of Env, defaults in brackets; every legacy behaviour is reachable):
- incidence ['sphere']: target orientation model of the camera signal (lumen.photometry.f0.target_params).
  'sphere' = Lambertian sphere: each light's irradiance is weighted by Phi_L(alpha) = (sin a + (pi-a) cos a)/pi,
  alpha = light-camera phase angle at the target (1 when co-located, 0 when the light is behind the target).
  'panel' = flat Lambertian panel per object with normal `panel_normals` (None = uniform random per object, drawn
  once per episode); the env's FOV / belief / pd_map model then uses the 'sphere' law (in 2-D the expectation of the
  panel response over a uniform random normal has exactly the sphere's phase dependence), while true target/clutter
  detections use each object's own normal. 'const' = c_inc for every light (INFRA-F0 behaviour).
- crn [True]: common random numbers. Every random event draws a counter-based uniform keyed by
  (episode seed, stream, time step, robot, object), hashed with a splitmix64 chain (`crn_uniforms`), so two policies
  on the same seed see the same draw for the same (t, robot, object) event, and one robot's actions never shift
  another robot's draws. crn=False uses the single sequential env.rng of INFRA-F0.
- persistent_clutter [True]: each clutter object gets a persistent 'mine-like' flag (P = sonar p_fa_per_clutter,
  drawn once per episode). A mine-like object answers the sonar like a target (cue with the sonar P_d(r) on every
  scan), so repeated sonar scans cannot reject it; only a camera look can. Non-mine-like clutter gives rare
  independent false cues with probability `clutter_fa_rare` per scan (default 0.01, ASSUMPTION). False = INFRA-F0
  i.i.d. p_fa per scan for every clutter object. Thermal cues keep the i.i.d. model.
- correlated_glimpses [False]: camera detections of an object by the same camera are correlated across steps; see
  Env._glimpse_u for the model (latent detectability refreshed on geometry/lighting change or after tau seconds).
  The env's negative-information belief update stays i.i.d. (planner model mismatch is part of the sensitivity arm).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numba as nb
import numpy as np
from scipy.special import ndtr, ndtri

from ..params import DomainProfile, config_hash, load_domain
from ..photometry import f0 as ph
from ..world.scene import Scene

ACTION_COLS = ("move", "light_on", "light_aim", "beam_idx", "power_frac", "cam_aim")
A_MOVE, A_LON, A_LAIM, A_BEAM, A_PF, A_CAIM = range(6)
MOVES = np.array([(0, 0), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)], dtype=np.int64)
MOVE_HEADING = np.array([0.0] + [math.atan2(di, dj) for di, dj in MOVES[1:]])

# ---- common random numbers (counter-based hashing) -----------------------------------------------------------
# stream ids
S_CAM_T, S_CAM_C, S_SON_T, S_SON_C, S_TH_T, S_TH_C, S_ERR1, S_ERR2, S_BG_N, S_BG_POS, S_MINE, S_NORMAL, \
    S_GL_LAT, S_GL_EPS = range(1, 15)
S_HOT = 15          # AIRFIX: persistent person-like flag of warm clutter (thermal)
_U53 = 1.0 / 9007199254740992.0


@nb.njit(cache=True, inline="always")
def _splitmix(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@nb.njit(cache=True)
def crn_uniforms(seed, stream, t, robot, objs):
    """Counter-based uniforms in [0, 1): u = hash(seed, stream, t, robot, obj) for each obj (splitmix64 chain;
    a pure function of the key, so draws do not depend on the order or number of other draws)."""
    out = np.empty(objs.shape[0])
    h0 = _splitmix(np.uint64(seed))
    h0 = _splitmix(h0 ^ np.uint64(stream))
    h0 = _splitmix(h0 ^ np.uint64(t))
    h0 = _splitmix(h0 ^ np.uint64(robot))
    for k in range(objs.shape[0]):
        h = _splitmix(h0 ^ np.uint64(objs[k]))
        out[k] = float(h >> np.uint64(11)) * _U53
    return out


def _poisson_inv(lam: float, u: float) -> int:
    """Poisson(lam) by CDF inversion of one uniform (lam small)."""
    k, p = 0, math.exp(-lam)
    c = p
    while u > c and k < 10000:
        k += 1
        p *= lam / k
        c += p
    return k


# AIRFIX change 6: drone altitude model (ASSUMPTIONS: discrete commanded levels, 3 m/s climb, climb power
# m g v_z / eta, canopy layer 5-20 m, 5 m clearance over the canopy top; see Env docstring)
ALT_DEFAULTS = {"levels": (10.0, 20.0, 30.0, 50.0), "climb_mps": 3.0, "climb_eff": 0.6, "canopy_top_m": 20.0,
                "canopy_base_m": 5.0, "clearance_m": 5.0, "floor_m": 5.0, "dense_cover": 0.3, "samples_per_cell": 2}
ACTION_COLS_ALT = ("move", "light_on", "light_aim", "beam_idx", "power_frac", "cam_aim", "alt", "light_tilt")
A_ALT, A_TILT = 6, 7

GLIMPSE_DEFAULTS = {"ang_deg": 15.0, "rel_range": 0.25, "dlogp": math.log(2.0), "tau_s": 60.0, "rho": 1.0}

# ---- GEN-SENSORS: transmission along a ray (Env vis_path / sonar_vis='path'; default off) --------------------
ACOUSTIC_TAU_SCALE_DEFAULT = 0.3   # ASSUMPTION (see Env docstring): acoustic optical-depth / optical optical-depth


@nb.njit(cache=True)
def path_tau(od, nx, i0, j0, i1, j1):
    """Transmission exp(-optical depth) along the segment from cell (i0, j0) to (i1, j1): od = -ln tau per cell
    crossing (flat), trapezoid rule over 4 samples per cell (numba twin of lumen.world.water_extra._vis mode 1, minus
    its binary-LOS factor, which the FOV kernels already apply)."""
    di = i1 - i0
    dj = j1 - j0
    ns = int(4 * max(abs(di), abs(dj))) + 1
    L = math.sqrt(di * di + dj * dj)
    if L == 0.0:
        return 1.0
    acc = 0.0
    for k in range(0, ns + 1):
        t = k / ns
        ii = int(math.floor(i0 + 0.5 + t * di))
        jj = int(math.floor(j0 + 0.5 + t * dj))
        wgt = 0.5 if (k == 0 or k == ns) else 1.0
        acc += wgt * od[ii * nx + jj] / ns * L
    return math.exp(-acc)


@nb.njit(cache=True)
def camera_fov_pd_path(ci, cj, cx, cy, aim, half_fov, offsets, off_ang, lights, los, occ_flat, h, nx, ny, med, camp,
                       tgt, qu, qw, pd_floor, od, vl, out_idx, out_pd):
    """f0.camera_fov_pd_vis with ray transmissions: v_cam = path_tau(camera -> target), v_light = 1 for a light on
    the camera's robot (same rays as the camera: the seen part is the lit part), path_tau(light cell -> target) for a
    separated light."""
    n = ph.fov_cells(ci, cj, aim, half_fov, offsets, off_ang, los, occ_flat, nx, ny, out_idx)
    cc = ci * nx + cj
    L = lights.shape[0]
    for m in range(n):
        f = out_idx[m]
        fi = f // nx
        fj = f % nx
        v = path_tau(od, nx, ci, cj, fi, fj)
        for l in range(L):
            lc = int(lights[l, ph.LCELL])
            if lc == cc:
                vl[l] = 1.0
            elif lc < 0:
                vl[l] = v
            else:
                vl[l] = path_tau(od, nx, lc // nx, lc % nx, fi, fj)
        yx = (fj + 0.5) * h
        yy = (fi + 0.5) * h
        p, s, n_, b_ = ph._pd_one_v(cx, cy, yx, yy, f, lights, los, True, h, nx, ny, med, camp, tgt, qu, qw,
                                    pd_floor, False, v, vl[:L])
        out_pd[m] = p
    return n


@nb.njit(cache=True)
def scale_by_path(ci, cj, od, nx, out_idx, out_pd, n):
    """out_pd[m] *= path_tau(robot -> out_idx[m]) (sonar acoustic transmission along the ray)."""
    for m in range(n):
        f = out_idx[m]
        out_pd[m] *= path_tau(od, nx, ci, cj, f // nx, f % nx)


TYPE_CAPS = {
    "B": frozenset(),
    "C": frozenset({"camera"}),
    "L": frozenset({"light"}),
    "LC": frozenset({"light", "camera"}),
    "S": frozenset({"sonar"}),
    "SC": frozenset({"sonar", "camera", "light"}),
    "SL": frozenset({"sonar", "light"}),
    "T": frozenset({"thermal"}),
    "TC": frozenset({"thermal", "camera", "light"}),
}


@dataclass(frozen=True)
class RobotType:
    code: str
    caps: frozenset
    speed: float           # m/s
    cost_usd: float
    sensor_power_w: float  # camera/sonar/thermal + nav sensing (light power is per step from the action)


@dataclass
class TeamSpec:
    types: list

    @classmethod
    def from_codes(cls, codes, domain: DomainProfile, caps: dict | None = None) -> "TeamSpec":
        """codes: e.g. ["LC", "L", "S"]; caps: optional {code: set_of_caps} for custom types."""
        plat = domain.platform
        out = []
        for c in codes:
            cp = frozenset((caps or {}).get(c, TYPE_CAPS.get(c, None) or ()))
            if c not in TYPE_CAPS and not (caps and c in caps):
                raise KeyError(f"unknown robot type {c!r}")
            cost = plat["base_cost_usd"] + plat.get("nav_sensing", {}).get("cost_usd", 0.0)
            pw = plat.get("nav_sensing", {}).get("power_w", 0.0)
            for m in cp:
                if not domain.has(m):
                    raise KeyError(f"domain {domain.name} has no modality {m!r} (type {c})")
                cost += domain.modality(m).get("cost_usd", 0.0)
                if m != "light":
                    pw += domain.modality(m).get("power_w", 0.0)
            out.append(RobotType(c, cp, float(plat["speed_mps"]), float(cost), float(pw)))
        return cls(out)

    @property
    def codes(self):
        return [t.code for t in self.types]

    @property
    def cost_usd(self) -> float:
        return float(sum(t.cost_usd for t in self.types))

    def __len__(self):
        return len(self.types)


@dataclass
class State:
    t: float
    cells: np.ndarray       # (N, 2) int (i, j)
    headings: np.ndarray    # (N,) rad
    energy: np.ndarray      # (N,) J used so far
    confirmed: np.ndarray   # (K,) bool
    rejected: np.ndarray    # (M,) bool clutter rejected by a camera
    n_cues: int


@dataclass
class StepInfo:
    detections: list = field(default_factory=list)   # (robot, modality, kind, (i, j)) kind in target/clutter
    cues: list = field(default_factory=list)         # new cue dicts
    confirms: list = field(default_factory=list)     # target indices confirmed this step
    rejects: list = field(default_factory=list)      # clutter indices rejected this step
    energy: np.ndarray = None                        # (N,) J this step
    moved: np.ndarray = None


class Env:
    def __init__(self, scene: Scene, team: TeamSpec, domain=None, band="dark", seed: int = 0,
                 target_class: str | None = None, t_max: float | None = None, dt: float = 1.0, *,
                 incidence: str = "sphere", panel_normals=None, crn: bool = True,
                 persistent_clutter: bool = True, clutter_fa_rare: float = 0.01,
                 correlated_glimpses: bool = False, glimpse_params: dict | None = None,
                 thermal_clutter: str = "auto", vis_frac="auto", altitude=None, alt_params: dict | None = None,
                 sonar_geometry: str = "sector", vis_path: bool = False, sonar_vis: str = "target",
                 acoustic_tau_scale: float | None = None, identity_model: dict | None = None):
        """PHYS-F0 keyword options (see module docstring): incidence 'sphere'|'panel'|'const'; panel_normals
        (None = random per object, or array of target normals, or dict {'targets': ..., 'clutter': ...}, rad);
        crn (common random numbers); persistent_clutter + clutter_fa_rare (sonar mine-like clutter);
        correlated_glimpses + glimpse_params (keys of GLIMPSE_DEFAULTS).

        AIRFIX keyword options (all inactive for water scenes):
        thermal_clutter 'auto'|'warm'|'legacy' (see below). vis_frac: partial occlusion by a canopy. 'auto' = the
        scene's canopy transmission when it has one with partial cells (air canopy scenes), None/'off' = none, or an
        (ny, nx) array of nadir visible fractions. 2-D mode: v = vis[target cell] multiplies the pixels on target
        (camera), thermal pixels and sonar/radar P_d; a separated light's irradiance is multiplied by its own v too
        (lit-and-seen fraction v_light x v_cam), a light on the camera's robot by 1; the FOV kernels, pd_map and the
        belief update all use these P_d. altitude: None = 2-D (legacy); a height in m (or True / 'auto' = the domain
        world_hint altitude) = drone altitude mode: every robot has a height (state env.alt, commanded per step
        by action column 6 'alt', NaN = keep; levels / climb rate / climb energy m g dz / eta from alt_params,
        ALT_DEFAULTS), flies on a separate fly grid (border only: drones pass over canopy and rocks; env.grid is
        that grid, env.scene_grid the scene's), cameras / thermal / radar look down (footprint radius
        H tan(fov / 2), slant ranges, 3-D light geometry: lights point at nadir tilted by action column 7
        'light_tilt' (rad, NaN = 0) towards azimuth light_aim), and occlusion enters only through the slant canopy
        transmission (f0.slant_vis; altitude >= canopy top + clearance when a canopy is present).

        GEN-SENSORS keyword option (default off = legacy, bit-identical): sonar_geometry 'sector' (legacy: every sonar
        profile is a forward sector of fov_deg) | 'auto' (use the sonar modality's 'geometry' key; 'sidescan' = two
        side beams: cells within the along-track strip of the robot's cell (|along| <= h(|cos|+|sin|)/2), cross-track
        distance in [nadir_gap_m, r_max_m], LOS, logistic P_d(r); zero P_d on steps the robot did not move (a side-scan
        image needs motion; hypothetical pd_map calls assume motion). Any other geometry keeps the sector kernel).
        Partial-transmission scenes (2-D vis mode only, e.g. water_extra kelp_forest; no effect otherwise):
        vis_path False (legacy: camera pixels x tau[target cell], separated light x tau[target cell]) | True (camera
        pixels x transmission along the camera -> target ray, separated light x transmission along its own light ->
        target ray; co-located light 1; reference model water_extra._vis mode 1). sonar_vis 'target' (legacy: sonar
        P_d x tau[target cell], the optical value) | 'path' (P_d x acoustic transmission along the ray with acoustic
        optical depth = acoustic_tau_scale x optical; scale from the kwarg, else the sonar modality key
        'acoustic_tau_scale', else ACOUSTIC_TAU_SCALE_DEFAULT = 0.3, an ASSUMPTION: Olivares et al. (SSRN 5177690)
        measured ~6 dB over 60 m of Macrocystis at 0.19-24 kHz (~0.1 dB/m, i.e. ~0.03-0.08 of a 0.3-0.8 /m optical
        kelp extinction), while 200-400 kHz multibeam shows strong frond echoes and shadowing (Schimel et al.,
        SEANOE 72579): 0.3 is harsh on sonar; sweep 0.03-1). Thermal keeps tau[target]."""
        if incidence not in ph.INCIDENCE_MODES:
            raise ValueError(f"incidence must be one of {list(ph.INCIDENCE_MODES)}")
        self.incidence = incidence
        self.panel_normals = panel_normals
        self.crn = bool(crn)
        self.persistent_clutter = bool(persistent_clutter)
        self.clutter_fa_rare = float(clutter_fa_rare)
        # D0038: a scanning sonar profile may carry its per-step rare-clutter rate (one revolution = clutter_fa_rare)
        _so = domain.modality("sonar") if hasattr(domain, "has") and domain.has("sonar") else {}
        if _so.get("clutter_fa_rare_per_step") is not None:
            self.clutter_fa_rare = float(_so["clutter_fa_rare_per_step"])
        self.correlated_glimpses = bool(correlated_glimpses)
        self.glimpse_params = dict(GLIMPSE_DEFAULTS, **(glimpse_params or {}))
        self.domain = load_domain(domain) if isinstance(domain, str) or domain is None else domain
        if domain is None:
            self.domain = load_domain("water")
        d = self.domain
        self.scene = scene
        self.scene_grid = scene.grid
        self.grid = scene.grid
        self.altitude_mode = altitude is not None and altitude is not False
        if self.altitude_mode and incidence == "panel":
            raise ValueError("incidence='panel' is not supported in altitude mode")
        self._setup_vis(vis_frac)
        self.vis_path = bool(vis_path) and self.vis_mode == 1
        self.sonar_vis = sonar_vis if self.vis_mode == 1 else "target"
        self._od = None
        self._od_ac = None
        if self.vis_path or self.sonar_vis == "path":
            self._od = np.ascontiguousarray(-np.log(np.clip(self.vis_tau, 1e-9, 1.0)))
        if self.altitude_mode:
            self._setup_altitude(altitude, alt_params)
        self.team = team
        self.N = len(team)
        self.band = band
        self.seed = int(seed)
        self.dt = float(dt)
        self.t_max = t_max
        self.target_class = target_class or scene.target_class
        # S-VOI (OP-76): graded identity evidence on sonar/thermal cues. None (default) = off: no extra draws and
        # no cue fields, so every existing result is unchanged. Dict keys: per-modality params for obs_identity.
        self.identity_model = None if identity_model is None else dict(identity_model)
        self.h = self.grid.h
        self.nx, self.ny = self.grid.nx, self.grid.ny
        self.occ_flat = np.ascontiguousarray(self.grid.occ.ravel())
        self.los = self.grid.los
        sim = d.sim
        self.pd_floor = float(sim.get("pd_floor", 1e-7))
        m = d.medium(band)
        self.medium = ph.medium_vec_for(m)
        self.sigma_ir = float(m.get("sigma_ir") or 0.0)
        self.qu, self.qw = ph.gauss_legendre_01(int(sim.get("n_quad", 16)))
        # sensors
        self.caps = [t.caps for t in team.types]
        self.has_cam = np.array(["camera" in c for c in self.caps])
        self.has_light = np.array(["light" in c for c in self.caps])
        self.has_sonar = np.array(["sonar" in c for c in self.caps])
        self.has_thermal = np.array(["thermal" in c for c in self.caps])
        ranges = [1.0]
        if self.has_cam.any():
            cam = d.modality("camera")
            self.camp = ph.camera_params(cam, sim.get("ambient_e", 0.0))
            targs = (d.albedo(self.target_class), d.retro_gain(self.target_class), math.radians(d.retro_cone_deg()),
                     d.data["targets"]["size_m"], sim.get("c_inc", 1.0))
            # FOV / belief / pd_map model ('panel' uses the sphere law = expectation over a random normal)
            self.tgt = ph.target_params(*targs, incidence="sphere" if incidence == "panel" else incidence)
            self.tgt_panel = ph.target_params(*targs, incidence="panel") if incidence == "panel" else None
            self.cam_half_fov = math.radians(cam["fov_deg"]) / 2
            self.r_cam = float(sim.get("r_cam_max_m") or 1e9)   # default: whole map (clamped below)
            ranges.append(self.r_cam)
        if self.has_light.any():
            li = d.modality("light")
            self.beams = d.beam_half_rad()
            self.flux_max = float(li["flux_lm_max"])
            self.eta = float(li["eta_lm_per_w"])
            self.s0 = float(li["s0_m"])
            self.omegas = np.array([ph.omega_cached(t) for t in self.beams])
        if sonar_geometry not in ("sector", "auto"):
            raise ValueError("sonar_geometry must be 'sector' or 'auto'")
        self.sonar_geometry = sonar_geometry
        self._sidescan = False
        if sonar_vis not in ("target", "path"):
            raise ValueError("sonar_vis must be 'target' or 'path'")
        if self.has_sonar.any():
            so = d.modality("sonar")
            self.sonar = so
            self.sonar_half_fov = math.radians(so["fov_deg"]) / 2
            ranges.append(float(so["r_max_m"]))
            if sonar_geometry == "auto" and so.get("geometry") == "sidescan":
                if altitude is not None and altitude is not False:
                    raise ValueError("sidescan geometry is not supported in altitude mode")
                self._sidescan = True
                self._ss_gap = float(so.get("nadir_gap_m", 0.0))
            if self.sonar_vis == "path":
                sc_ = acoustic_tau_scale if acoustic_tau_scale is not None else \
                    so.get("acoustic_tau_scale", ACOUSTIC_TAU_SCALE_DEFAULT)
                self.acoustic_tau_scale = float(sc_)
                self._od_ac = np.ascontiguousarray(self._od * self.acoustic_tau_scale)
        if self.has_thermal.any():
            th = d.modality("thermal")
            self.thermal = th
            self.th_half_fov = math.radians(th["fov_deg"]) / 2
            dT = (th.get("dT_K_by_band") or {}).get(band, th["dT_K"]) if isinstance(band, str) else th["dT_K"]
            self.th_snr_scale = dT * 1000.0 / th["net_d_mK"]
            self.th_size_fpx = d.data["targets"]["size_m"] * th.get("f_px", 400.0)
            # AIRFIX 4: default thermal range = range where the thermal P_d falls below pd_floor (was r_cam_max_m,
            # which let the camera evaluation cap truncate thermal)
            self.r_th = float(th.get("r_max_m") or self._thermal_floor_range(th))
            ranges.append(self.r_th)
            self.thermal_confirms = bool(th.get("thermal_confirms", d.data.get("thermal_confirms", False)))
        # AIRFIX 3: thermal clutter model. 'warm' (default for air scenes, which carry scene.clutter_warm): only warm
        # clutter answers the thermal sensor; each warm object is person-like with P = thermal p_fa_per_clutter
        # (drawn once per episode, CRN-keyed) and then answers like a target (thermal P_d(r)) on every look, others
        # give rare i.i.d. false cues (clutter_fa_rare). 'legacy': i.i.d. p_fa per look for every clutter object.
        if thermal_clutter == "auto":
            thermal_clutter = "warm" if getattr(scene, "clutter_warm", None) is not None else "legacy"
        if thermal_clutter not in ("warm", "legacy"):
            raise ValueError("thermal_clutter must be 'auto', 'warm' or 'legacy'")
        self.thermal_clutter = thermal_clutter
        cw = getattr(scene, "clutter_warm", None)
        self.clutter_warm = (np.asarray(cw, bool).reshape(len(scene.clutter)).copy() if cw is not None
                             else np.ones(len(scene.clutter), bool))
        diag = math.hypot(self.nx, self.ny) * self.h
        for nm in ("r_cam", "r_th"):
            if hasattr(self, nm):
                setattr(self, nm, min(getattr(self, nm), diag))
        R = min(max(ranges), diag)
        if self.altitude_mode:
            R = self._altitude_grid(diag)
        if self.grid.r_max < R - 1e-9:
            raise ValueError(f"grid LOS r_max {self.grid.r_max} < sensor range {R}")
        Rc = int(math.ceil(R / self.h))
        di, dj = np.mgrid[-Rc:Rc + 1, -Rc:Rc + 1]
        dist = np.hypot(di, dj) * self.h
        keep = dist <= R + 1e-9
        order = np.argsort(dist[keep], kind="stable")
        self.offsets = np.ascontiguousarray(np.stack([di[keep], dj[keep]], 1)[order].astype(np.int64))
        self.off_dist = np.ascontiguousarray(dist[keep][order])
        self.off_ang = np.ascontiguousarray(np.arctan2(self.offsets[:, 0], self.offsets[:, 1]).astype(np.float64))
        self._Kcam = int(np.searchsorted(self.off_dist, getattr(self, "r_cam", 0.0) + 1e-9, side="right"))
        self.speed = np.array([t.speed for t in team.types])
        self.sensor_pw = np.array([t.sensor_power_w for t in team.types])
        plat = d.platform
        self.hotel_w = float(plat["hotel_w"])
        self.move_w = float(plat["move_w"])
        self.mass_kg = np.array([float(plat.get("base_mass_kg", 2.0)) + sum(
            float(d.modality(m_).get("mass_kg", 0.0)) for m_ in c if d.has(m_)) for c in self.caps])
        self.targets = np.asarray(scene.targets, dtype=np.int64)
        self.clutter = np.asarray(scene.clutter, dtype=np.int64)
        self.t_flat = self.targets[:, 0] * self.nx + self.targets[:, 1]
        self.c_flat = self.clutter[:, 0] * self.nx + self.clutter[:, 1] if len(self.clutter) else np.zeros(0, int)
        self.config = {"domain": d.data, "band": band, "scene": scene.describe(), "team": team.codes,
                       "seed": self.seed, "target_class": self.target_class, "t_max": t_max, "dt": self.dt,
                       "phys": {"incidence": incidence, "crn": self.crn,
                                "persistent_clutter": self.persistent_clutter,
                                "clutter_fa_rare": self.clutter_fa_rare,
                                "correlated_glimpses": self.correlated_glimpses,
                                "glimpse_params": self.glimpse_params if self.correlated_glimpses else None,
                                "panel_normals": None if panel_normals is None else
                                np.asarray(panel_normals.get("targets") if isinstance(panel_normals, dict)
                                           else panel_normals, float).round(6).tolist()}}
        air = self._air_config()
        if air:                       # AIRFIX options enter the hash only when active (water hashes unchanged)
            self.config["air"] = air
        sens = {}
        if self._sidescan:            # GEN-SENSORS: only when active (legacy hashes unchanged)
            sens.update(sonar_geometry="sidescan", nadir_gap_m=self._ss_gap)
        if self.vis_path:
            sens["vis_path"] = True
        if self.sonar_vis == "path" and self.has_sonar.any():
            sens["sonar_vis"] = "path"
            sens["acoustic_tau_scale"] = self.acoustic_tau_scale
        if sens:
            self.config["sensors"] = sens
        self.config_hash = config_hash(self.config)
        self._alloc()
        self.reset()

    # ------------------------------------------------------------------------------------------------------
    def _air_config(self) -> dict:
        air = {}
        if self.has_thermal.any():
            air["thermal_clutter"] = self.thermal_clutter
            air["r_th"] = round(self.r_th, 6)
        if self.vis_mode:
            air["vis_mode"] = int(self.vis_mode)
            air["vis_hash"] = config_hash({"v": np.round(self.vis_tau, 6).tolist()})
        if self.altitude_mode:
            air["altitude"] = {"alt0": self.alt0, "levels": list(self.alt_levels), "alt_min": self.alt_min,
                               **{k: (list(v) if isinstance(v, tuple) else v) for k, v in self.alt_params.items()}}
        return air

    def _setup_vis(self, vis_frac):
        """vis_mode 0 none, 1 nadir visible fraction per cell (2-D), 2 slant through the canopy (altitude)."""
        arr = None
        if isinstance(vis_frac, str):
            if vis_frac == "auto":
                tr = getattr(self.scene, "canopy_tau", None)
                if tr is None:
                    tr = getattr(self.scene, "transmission", None)
                if tr is not None:
                    tr = np.asarray(tr, float)
                    free = ~self.scene.occ
                    if (tr[free] < 1.0 - 1e-12).any():
                        arr = tr
            elif vis_frac != "off":
                raise ValueError("vis_frac must be 'auto', 'off', None or an (ny, nx) array")
        elif vis_frac is not None:
            arr = np.asarray(vis_frac, float).reshape(self.scene.occ.shape)
        if arr is None:
            self.vis_mode = 0
            self.vis_tau = np.ones(1)
        else:
            self.vis_mode = 2 if self.altitude_mode else 1
            self.vis_tau = np.ascontiguousarray(np.clip(arr, 0.0, 1.0).ravel(), dtype=np.float64)

    def _setup_altitude(self, altitude, alt_params):
        ap = dict(ALT_DEFAULTS, **(alt_params or {}))
        self.alt_params = ap
        if altitude is True or altitude == "auto":
            altitude = float(self.domain.data.get("world_hint", {}).get("altitude_m", 30.0))
        # clear the canopy top only where crowns form a closed layer: crown cover (free cells with nadir
        # transmission < 0.9) above dense_cover; sparse residual crowns (burn areas) are flown around (floor_m)
        cover = float((self.vis_tau.reshape(self.scene.occ.shape)[~self.scene.occ] < 0.9).mean()) \
            if self.vis_mode == 2 else 0.0
        self.canopy_cover = cover
        self.alt_min = (float(ap["canopy_top_m"]) + float(ap["clearance_m"])) if cover > float(ap["dense_cover"]) \
            else float(ap["floor_m"])
        lv = {float(x) for x in ap["levels"] if float(x) >= self.alt_min - 1e-9}
        if self.alt_min > float(ap["floor_m"]):
            lv.add(self.alt_min)          # lowest legal height over the canopy is always a level
        self.alt_levels = tuple(sorted(lv)) or (self.alt_min,)
        self.alt0 = max(float(altitude), self.alt_min)
        self.alt_max = max(max(self.alt_levels), self.alt0)
        self.canopy_top = float(ap["canopy_top_m"])
        self.canopy_base = float(ap["canopy_base_m"])
        self.vis_spc = int(ap["samples_per_cell"])

    def ground_profile(self, modality: str, H: float, rs, beam_idx: int = 0, power_frac: float = 1.0) -> np.ndarray:
        """Altitude mode planning profile: P_d of a fully visible ground target at horizontal offsets rs from the
        nadir point of a robot at height H (camera: with its own nadir light at beam_idx / power_frac; zero
        outside the footprint)."""
        rs = np.asarray(rs, float)
        fp = self._footprint(modality, H)
        out = np.zeros(rs.shape)
        ok = rs <= fp + 1e-9
        if modality == "camera":
            if not self.has_light.any():
                return out
            bi = int(np.clip(beam_idx, 0, len(self.beams) - 1))
            L3 = ph.make_lights3(0.0, self.s0, H, (0.0, 0.0, -1.0), self.beams[bi],
                                 self.flux_max * float(np.clip(power_frac, 0, 1)))
            cells = np.stack([rs[ok], np.zeros(ok.sum())], 1)
            if len(cells):
                out[ok] = ph.camera_pd_3d((0.0, 0.0, H), cells, L3, self.medium, self.camp, self.tgt,
                                          n_quad=len(self.qu), pd_floor=self.pd_floor).pd
        elif modality == "thermal":
            sl = np.hypot(rs, H)
            ok &= sl <= self.r_th
            out[ok] = self._thermal_pd_r(sl[ok])
        else:
            so = self.sonar
            sl = np.hypot(rs, H)
            ok &= sl <= float(so["r_max_m"])
            out[ok] = float(so.get("pd_max", 1.0)) / (1.0 + np.exp((sl[ok] - float(so["pd_r50_m"])) /
                                                                    float(so["pd_slope"])))
        return out

    def clamp_alt(self, H):
        return float(min(max(float(H), self.alt_min), self.alt_max))

    def _footprint(self, modality, H):
        """Ground radius (m) a nadir sensor at height H can see: min(H tan(fov / 2), sqrt(r_slant^2 - H^2))."""
        if modality == "camera":
            half, rmax = self.cam_half_fov, self.r_cam_slant
        elif modality == "thermal":
            half, rmax = self.th_half_fov, self.r_th
        else:
            half, rmax = self.sonar_half_fov, float(self.sonar["r_max_m"])
        fp = H * math.tan(min(half, math.radians(89.0)))
        return max(0.0, min(fp, math.sqrt(max(rmax * rmax - H * H, 0.0))))

    def _altitude_grid(self, diag):
        """Fly grid (border only) with an LOS table covering the largest footprint; returns the offsets radius."""
        from ..world.grid import Grid
        self.r_cam_slant = float(self.domain.sim.get("r_cam_max_m") or 1e9)
        R = self.h
        for m_, has in (("camera", self.has_cam), ("thermal", self.has_thermal), ("sonar", self.has_sonar)):
            if has.any():
                R = max(R, max(self._footprint(m_, H) for H in (self.alt_min, self.alt_max) + self.alt_levels))
        R = min(R, diag)
        occ = np.zeros_like(self.scene.occ)
        occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
        self.grid = Grid(occ, self.h, r_max=R + self.h)
        self.occ_flat = np.ascontiguousarray(self.grid.occ.ravel())
        self.los = self.grid.los
        if hasattr(self, "r_cam"):
            self.r_cam = R
        return R

    def _thermal_pd_r(self, r, th=None):
        """Thermal P_d at (slant) ranges r for a fully visible target (the thermal_fov_pd model, vectorised)."""
        th = self.thermal if th is None else th
        sim = self.domain.sim
        rr = np.maximum(np.asarray(r, float), 0.1)
        npx = (self.th_size_fpx / rr) ** 2
        snr = self.th_snr_scale * np.exp(-self.sigma_ir * rr) * np.minimum(npx, 1.0) * \
            np.sqrt(np.minimum(np.maximum(npx, 1.0), float(th.get("n_cap", 25.0))))
        thr = float(th.get("snr_th", sim.get("thermal_snr_th", 3.0)))
        s = float(th.get("snr_s", sim.get("thermal_snr_s", 1.0)))
        return np.array([ph._pd_from_snr(float(a), float(b), thr, s, float(th["n50_px"])) for a, b in zip(snr, npx)])

    def _thermal_floor_range(self, th) -> float:
        """Largest range (m, <= map diagonal) with thermal P_d >= pd_floor."""
        diag = math.hypot(self.nx, self.ny) * self.h
        rs = np.arange(0.1, diag + self.h, self.h / 4.0)
        pd = self._thermal_pd_r(rs, th)
        ok = np.flatnonzero(pd >= self.pd_floor)
        return float(min(rs[ok[-1]] + self.h / 4.0, diag)) if ok.size else self.h

    def _alloc(self):
        K = self.offsets.shape[0]
        self._idx = np.zeros(K, dtype=np.int64)
        self._pd = np.zeros(K)
        self._skip = np.zeros(self.ny * self.nx, dtype=np.bool_)
        self._pdgrid = np.zeros(self.ny * self.nx)
        self._infov = np.zeros(self.ny * self.nx, dtype=np.bool_)
        self._vl = np.zeros(max(self.N, 1))

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        st = self.scene.start
        self.cells = np.array([st[k % len(st)] for k in range(self.N)], dtype=np.int64)
        self.heading = np.zeros(self.N)
        self.prog = np.zeros(self.N)
        self.last_move = np.zeros(self.N, dtype=np.int64)
        self.energy = np.zeros(self.N)
        self.light_state = np.zeros((self.N, 4))  # on, aim, beam_idx, power_frac
        self.light_state[:, 1] = np.nan
        self.cam_aim = np.full(self.N, np.nan)
        if self.altitude_mode:
            self.alt = np.full(self.N, self.alt0)
            self.alt_cmd = self.alt.copy()
            self.light_tilt = np.full(self.N, np.nan)
        K = int(len(self.targets))
        self.b = np.clip(self.scene.prior.ravel() * K, 0.0, 0.999).astype(np.float64)
        self.confirmed = np.zeros(K, dtype=bool)
        self.rejected = np.zeros(len(self.clutter), dtype=bool)
        self.cues = []
        self._cue_truth = []
        self.t = 0.0
        self.ttf = math.inf
        self.done = False
        self._init_episode_draws()
        return self.state

    # ---- per-episode random structure (CRN-keyed) -------------------------------------------------------------
    def _u(self, stream, t, robot, objs):
        return crn_uniforms(self.seed, stream, int(t), int(robot), np.ascontiguousarray(objs, dtype=np.int64))

    def _init_episode_draws(self):
        K, M = len(self.targets), len(self.clutter)
        side = np.random.default_rng([self.seed, 0x9E37])   # legacy mode: separate stream, env.rng untouched
        # persistent mine-like clutter flags
        p_ml = float(self.sonar.get("p_fa_per_clutter", 0.0)) if hasattr(self, "sonar") else 0.0
        u = self._u(S_MINE, 0, 0, np.arange(M)) if self.crn else side.random(M)
        self.mine_like = u < p_ml
        # AIRFIX 3: persistent person-like warm clutter (thermal); drawn only for thermal teams in 'warm' mode
        self.hot_like = np.zeros(M, dtype=bool)
        if self.has_thermal.any() and self.thermal_clutter == "warm" and M:
            p_hot = float(self.thermal.get("p_fa_per_clutter", 0.05))
            uh = self._u(S_HOT, 0, 0, np.arange(M)) if self.crn else \
                np.random.default_rng([self.seed, 0x7E41]).random(M)
            self.hot_like = (uh < p_hot) & self.clutter_warm
        # panel normals (rad) for targets and clutter
        self.t_normal = np.zeros(K)
        self.c_normal = np.zeros(M)
        if self.incidence == "panel":
            pn = self.panel_normals
            ut = self._u(S_NORMAL, 0, 0, np.arange(K)) if self.crn else side.random(K)
            uc = self._u(S_NORMAL, 0, 1, np.arange(M)) if self.crn else side.random(M)
            self.t_normal = 2 * math.pi * ut
            self.c_normal = 2 * math.pi * uc
            if pn is not None:
                if isinstance(pn, dict):
                    if pn.get("targets") is not None:
                        self.t_normal = np.asarray(pn["targets"], float).reshape(K).copy()
                    if pn.get("clutter") is not None:
                        self.c_normal = np.asarray(pn["clutter"], float).reshape(M).copy()
                else:
                    self.t_normal = np.asarray(pn, float).reshape(K).copy()
        # correlated-glimpse state per (camera robot, object); objects: targets 0..K-1, clutter K..K+M-1
        n_obj = K + M
        self._gl_epoch = np.full((self.N, n_obj), -1, dtype=np.int64)
        self._gl_ref = np.zeros((self.N, n_obj, 4))     # range, bearing, log p, t at last refresh
        self._gl_z = np.zeros((self.N, n_obj))          # latent standard-normal detectability

    @property
    def state(self) -> State:
        return State(self.t, self.cells.copy(), self.heading.copy(), self.energy.copy(), self.confirmed.copy(),
                     self.rejected.copy(), len(self.cues))

    @property
    def belief(self) -> np.ndarray:
        return self.b.reshape(self.ny, self.nx)

    @property
    def n_action_cols(self) -> int:
        """6 (ACTION_COLS) in 2-D; 8 (ACTION_COLS_ALT: + alt, light_tilt) in altitude mode."""
        return 8 if self.altitude_mode else 6

    def noop_actions(self) -> np.ndarray:
        a = np.zeros((self.N, self.n_action_cols))
        a[:, A_LAIM] = np.nan
        a[:, A_CAIM] = np.nan
        if self.altitude_mode:
            a[:, A_ALT] = np.nan
            a[:, A_TILT] = np.nan
        return a

    def headlamp_actions(self, moves=None, beam_idx=0, power_frac=1.0) -> np.ndarray:
        """Default actions: every light robot on, aimed along heading."""
        a = self.noop_actions()
        if moves is not None:
            a[:, A_MOVE] = moves
        a[:, A_LON] = self.has_light.astype(float)
        a[:, A_BEAM] = beam_idx
        a[:, A_PF] = power_frac
        return a

    # ------------------------------------------------------------------------------------------------------
    def _motion(self, cells, heading, prog, last_move, moves):
        """Apply motion (in place on the passed arrays). Returns moved flags."""
        occ = self.grid.occ
        ny, nx = self.ny, self.nx
        moved = np.zeros(self.N, dtype=bool)
        for r in range(self.N):
            mv = int(moves[r])
            if mv <= 0 or mv > 8:
                prog[r] = 0.0
                last_move[r] = 0
                continue
            if mv != last_move[r]:
                prog[r] = 0.0
                last_move[r] = mv
            di, dj = MOVES[mv]
            heading[r] = MOVE_HEADING[mv]
            step_len = self.h * (math.sqrt(2.0) if di and dj else 1.0)
            prog[r] += self.speed[r] * self.dt
            while prog[r] >= step_len - 1e-12:
                i, j = cells[r]
                ni, nj = i + di, j + dj
                if ni < 0 or nj < 0 or ni >= ny or nj >= nx or occ[ni, nj] or (di and dj and (occ[i + di, j]
                                                                                              or occ[i, j + dj])):
                    prog[r] = 0.0
                    break
                cells[r, 0], cells[r, 1] = ni, nj
                prog[r] -= step_len
                moved[r] = True
        return moved

    def _lights_array(self, cells, heading, light_state, alts=None, tilts=None):
        if self.altitude_mode:
            return self._lights3(cells, heading, light_state, self.alt if alts is None else alts,
                                 self.light_tilt if tilts is None else tilts)
        rows = []
        for r in range(self.N):
            if not self.has_light[r] or light_state[r, 0] <= 0 or light_state[r, 3] <= 0:
                continue
            i, j = cells[r]
            hd = heading[r]
            aim = light_state[r, 1]
            if not np.isfinite(aim):
                aim = hd
            # s0 offset is perpendicular to the LIGHT AIM: a pan unit carries lamp + camera together (D0025);
            # previously tied to body heading, which put the lamp on the camera's line of sight when panning.
            x = (j + 0.5) * self.h - self.s0 * math.sin(aim)
            y = (i + 0.5) * self.h + self.s0 * math.cos(aim)
            bi = int(np.clip(light_state[r, 2], 0, len(self.beams) - 1))
            th = self.beams[bi]
            i0 = self.flux_max * float(np.clip(light_state[r, 3], 0, 1)) / self.omegas[bi]
            rows.append((x, y, aim, th, i0, i * self.nx + j))
        if not rows:
            return np.zeros((0, ph.NLCOL))
        return np.ascontiguousarray(np.array(rows, dtype=np.float64))

    def _lights3(self, cells, heading, light_state, alts, tilts):
        """Altitude mode: (L, NL3COL) 3-D lights at the robots' heights; axis = nadir tilted by light_tilt towards
        azimuth light_aim (NaN = heading); the s0 offset is horizontal, perpendicular to the azimuth."""
        rows = []
        for r in range(self.N):
            if not self.has_light[r] or light_state[r, 0] <= 0 or light_state[r, 3] <= 0:
                continue
            i, j = cells[r]
            aim = light_state[r, 1]
            if not np.isfinite(aim):
                aim = heading[r]
            tl = tilts[r] if np.isfinite(tilts[r]) else 0.0
            x = (j + 0.5) * self.h - self.s0 * math.sin(aim)
            y = (i + 0.5) * self.h + self.s0 * math.cos(aim)
            bi = int(np.clip(light_state[r, 2], 0, len(self.beams) - 1))
            th = self.beams[bi]
            i0 = self.flux_max * float(np.clip(light_state[r, 3], 0, 1)) / self.omegas[bi]
            st = math.sin(tl)
            rows.append((x, y, float(alts[r]), st * math.cos(aim), st * math.sin(aim), -math.cos(tl), th, i0,
                         i * self.nx + j))
        if not rows:
            return np.zeros((0, ph.NL3COL))
        return np.ascontiguousarray(np.array(rows, dtype=np.float64))

    def _alt_args(self):
        return self.vis_mode, self.vis_tau, self.canopy_top, self.canopy_base, self.vis_spc

    @staticmethod
    def _apply_light_actions(light_state, cam_aim, actions):
        light_state[:, 0] = actions[:, A_LON]
        light_state[:, 1] = actions[:, A_LAIM]
        light_state[:, 2] = actions[:, A_BEAM]
        light_state[:, 3] = actions[:, A_PF]
        cam_aim[:] = actions[:, A_CAIM]

    def _cam_fov(self, r, cells, heading, cam_aim, lights, alts=None):
        i, j = cells[r]
        if self.altitude_mode:
            H = float((self.alt if alts is None else alts)[r])
            return ph.camera_alt_fov_pd(int(i), int(j), H, self._footprint("camera", H), self.offsets, self.off_dist,
                                        self.occ_flat, self.h, self.nx, self.ny,
                                        np.ascontiguousarray(lights, dtype=np.float64), self.medium, self.camp,
                                        self.tgt, self.qu, self.qw, self.pd_floor, *self._alt_args(), self._vl,
                                        self._idx, self._pd)
        aim = cam_aim[r] if np.isfinite(cam_aim[r]) else heading[r]
        Kc = self._Kcam
        if self.vis_path:
            return camera_fov_pd_path(int(i), int(j), (j + 0.5) * self.h, (i + 0.5) * self.h, float(aim),
                                      self.cam_half_fov, self.offsets[:Kc], self.off_ang[:Kc], lights, self.los,
                                      self.occ_flat, self.h, self.nx, self.ny, self.medium, self.camp, self.tgt,
                                      self.qu, self.qw, self.pd_floor, self._od, self._vl, self._idx, self._pd)
        if self.vis_mode == 1:
            return ph.camera_fov_pd_vis(int(i), int(j), (j + 0.5) * self.h, (i + 0.5) * self.h, float(aim),
                                        self.cam_half_fov, self.offsets[:Kc], self.off_ang[:Kc], lights, self.los,
                                        self.occ_flat, self.h, self.nx, self.ny, self.medium, self.camp, self.tgt,
                                        self.qu, self.qw, self.pd_floor, self.vis_tau, self._vl, self._idx, self._pd)
        n = ph.camera_fov_pd(int(i), int(j), (j + 0.5) * self.h, (i + 0.5) * self.h, float(aim),
                             self.cam_half_fov, self.offsets[:Kc], self.off_ang[:Kc], lights, self.los, self.occ_flat,
                             self.h, self.nx, self.ny, self.medium, self.camp, self.tgt, self.qu, self.qw,
                             self.pd_floor, self._idx, self._pd)
        return n

    def _sonar_fov(self, r, cells, heading, alts=None, moving=True):
        i, j = cells[r]
        so = self.sonar
        if self._sidescan:
            n = self._sidescan_fov(int(i), int(j), float(heading[r]), moving)
            if n and self.vis_mode == 1:
                if self.sonar_vis == "path":
                    scale_by_path(int(i), int(j), self._od_ac, self.nx, self._idx, self._pd, n)
                else:
                    self._pd[:n] *= self.vis_tau[self._idx[:n]]
            return n
        if self.sonar_vis == "path":
            n = ph.sonar_fov_pd(int(i), int(j), float(heading[r]), self.sonar_half_fov, self.offsets, self.off_ang,
                                self.off_dist, self.los, self.occ_flat, self.nx, self.ny, float(so["r_max_m"]),
                                float(so["pd_r50_m"]), float(so["pd_slope"]), float(so.get("pd_max", 1.0)),
                                self._idx, self._pd)
            scale_by_path(int(i), int(j), self._od_ac, self.nx, self._idx, self._pd, n)
            return n
        if self.altitude_mode:
            H = float((self.alt if alts is None else alts)[r])
            return ph.sonar_alt_fov_pd(int(i), int(j), H, self._footprint("sonar", H), float(so["r_max_m"]),
                                       self.offsets, self.off_dist, self.occ_flat, self.h, self.nx, self.ny,
                                       float(so["pd_r50_m"]), float(so["pd_slope"]), float(so.get("pd_max", 1.0)),
                                       *self._alt_args(), self._idx, self._pd)
        if self.vis_mode == 1:
            return ph.sonar_fov_pd_vis(int(i), int(j), float(heading[r]), self.sonar_half_fov, self.offsets,
                                       self.off_ang, self.off_dist, self.los, self.occ_flat, self.nx, self.ny,
                                       float(so["r_max_m"]), float(so["pd_r50_m"]), float(so["pd_slope"]),
                                       float(so.get("pd_max", 1.0)), self.vis_tau, self._idx, self._pd)
        return ph.sonar_fov_pd(int(i), int(j), float(heading[r]), self.sonar_half_fov, self.offsets, self.off_ang,
                               self.off_dist, self.los, self.occ_flat, self.nx, self.ny, float(so["r_max_m"]),
                               float(so["pd_r50_m"]), float(so["pd_slope"]), float(so.get("pd_max", 1.0)),
                               self._idx, self._pd)

    def _sidescan_fov(self, i, j, hd, moving):
        """GEN-SENSORS side-scan kernel (sonar_geometry='auto' with geometry 'sidescan'): the full-circle sonar kernel
        (LOS, logistic P_d(r), r <= r_max) restricted to the across-track strip through the robot's cell, outside the
        nadir gap; nothing when the robot did not move this step."""
        if not moving:
            return 0
        so = self.sonar
        n = ph.sonar_fov_pd(i, j, hd, math.pi, self.offsets, self.off_ang, self.off_dist, self.los, self.occ_flat,
                            self.nx, self.ny, float(so["r_max_m"]), float(so["pd_r50_m"]), float(so["pd_slope"]),
                            float(so.get("pd_max", 1.0)), self._idx, self._pd)
        if n == 0:
            return 0
        idx = self._idx[:n]
        di = (idx // self.nx - i) * self.h
        dj = (idx % self.nx - j) * self.h
        c, s_ = math.cos(hd), math.sin(hd)
        along = dj * c + di * s_
        cross = np.abs(-dj * s_ + di * c)
        w = 0.5 * self.h * (abs(c) + abs(s_)) + 1e-9
        keep = np.flatnonzero((np.abs(along) <= w) & (cross >= self._ss_gap - 1e-9))
        m = len(keep)
        self._idx[:m] = idx[keep]
        self._pd[:m] = self._pd[:n][keep]
        return m

    def _thermal_fov(self, r, cells, heading, alts=None):
        i, j = cells[r]
        th = self.thermal
        sim = self.domain.sim
        if self.altitude_mode or self.vis_mode == 1:
            targs = (self.th_snr_scale, self.sigma_ir, self.th_size_fpx, float(th["n50_px"]),
                     float(th.get("n_cap", 25.0)), float(th.get("snr_th", sim.get("thermal_snr_th", 3.0))),
                     float(th.get("snr_s", sim.get("thermal_snr_s", 1.0))))
        if self.altitude_mode:
            H = float((self.alt if alts is None else alts)[r])
            return ph.thermal_alt_fov_pd(int(i), int(j), H, self._footprint("thermal", H), self.r_th, self.offsets,
                                         self.off_dist, self.occ_flat, self.h, self.nx, self.ny, *targs,
                                         *self._alt_args(), self._idx, self._pd)
        if self.vis_mode == 1:
            return ph.thermal_fov_pd_vis(int(i), int(j), float(heading[r]), self.th_half_fov, self.offsets,
                                         self.off_ang, self.off_dist, self.los, self.occ_flat, self.nx, self.ny,
                                         self.r_th, *targs, self.vis_tau, self._idx, self._pd)
        return ph.thermal_fov_pd(int(i), int(j), float(heading[r]), self.th_half_fov, self.offsets, self.off_ang,
                                 self.off_dist, self.los, self.occ_flat, self.nx, self.ny, self.r_th,
                                 self.th_snr_scale, self.sigma_ir, self.th_size_fpx, float(th["n50_px"]),
                                 float(th.get("n_cap", 25.0)), float(th.get("snr_th", sim.get("thermal_snr_th", 3.0))),
                                 float(th.get("snr_s", sim.get("thermal_snr_s", 1.0))), self._idx, self._pd)

    # ------------------------------------------------------------------------------------------------------
    def step(self, actions):
        if self.done:
            raise RuntimeError("episode is done")
        if self.altitude_mode:
            a = self._alt_actions(actions)
        else:
            a = np.asarray(actions, dtype=np.float64).reshape(self.N, 6)
        info = StepInfo()
        moved = self._motion(self.cells, self.heading, self.prog, self.last_move, a[:, A_MOVE])
        e_climb = self._climb(a) if self.altitude_mode else 0.0
        self._apply_light_actions(self.light_state, self.cam_aim, a)
        lights = self._lights_array(self.cells, self.heading, self.light_state) if self.has_light.any() else \
            np.zeros((0, ph.NLCOL))
        rng = self.rng
        pdg = self._pdgrid
        skip = self._skip
        legacy = not (self.crn or self.correlated_glimpses or self.incidence == "panel")
        # ---- cameras: confirm targets, reject clutter, negative information ----
        for r in np.flatnonzero(self.has_cam):
            n = self._cam_fov(r, self.cells, self.heading, self.cam_aim, lights)
            if n == 0:
                continue
            if not legacy:
                self._camera_events(r, n, lights, info)
                continue
            idx = self._idx[:n]
            pdg[idx] = self._pd[:n]
            touched = []
            for k in np.flatnonzero(~self.confirmed):
                f = self.t_flat[k]
                p = pdg[f]
                if p > 0.0 and rng.random() < p:
                    self.confirmed[k] = True
                    info.confirms.append(int(k))
                    info.detections.append((int(r), "camera", "target", tuple(self.targets[k])))
                    skip[f] = True
                    touched.append(f)
            for c in np.flatnonzero(~self.rejected):
                f = self.c_flat[c]
                p = pdg[f]
                if p > 0.0 and rng.random() < p:
                    self.rejected[c] = True
                    info.rejects.append(int(c))
                    info.detections.append((int(r), "camera", "clutter", tuple(self.clutter[c])))
            pdg[idx] = 0.0
            ph.belief_update(self.b, self._idx, self._pd, n, skip)
            for f in touched:
                self.b[f] = 0.0
                skip[f] = False
        # ---- sonar / thermal: cues only ----
        for r in np.flatnonzero(self.has_sonar):
            n = self._sonar_fov(r, self.cells, self.heading, moving=bool(moved[r])) if self._sidescan else \
                self._sonar_fov(r, self.cells, self.heading)
            self._cue_pass(r, n, "sonar", float(self.sonar["p_fa_per_clutter"]),
                           float(self.sonar["pos_err_frac"]), False, info,
                           float(self.sonar.get("p_fa_background_per_100m2_scan", 0.0) or 0.0),
                           persistent=self.persistent_clutter)
        for r in np.flatnonzero(self.has_thermal):
            n = self._thermal_fov(r, self.cells, self.heading)
            if self.thermal_clutter == "warm":
                if n:
                    self._cue_pass_crn(r, n, "thermal", float(self.thermal.get("p_fa_per_clutter", 0.05)),
                                       float(self.thermal.get("pos_err_frac", 0.02)), self.thermal_confirms, info,
                                       0.0, True, flags=self.hot_like, eligible=self.clutter_warm)
                continue
            self._cue_pass(r, n, "thermal", float(self.thermal.get("p_fa_per_clutter", 0.05)),
                           float(self.thermal.get("pos_err_frac", 0.02)), self.thermal_confirms, info)
        # ---- energy ----
        lp = np.zeros(self.N)
        if self.has_light.any():
            on = self.has_light & (self.light_state[:, 0] > 0)
            lp[on] = self.flux_max * np.clip(self.light_state[on, 3], 0, 1) / self.eta
        e = (self.move_w * moved + self.hotel_w + lp + self.sensor_pw) * self.dt
        if self.altitude_mode:
            e = e + e_climb
        self.energy += e
        info.energy = e
        info.moved = moved
        self.t += self.dt
        if self.confirmed.all():
            self.done = True
            self.ttf = self.t
        elif self.t_max is not None and self.t >= self.t_max:
            self.done = True
        return self.state, info

    def _alt_actions(self, actions):
        a = np.asarray(actions, dtype=np.float64)
        a = a.reshape(self.N, -1)
        if a.shape[1] < 8:
            a = np.concatenate([a, np.full((self.N, 8 - a.shape[1]), np.nan)], 1)
        return a

    def _climb(self, a):
        """Altitude dynamics: a finite action 'alt' sets the commanded height (clamped to [alt_min, alt_max]);
        the robot climbs / descends towards it at climb_mps; climbing costs m g dz / climb_eff (J)."""
        for r in range(self.N):
            if np.isfinite(a[r, A_ALT]):
                self.alt_cmd[r] = self.clamp_alt(a[r, A_ALT])
        vz = float(self.alt_params["climb_mps"]) * self.dt
        dz = np.clip(self.alt_cmd - self.alt, -vz, vz)
        self.alt = self.alt + dz
        self.light_tilt = a[:, A_TILT].copy()
        return self.mass_kg * 9.81 * np.maximum(dz, 0.0) / float(self.alt_params["climb_eff"])

    def _camera_events(self, r, n, lights, info):
        """Camera confirm/reject draws (CRN-keyed and/or panel normals and/or correlated glimpses) + belief update."""
        pdg = self._pdgrid
        skip = self._skip
        idx = self._idx[:n]
        pd = self._pd[:n]
        tstep = int(round(self.t / self.dt))
        i0, j0 = self.cells[r]
        cx, cy = (j0 + 0.5) * self.h, (i0 + 0.5) * self.h
        K = len(self.targets)
        ks = np.flatnonzero(~self.confirmed)
        cs = np.flatnonzero(~self.rejected)
        if self.incidence == "panel":
            infov = self._infov
            infov[idx] = True
            ks = ks[infov[self.t_flat[ks]]]
            cs = cs[infov[self.c_flat[cs]]] if len(cs) else cs
            infov[idx] = False
            args = (lights, self.los, self.h, self.nx, self.ny, self.medium, self.camp, self.tgt_panel, self.qu,
                    self.qw, self.pd_floor)
            pt = ph.objects_pd(cx, cy, np.ascontiguousarray(self.t_flat[ks]), np.ascontiguousarray(self.t_normal[ks]),
                               *args) if len(ks) else np.zeros(0)
            pc = ph.objects_pd(cx, cy, np.ascontiguousarray(self.c_flat[cs]), np.ascontiguousarray(self.c_normal[cs]),
                               *args) if len(cs) else np.zeros(0)
        else:
            pdg[idx] = pd
            pt = pdg[self.t_flat[ks]]
            pc = pdg[self.c_flat[cs]] if len(cs) else np.zeros(0)
            pdg[idx] = 0.0
        kt, kc = ks[pt > 0.0], cs[pc > 0.0]
        pt, pc = pt[pt > 0.0], pc[pc > 0.0]
        if len(kt):
            ut = self._glimpse_u(r, kt, kt, pt, cx, cy, self.targets[kt], tstep, S_CAM_T)
            touched = []
            for k in kt[ut < pt]:
                f = self.t_flat[k]
                self.confirmed[k] = True
                info.confirms.append(int(k))
                info.detections.append((int(r), "camera", "target", tuple(self.targets[k])))
                skip[f] = True
                touched.append(f)
        else:
            touched = []
        if len(kc):
            uc = self._glimpse_u(r, kc, K + kc, pc, cx, cy, self.clutter[kc], tstep, S_CAM_C)
            for c in kc[uc < pc]:
                self.rejected[c] = True
                info.rejects.append(int(c))
                info.detections.append((int(r), "camera", "clutter", tuple(self.clutter[c])))
        ph.belief_update(self.b, self._idx, self._pd, n, skip)
        for f in touched:
            self.b[f] = 0.0
            skip[f] = False

    def _glimpse_u(self, r, keys, objs, p, cx, cy, ij, tstep, stream):
        """Uniforms deciding camera detections (detect iff u < P_d) for objects `objs` seen by camera robot r.

        i.i.d. (correlated_glimpses=False): u = CRN uniform keyed (t, r, object) (or env.rng when crn=False).
        Correlated-glimpse model (correlated_glimpses=True): each (camera, object) pair carries a latent
        standard-normal detectability z, drawn (CRN key: epoch number) when the pair is first glimpsed and redrawn
        only when the look has changed: bearing camera->object moved by > ang_deg, range by a factor > 1+rel_range,
        P_d (i.e. lighting/exposure) by a factor > exp(dlogp), or more than tau_s seconds since the last redraw.
        Per glimpse u = Phi(rho z + sqrt(1 - rho^2) e), e ~ N(0,1) i.i.d. (rho = 1: frozen within an epoch, so
        re-looking from the same geometry repeats the outcome; rho = 0: i.i.d.). A miss at P_d = 0.2 is therefore not
        followed by 89 % success over 10 s of staring; the camera must move, relight or wait tau_s."""
        if not self.correlated_glimpses:
            if self.crn:
                return self._u(stream, tstep, r, keys)
            return self.rng.random(len(keys))
        gp = self.glimpse_params
        x = (ij[:, 1] + 0.5) * self.h - cx
        y = (ij[:, 0] + 0.5) * self.h - cy
        rng_ = np.maximum(np.hypot(x, y), 0.5 * self.h)
        bear = np.arctan2(y, x)
        lp = np.log(np.maximum(p, 1e-300))
        ep = self._gl_epoch[r, objs]
        ref = self._gl_ref[r, objs]
        dang = np.abs((bear - ref[:, 1] + math.pi) % (2 * math.pi) - math.pi)
        new = (ep < 0) | (dang > math.radians(gp["ang_deg"])) |             (np.abs(np.log(rng_ / np.maximum(ref[:, 0], 1e-9))) > math.log1p(gp["rel_range"])) |             (np.abs(lp - ref[:, 2]) > gp["dlogp"]) | (self.t - ref[:, 3] >= gp["tau_s"])
        if new.any():
            o = objs[new]
            e_new = ep[new] + 1
            # latent keyed by (object, epoch) for this robot; the epoch takes the place of the time key
            ul = np.array([self._u(S_GL_LAT, int(e), r, [int(oo)])[0] if self.crn else self.rng.random()
                           for oo, e in zip(o, e_new)])
            self._gl_z[r, o] = ndtri(np.clip(ul, 1e-12, 1 - 1e-12))
            self._gl_epoch[r, o] = e_new
            self._gl_ref[r, o, 0] = rng_[new]
            self._gl_ref[r, o, 1] = bear[new]
            self._gl_ref[r, o, 2] = lp[new]
            self._gl_ref[r, o, 3] = self.t
        z = self._gl_z[r, objs]
        rho = float(gp["rho"])
        if rho >= 1.0:
            return ndtr(z)
        ue = self._u(S_GL_EPS, tstep, r, objs) if self.crn else self.rng.random(len(objs))
        return ndtr(rho * z + math.sqrt(max(0.0, 1.0 - rho * rho)) * ndtri(np.clip(ue, 1e-12, 1 - 1e-12)))

    def _cue_pass(self, r, n, source, p_fa, pos_err_frac, confirms, info, p_bg=0.0, persistent=False):
        if n == 0:
            return
        if self.crn or persistent:
            return self._cue_pass_crn(r, n, source, p_fa, pos_err_frac, confirms, info, p_bg, persistent)
        rng = self.rng
        pdg = self._pdgrid
        skip = self._skip
        idx = self._idx[:n]
        pdg[idx] = self._pd[:n]
        i0, j0 = self.cells[r]
        cx, cy = (j0 + 0.5) * self.h, (i0 + 0.5) * self.h
        marked = []

        def emit(i, j, truth):
            x, y = (j + 0.5) * self.h, (i + 0.5) * self.h
            rr = math.hypot(x - cx, y - cy)
            sd = max(pos_err_frac * rr, 1e-3)
            ex = float(np.clip(x + sd * rng.standard_normal(), 0, self.nx * self.h - 1e-6))
            ey = float(np.clip(y + sd * rng.standard_normal(), 0, self.ny * self.h - 1e-6))
            cue = {"pos": (ex, ey), "cov": sd * sd, "source": source, "t": self.t + self.dt, "robot": int(r)}
            if self.identity_model is not None:
                self._attach_identity(cue, truth, rr, source, r, len(self.cues))
            self.cues.append(cue)
            self._cue_truth.append(truth)
            info.cues.append(cue)
            f = int(ey // self.h) * self.nx + int(ex // self.h)
            skip[f] = True
            marked.append(f)

        for k in np.flatnonzero(~self.confirmed):
            f = self.t_flat[k]
            p = pdg[f]
            if p > 0.0 and rng.random() < p:
                info.detections.append((int(r), source, "target", tuple(self.targets[k])))
                if confirms:
                    self.confirmed[k] = True
                    info.confirms.append(int(k))
                    skip[f] = True
                    marked.append(f)
                    self.b[f] = 0.0
                else:
                    emit(*self.targets[k], ("target", int(k)))
        for c in range(len(self.clutter)):
            f = self.c_flat[c]
            if pdg[f] > 0.0 and rng.random() < p_fa:
                info.detections.append((int(r), source, "clutter", tuple(self.clutter[c])))
                emit(*self.clutter[c], ("clutter", int(c)))
        if p_bg > 0.0:
            for _ in range(rng.poisson(p_bg * n * self.h * self.h / 100.0)):
                f = int(idx[rng.integers(n)])
                info.detections.append((int(r), source, "background", (f // self.nx, f % self.nx)))
                emit(f // self.nx, f % self.nx, ("background", -1))
        pdg[idx] = 0.0
        ph.belief_update(self.b, self._idx, self._pd, n, skip)
        for f in marked:
            skip[f] = False

    def _cue_pass_crn(self, r, n, source, p_fa, pos_err_frac, confirms, info, p_bg, persistent, flags=None,
                      eligible=None):
        """Cue pass with CRN-keyed draws (crn=True) and/or persistent mine-like clutter (persistent=True).
        flags: persistent 'answers like a target' flags (default self.mine_like); eligible: clutter objects that can
        answer this sensor at all (AIRFIX: warm clutter for thermal; default all)."""
        crn = self.crn
        rng = self.rng
        pdg = self._pdgrid
        skip = self._skip
        idx = self._idx[:n]
        pdg[idx] = self._pd[:n]
        i0, j0 = self.cells[r]
        cx, cy = (j0 + 0.5) * self.h, (i0 + 0.5) * self.h
        tstep = int(round(self.t / self.dt))
        st_t, st_c = (S_SON_T, S_SON_C) if source == "sonar" else (S_TH_T, S_TH_C)
        K = len(self.targets)
        marked = []

        def emit(i, j, truth, key):
            x, y = (j + 0.5) * self.h, (i + 0.5) * self.h
            rr = math.hypot(x - cx, y - cy)
            sd = max(pos_err_frac * rr, 1e-3)
            if crn:
                u1 = max(self._u(S_ERR1 + 100 * (st_t - 1), tstep, r, [key])[0], 1e-300)
                u2 = self._u(S_ERR2 + 100 * (st_t - 1), tstep, r, [key])[0]
                rad = math.sqrt(-2.0 * math.log(u1))
                z1, z2 = rad * math.cos(2 * math.pi * u2), rad * math.sin(2 * math.pi * u2)
            else:
                z1, z2 = rng.standard_normal(), rng.standard_normal()
            ex = float(np.clip(x + sd * z1, 0, self.nx * self.h - 1e-6))
            ey = float(np.clip(y + sd * z2, 0, self.ny * self.h - 1e-6))
            cue = {"pos": (ex, ey), "cov": sd * sd, "source": source, "t": self.t + self.dt, "robot": int(r)}
            if self.identity_model is not None:
                self._attach_identity(cue, truth, rr, source, r, key)
            self.cues.append(cue)
            self._cue_truth.append(truth)
            info.cues.append(cue)
            f = int(ey // self.h) * self.nx + int(ex // self.h)
            skip[f] = True
            marked.append(f)

        ks = np.flatnonzero(~self.confirmed)
        pt = pdg[self.t_flat[ks]]
        ks, pt = ks[pt > 0.0], pt[pt > 0.0]
        if len(ks):
            ut = self._u(st_t, tstep, r, ks) if crn else rng.random(len(ks))
            for k in ks[ut < pt]:
                f = self.t_flat[k]
                info.detections.append((int(r), source, "target", tuple(self.targets[k])))
                if confirms:
                    self.confirmed[k] = True
                    info.confirms.append(int(k))
                    skip[f] = True
                    marked.append(f)
                    self.b[f] = 0.0
                else:
                    emit(*self.targets[k], ("target", int(k)), int(k))
        M = len(self.clutter)
        if M:
            pc = pdg[self.c_flat]
            cs = np.flatnonzero(pc > 0.0)
            if len(cs):
                if persistent:
                    # mine-like clutter answers like a target (sonar P_d(r)); others: rare i.i.d. false cue
                    prob = np.where((self.mine_like if flags is None else flags)[cs], pc[cs], self.clutter_fa_rare)
                else:
                    prob = np.full(len(cs), p_fa)
                if eligible is not None:
                    prob = np.where(eligible[cs], prob, 0.0)
                uc = self._u(st_c, tstep, r, cs) if crn else rng.random(len(cs))
                for c in cs[uc < prob]:
                    info.detections.append((int(r), source, "clutter", tuple(self.clutter[c])))
                    emit(*self.clutter[c], ("clutter", int(c)), K + int(c))
        if p_bg > 0.0:
            lam = p_bg * n * self.h * self.h / 100.0
            if crn:
                nb_ = _poisson_inv(lam, self._u(S_BG_N + 100 * (st_t - 1), tstep, r, [0])[0])
                up = self._u(S_BG_POS + 100 * (st_t - 1), tstep, r, np.arange(nb_)) if nb_ else []
            else:
                nb_ = rng.poisson(lam)
                up = rng.random(nb_)
            for m_, u_ in enumerate(up):
                f = int(idx[min(int(u_ * n), n - 1)])
                info.detections.append((int(r), source, "background", (f // self.nx, f % self.nx)))
                emit(f // self.nx, f % self.nx, ("background", -1), 10_000_000 + m_)
        pdg[idx] = 0.0
        ph.belief_update(self.b, self._idx, self._pd, n, skip)
        for f in marked:
            skip[f] = False

    # ------------------------------------------------------------------------------------------------------
    def _attach_identity(self, cue, truth, rr, source, r, key):
        """S-VOI hook (identity_model set): add a graded identity score and its LLR to a sonar/thermal cue. Uses a
        dedicated RNG stream, so the env's own draws are the same with the hook on or off."""
        from . import obs_identity as oi
        cfg = self.identity_model.get(source)
        if cfg is None or source not in ("sonar", "thermal"):
            return
        cfg = dict(cfg)
        tstep = int(round(self.t / self.dt))
        rng = oi.env_identity_rng(self.seed, tstep, int(r), int(key))
        is_t = truth[0] == "target"
        if source == "sonar":
            d = oi.sonar_dprime(max(rr, 1e-3), **cfg)
        else:
            t_dwell = float(cfg.pop("t_dwell", 1.0))
            d = oi.thermal_dprime(max(rr, 1e-3), t_dwell, **cfg)
        s_ = float(oi.sample_score(d, is_t, rng))
        cue["id_score"], cue["id_dprime"], cue["id_llr"] = s_, d, d * s_

    def _hyp_alts(self, actions=None):
        """Altitude mode: heights for hypothetical actions (commanded heights reached at once) and light tilts."""
        alts = self.alt.copy()
        tilts = self.light_tilt.copy()
        if actions is not None:
            a = self._alt_actions(actions)
            for r in range(self.N):
                if np.isfinite(a[r, A_ALT]):
                    alts[r] = self.clamp_alt(a[r, A_ALT])
            tilts = a[:, A_TILT].copy()
        return alts, tilts

    def _hypothetical(self, actions=None, cells=None, headings=None):
        c = self.cells.copy()
        hd = self.heading.copy()
        ls = self.light_state.copy()
        ca = self.cam_aim.copy()
        if actions is not None:
            a = np.asarray(actions, dtype=np.float64)
            a = self._alt_actions(a) if self.altitude_mode else a.reshape(self.N, 6)
            self._motion(c, hd, self.prog.copy(), self.last_move.copy(), a[:, A_MOVE])
            self._apply_light_actions(ls, ca, a)
        if cells is not None:
            c = np.asarray(cells, dtype=np.int64).reshape(self.N, 2).copy()
        if headings is not None:
            hd = np.asarray(headings, dtype=np.float64).reshape(self.N).copy()
        return c, hd, ls, ca

    def pd_map(self, who=None, actions=None, cells=None, headings=None, modality: str = "camera") -> np.ndarray:
        """Per-cell detection probability (ny, nx) for one glimpse.

        who: robot index, list of indices, or None (all robots with `modality`; combined as 1 - prod(1 - p)).
        actions: hypothetical (N, 6) actions for *all* robots (motion applied deterministically, light settings
        taken from the actions) -- e.g. score a light robot's enabling move through a camera robot's model.
        cells / headings: explicit hypothetical poses (override the result of `actions`). Env is not mutated.
        """
        c, hd, ls, ca = self._hypothetical(actions, cells, headings)
        has = {"camera": self.has_cam, "sonar": self.has_sonar, "thermal": self.has_thermal}[modality]
        if who is None:
            robots = list(np.flatnonzero(has))
        elif np.isscalar(who):
            robots = [int(who)]
        else:
            robots = [int(w) for w in who]
        q = np.ones(self.ny * self.nx)
        alts, tilts = self._hyp_alts(actions) if self.altitude_mode else (None, None)
        lights = self._lights_array(c, hd, ls, alts, tilts) if (modality == "camera" and self.has_light.any()) \
            else np.zeros((0, ph.NL3COL if self.altitude_mode else ph.NLCOL))
        for r in robots:
            if not has[r]:
                continue
            if modality == "camera":
                n = self._cam_fov(r, c, hd, ca, lights, alts)
            elif modality == "sonar":
                n = self._sonar_fov(r, c, hd, alts)
            else:
                n = self._thermal_fov(r, c, hd, alts)
            q[self._idx[:n]] *= 1.0 - self._pd[:n]
        return (1.0 - q).reshape(self.ny, self.nx)

    def visible_cells(self, robot: int, modality: str = "camera") -> np.ndarray:
        """Flat indices of free cells inside the robot's sensor FOV/range with LOS (current pose)."""
        i, j = self.cells[robot]
        if modality == "camera" and self.altitude_mode:
            n = self._cam_fov(robot, self.cells, self.heading, self.cam_aim, self.lights())
        elif modality == "camera":
            aim = self.cam_aim[robot] if np.isfinite(self.cam_aim[robot]) else self.heading[robot]
            K = int(np.searchsorted(self.off_dist, self.r_cam, side="right"))
            n = ph.fov_cells(int(i), int(j), float(aim), self.cam_half_fov, self.offsets[:K], self.off_ang[:K],
                             self.los, self.occ_flat, self.nx, self.ny, self._idx)
        elif modality == "sonar":
            n = self._sonar_fov(robot, self.cells, self.heading)
        else:
            n = self._thermal_fov(robot, self.cells, self.heading)
        return self._idx[:n].copy()

    def lights(self) -> np.ndarray:
        """Current (L, 6) light array (all lit lights of all robots)."""
        return self._lights_array(self.cells, self.heading, self.light_state)

    # ---- planner helpers (additive, MVE-0): pure functions of explicit poses / light settings ----------------
    def lights_from(self, cells, headings, light_state, alts=None, tilts=None) -> np.ndarray:
        """(L, 6) light array for explicit poses and light settings (rows: on, aim, beam_idx, power_frac).
        Altitude mode: (L, NL3COL) at heights `alts` (default env.alt) with tilts (default env.light_tilt)."""
        if not self.has_light.any():
            return np.zeros((0, ph.NL3COL if self.altitude_mode else ph.NLCOL))
        return self._lights_array(np.asarray(cells, dtype=np.int64).reshape(self.N, 2),
                                  np.asarray(headings, dtype=np.float64).reshape(self.N),
                                  np.asarray(light_state, dtype=np.float64).reshape(self.N, 4), alts, tilts)

    def camera_glimpse(self, r: int, cells, headings, cam_aim, lights, alts=None):
        """(flat cell indices, P_d) of robot r's camera for one glimpse at an explicit pose with `lights`
        (copies; same kernel as step/pd_map). cam_aim: (N,) rad, NaN = heading. alts: heights (altitude mode)."""
        cells = np.asarray(cells, dtype=np.int64).reshape(self.N, 2)
        headings = np.asarray(headings, dtype=np.float64).reshape(self.N)
        cam_aim = np.asarray(cam_aim, dtype=np.float64).reshape(self.N)
        n = self._cam_fov(int(r), cells, headings, cam_aim, np.ascontiguousarray(lights, dtype=np.float64), alts)
        return self._idx[:n].copy(), self._pd[:n].copy()

    def clone(self) -> "Env":
        """Cheap copy for planner rollouts: shares scene, grid/LOS, domain and constants; copies mutable state."""
        new = object.__new__(Env)
        new.__dict__.update(self.__dict__)
        for k in ("cells", "heading", "prog", "last_move", "energy", "light_state", "cam_aim", "b", "confirmed",
                  "rejected", "mine_like", "hot_like", "t_normal", "c_normal", "_gl_epoch", "_gl_ref", "_gl_z"):
            setattr(new, k, getattr(self, k).copy())
        if self.altitude_mode:
            for k in ("alt", "alt_cmd", "light_tilt"):
                setattr(new, k, getattr(self, k).copy())
        new.cues = list(self.cues)
        new._cue_truth = list(self._cue_truth)
        new.rng = copy.deepcopy(self.rng)
        new._alloc()
        return new
