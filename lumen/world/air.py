"""Seeded air-domain scene generators (AIRDOM, goal Amendment 2): SAR drones over forest / burn areas and ground
swarms in smoke-filled buildings / rubble.

    sc = make_air_scene("canopy_forest", seed, canopy_cover=0.6)      # drone: 200 m map, 2 m cells (world_hint)
    sc = make_air_scene("building_floor", seed, room_m=5.0, h=0.5)    # swarm: 40 m map, 0.5 m cells

Returns the same `lumen.world.scene.Scene` as `make_scene` (occ, prior, targets, clutter, start, grid, occlusion
index at `occlusion_r`). Extra per-scene fields are attached as attributes (read by nothing in the current Env):

- `transmission` (ny, nx) float in [0, 1]: nadir canopy gap fraction (fraction of a ground cell visible from straight
  above through crowns). 1 everywhere except canopy generators. Binary `occ` cannot express partial occlusion, so the
  canopy is represented twice: (a) `transmission` (the physical quantity) and (b) a binary proxy, occ |= transmission
  < tau_occ (dense crown cores), so the current Env / LOS / occlusion indices see the canopy now. tau_occ = 0 gives
  no binary proxy (pure above-canopy flight; occlusion only through `transmission`, which Env does not yet honour).
  `slant_transmission` is the reference model for the Env change (AIRDOM report).
- `medium_scale` (ny, nx) float: multiplier on the band's sigma per cell (smoke plume heterogeneity; burn_area only,
  1 elsewhere). Env uses one global sigma; honouring this needs path-integrated sigma (report).
- `clutter_warm` (M,) bool: which clutter objects are warm (thermal false-alarm sources: animals, sun-heated rocks,
  embers, radiators, fire remnants). Scene.clutter = [cold ..., warm ...]. The current Env applies thermal p_fa to
  every clutter object (cold ones too); honouring the mask is a one-line Env change (report).
- `recommended_bands`: medium bands of the domain YAML that the generator is meant for.

Victims: drawn from the prior (as make_scene). Priors: 'canopy' (mass x (1 + a (1 - transmission)): lost people
shelter under trees), 'rooms' (rooms 1, corridors `corridor_w`), 'structure' (x3 next to occluders: voids in
rubble), 'uniform'.

Occlusion knobs (`AIR_OCCLUSION_KNOB`) and low -> high presets (`AIR_LEVELS`) are documented below; the measured
index spans are in docs/experiments/AIRDOM/REPORT.md (`air_indices`).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .grid import Grid
from .scene import Scene, _largest_component, occlusion_index

AIR_DOMAIN = {"canopy_forest": "drone", "burn_area": "drone", "building_floor": "swarm", "rubble": "swarm",
              "mine_cave": "swarm"}
AIR_OCCLUSION_KNOB = {"canopy_forest": "canopy_cover", "burn_area": "n_rocks (+ residual_cover)",
                      "building_floor": "room_m (smaller = more occluded; + door_m, p_side_door, furniture)", "rubble": "rubble_frac",
                      "mine_cave": "turn_sd + n_adits (winding drifts, dead-end adits)"}
# documented low -> high occlusion presets (generator kwargs); ranges: canopy_cover 0-0.9, residual_cover 0-0.3,
# n_rocks 0-60 per 200 m map, room_m 19-3.5 m (with wider doors / side doors at the open end), furniture 0-4 per room, rubble_frac 0-0.4
AIR_LEVELS = {
    "canopy_forest": [("c00", {"canopy_cover": 0.0}), ("c30", {"canopy_cover": 0.3}),
                      ("c60", {"canopy_cover": 0.6}), ("c80", {"canopy_cover": 0.8}),
                      ("c90", {"canopy_cover": 0.9, "tau_occ": 0.03})],   # 0.1 fragments the free space
    "burn_area": [("r0", {"n_rocks": 0, "residual_cover": 0.0}), ("r15", {"n_rocks": 15, "residual_cover": 0.1}),
                  ("r40", {"n_rocks": 40, "residual_cover": 0.2}), ("r60", {"n_rocks": 60, "residual_cover": 0.3})],
    "building_floor": [("hall", {"room_m": 19.0, "room_depth_m": 8.0, "door_m": 3.0, "corridor_m": 3.0,
                                 "p_side_door": 1.0, "furniture": 0}),
                       ("open", {"room_m": 12.0, "room_depth_m": 6.0, "door_m": 2.0, "p_side_door": 1.0,
                                 "furniture": 0}),
                       ("r8", {"room_m": 8.0, "furniture": 1}), ("r5", {"room_m": 5.0, "furniture": 2}),
                       ("r3", {"room_m": 3.5, "furniture": 3, "p_side_door": 0.0})],
    "rubble": [("f00", {"rubble_frac": 0.0}), ("f10", {"rubble_frac": 0.1}), ("f20", {"rubble_frac": 0.2}),
               ("f30", {"rubble_frac": 0.3}), ("f40", {"rubble_frac": 0.4})],
    "mine_cave": [("m1", {"turn_sd": 0.25, "n_adits": 6}), ("m2", {"turn_sd": 0.45, "n_adits": 10})],
}
RECOMMENDED_BANDS = {
    "canopy_forest": ["dark", "light_fog", "fog", "dense_fog"],
    "burn_area": ["light_smoke", "smoke", "dense_smoke"],
    "building_floor": ["dark", "light_smoke", "smoke", "dense_smoke"],
    "rubble": ["dust", "smoke", "dense_smoke", "smoldering_smoke"],
    "mine_cave": ["dark", "dust", "smoke"],
}
# default map / cell per generator (drone from drone.yaml world_hint; swarm floor plans finer than world_hint)
DEFAULT_SIZE = {"canopy_forest": (200.0, 2.0), "burn_area": (200.0, 2.0), "building_floor": (40.0, 0.5),
                "rubble": (40.0, 0.5), "mine_cave": (40.0, 0.5)}


def _border(ny, nx):
    occ = np.zeros((ny, nx), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    return occ


def _cells(m, h, lo=1):
    return max(lo, int(round(m / h)))


# ----------------------------------------------------------------------------------------------------------
# drone generators
# ----------------------------------------------------------------------------------------------------------
def _crowns(rng, ny, nx, h, cover, r_rng, cluster, crown_T):
    """Boolean-model crowns (optionally Neyman-Scott clustered). Returns nadir transmission field (product over
    overlapping crowns of crown_T ** sqrt(1 - (rho/r)^2): path length through an ellipsoidal crown)."""
    tau = np.ones((ny, nx))
    if cover <= 0:
        return tau
    W, H = nx * h, ny * h
    r_mean2 = (r_rng[0] ** 2 + r_rng[0] * r_rng[1] + r_rng[1] ** 2) / 3.0
    lam = -math.log(max(1.0 - cover, 1e-6)) / (math.pi * r_mean2)        # crowns per m^2 for nominal cover
    n = int(rng.poisson(lam * W * H))
    if cluster > 0:
        n_par = max(1, int(round(n / (1.0 + 4.0 * cluster))))
        par = rng.uniform(0, 1, (n_par, 2)) * (W, H)
        k = rng.integers(n_par, size=n)
        spread = 6.0 + 10.0 * (1.0 - min(cluster, 1.0))
        xy = par[k] + rng.normal(0, spread, (n, 2))
        xy = np.mod(xy, (W, H))
    else:
        xy = rng.uniform(0, 1, (n, 2)) * (W, H)
    rad = rng.uniform(r_rng[0], r_rng[1], n)
    lt = math.log(crown_T)
    od = np.zeros((ny, nx))
    for (x, y), r in zip(xy, rad):
        i0, i1 = max(0, int((y - r) / h)), min(ny, int((y + r) / h) + 1)
        j0, j1 = max(0, int((x - r) / h)), min(nx, int((x + r) / h) + 1)
        yy, xx = np.mgrid[i0:i1, j0:j1]
        rho2 = (((xx + 0.5) * h - x) ** 2 + ((yy + 0.5) * h - y) ** 2) / (r * r)
        m = rho2 < 1.0
        od[i0:i1, j0:j1] += np.where(m, -lt * np.sqrt(np.clip(1.0 - rho2, 0, 1)), 0.0)
    return np.exp(-od)


def gen_canopy_forest(rng, ny, nx, h, canopy_cover=0.6, crown_r_m=(2.5, 5.0), crown_T=0.15, cluster=0.3,
                      tau_occ=0.1, n_clearings=2, clearing_r_m=(8.0, 15.0)):
    """Forest seen from a drone. canopy_cover (0-0.9): nominal crown cover (occlusion knob). crown_T: nadir
    transmission through one crown centre (LAI ~3.8, k 0.5 -> 0.15; ASSUMPTION). Clearings: crown-free discs
    (launch site / meadows). Binary proxy: occ = tau < tau_occ (dense crown cores / overlaps).
    Returns (occ, transmission, medium_scale)."""
    tau = _crowns(rng, ny, nx, h, canopy_cover, crown_r_m, cluster, crown_T)
    W, H = nx * h, ny * h
    yy, xx = np.mgrid[0:ny, 0:nx]
    X, Y = (xx + 0.5) * h, (yy + 0.5) * h
    # launch clearing at the lower-left corner (start) + random clearings
    cen = [(0.06 * W, 0.94 * H, 10.0)] + [(rng.uniform(0.15, 0.9) * W, rng.uniform(0.1, 0.85) * H,
                                           rng.uniform(*clearing_r_m)) for _ in range(int(n_clearings))]
    for x, y, r in cen:
        tau[(X - x) ** 2 + (Y - y) ** 2 < r * r] = 1.0
    occ = _border(ny, nx)
    if tau_occ > 0:
        occ |= tau < tau_occ
    return occ, tau, np.ones((ny, nx))


def gen_burn_area(rng, ny, nx, h, n_rocks=15, rock_m=(2.0, 6.0), residual_cover=0.1, crown_r_m=(2.5, 5.0),
                  crown_T=0.3, tau_occ=0.1, plume_w_m=30.0, plume_peak=2.0, plume_bg=0.3):
    """Wildfire burn area: sparse binary occluders (rock outcrops / snag piles, n_rocks), residual unburnt crowns
    (residual_cover, partial transmission), and a smoke plume band: medium_scale = bg + (peak - bg) exp(-d^2/2w^2)
    across a straight band of random orientation (multiplier on the band sigma)."""
    occ = _border(ny, nx)
    W, H = nx * h, ny * h
    for _ in range(int(n_rocks)):
        L = rng.uniform(*rock_m)
        w = rng.uniform(rock_m[0], L)
        cy, cx, a = rng.uniform(0.1, 0.95) * H, rng.uniform(0.1, 0.95) * W, rng.uniform(0, math.pi)
        yy, xx = np.mgrid[0:ny, 0:nx]
        X, Y = (xx + 0.5) * h - cx, (yy + 0.5) * h - cy
        u = X * math.cos(a) + Y * math.sin(a)
        v = -X * math.sin(a) + Y * math.cos(a)
        occ |= (u / (L / 2)) ** 2 + (v / (w / 2)) ** 2 <= 1.0
    tau = _crowns(rng, ny, nx, h, residual_cover, crown_r_m, 0.5, crown_T)
    if tau_occ > 0:
        occ |= tau < tau_occ
    yy, xx = np.mgrid[0:ny, 0:nx]
    X, Y = (xx + 0.5) * h, (yy + 0.5) * h
    a = rng.uniform(0, math.pi)
    px, py = rng.uniform(0.3, 0.7) * W, rng.uniform(0.3, 0.7) * H
    d = -(X - px) * math.sin(a) + (Y - py) * math.cos(a)
    ms = plume_bg + (plume_peak - plume_bg) * np.exp(-0.5 * (d / plume_w_m) ** 2)
    occ[ny - _cells(12.0, h):, : _cells(12.0, h)] = False        # launch pad clear
    occ |= _border(ny, nx)
    return occ, tau, ms


# ----------------------------------------------------------------------------------------------------------
# swarm generators
# ----------------------------------------------------------------------------------------------------------
def gen_building_floor(rng, ny, nx, h, room_m=5.0, room_depth_m=5.0, corridor_m=2.0, door_m=1.0,
                       p_side_door=0.2, furniture=2, furniture_m=(0.5, 1.5), wall_m=None):
    """Office/residential floor: horizontal double-loaded corridors (rooms on both sides) joined by a vertical
    corridor along the west wall, entrance at the south-west corner. Each room has one door (door_m) onto its
    corridor, plus doors to the next room with p_side_door. `furniture` boxes per room, kept >= 1 cell from the walls
    (no room is cut off). Occlusion knob: room_m (3.5-10 m; smaller = more walls), furniture (0-4).
    Returns (occ, room_mask)."""
    occ = _border(ny, nx)
    t = _cells(wall_m or h, h)
    dep, cor, rw, door = _cells(room_depth_m, h, 2), _cells(corridor_m, h, 1), _cells(room_m, h, 2), \
        _cells(door_m, h, 1)
    room = np.zeros((ny, nx), dtype=bool)
    x0 = 1 + cor                     # west corridor occupies columns 1 .. cor
    occ[:, x0:x0 + t] = True         # wall between west corridor and the wings
    y = 1
    rooms = []                       # (i0, i1, j0, j1, door_row, door_side)
    while True:
        # band: rooms (north wing) / wall / corridor / wall / rooms (south wing) / wall
        r1 = (y, y + dep)
        w1 = r1[1]
        c = (w1 + t, w1 + t + cor)
        w2 = c[1]
        r2 = (w2 + t, w2 + t + dep)
        w3 = r2[1]
        if r1[1] > ny - 2:
            break
        last = r2[1] > ny - 2
        occ[w1:w1 + t, x0:] = True
        if not last:
            occ[w2:w2 + t, x0:] = True
            occ[w3:w3 + t, x0:] = True
        if c[0] < ny - 1:
            occ[c[0]:min(c[1], ny - 1), x0 - t:x0 + t] = False   # corridor meets the west corridor
        wings = [(r1, w1, +1)] + ([(r2, w2, -1)] if not last and r2[0] < ny - 1 else [])
        for (a, b), wall_row, side in wings:
            b = min(b, ny - 1)
            js = list(range(x0 + t, nx - 1, rw + t))
            for j0 in js:
                j1 = min(j0 + rw, nx - 1)
                if j1 - j0 < 2:
                    occ[a:b, j0:nx - 1] = True
                    continue
                if j1 < nx - 1:
                    occ[a:b, j1:j1 + t] = True
                room[a:b, j0:j1] = True
                rooms.append((a, b, j0, j1))
                if c[0] < ny - 1:
                    d0 = int(rng.integers(j0, max(j0 + 1, j1 - door + 1)))
                    occ[wall_row:wall_row + t, d0:d0 + door] = False
                if j1 < nx - 1 and rng.random() < p_side_door and b - a > door:
                    e0 = int(rng.integers(a, b - door + 1))
                    occ[e0:e0 + door, j1:j1 + t] = False
        if last:
            break
        y = w3 + t
    occ[:, 1:x0] = False                                          # west corridor
    occ |= _border(ny, nx)
    for a, b, j0, j1 in rooms:
        for _ in range(int(furniture)):
            s1, s2 = _cells(rng.uniform(*furniture_m), h), _cells(rng.uniform(*furniture_m), h)
            if b - a - 2 <= s1 + 1 or j1 - j0 - 2 <= s2 + 1:
                continue
            i = int(rng.integers(a + 1, b - 1 - s1))
            j = int(rng.integers(j0 + 1, j1 - 1 - s2))
            occ[i:i + s1, j:j + s2] = True
    return occ, room & ~occ


def gen_rubble(rng, ny, nx, h, rubble_frac=0.2, pile_m=(0.5, 4.0), n_walls=4, wall_len_m=(4.0, 12.0),
               max_tries=4000):
    """Collapsed structure: free floor with random debris piles (ellipses, area fraction rubble_frac = occlusion
    knob, 0-0.4) and remnant wall segments with gaps. Entrance kept clear at the south-west corner."""
    occ = _border(ny, nx)
    W, H = nx * h, ny * h
    yy, xx = np.mgrid[0:ny, 0:nx]
    X, Y = (xx + 0.5) * h, (yy + 0.5) * h
    t = max(1, _cells(0.3, h))
    for _ in range(int(n_walls)):
        L = rng.uniform(*wall_len_m)
        cx, cy, a = rng.uniform(0.1, 0.9) * W, rng.uniform(0.1, 0.9) * H, rng.choice([0.0, math.pi / 2])
        u = (X - cx) * math.cos(a) + (Y - cy) * math.sin(a)
        v = -(X - cx) * math.sin(a) + (Y - cy) * math.cos(a)
        seg = (np.abs(u) <= L / 2) & (np.abs(v) <= t * h / 2 + 1e-9)
        g0 = rng.uniform(-L / 2, L / 2 - 1.2)
        seg &= ~((u > g0) & (u < g0 + 1.2))                          # one gap per remnant
        occ |= seg
    target = float(rubble_frac) * occ.size
    k = 0
    while (occ.sum() - 2 * (nx + ny)) < target and k < max_tries:
        k += 1
        A, B = rng.uniform(*pile_m), rng.uniform(*pile_m)
        cx, cy, a = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0, math.pi)
        u = (X - cx) * math.cos(a) + (Y - cy) * math.sin(a)
        v = -(X - cx) * math.sin(a) + (Y - cy) * math.cos(a)
        occ |= (u / (A / 2)) ** 2 + (v / (B / 2)) ** 2 <= 1.0
    occ[ny - _cells(3.0, h) - 1:, : _cells(3.0, h) + 1] = False
    occ |= _border(ny, nx)
    return occ


def gen_mine_cave(rng, ny, nx, h, n_drifts=3, drift_m=(2.0, 3.0), turn_sd=0.25, n_adits=6, adit_m=(4.0, 12.0),
                  adit_w_m=(1.2, 2.0), n_voids=3, void_m=(3.0, 7.0), step_m=0.5):
    """Underground mine / cave (LAMPLIGHT C1): winding drifts (smoothed random-walk tunnels; the first starts at the
    south-west portal, later ones branch off existing drifts), dead-end branch adits off the drifts, and voids
    (stopes / chambers, ellipses on the drift line). Everything is carved out of solid rock, so every free cell is
    connected. Occlusion knob: turn_sd (winding, rad per sqrt(m)) + n_adits (more dead ends = more corners)."""
    occ = np.ones((ny, nx), dtype=bool)
    W, H = nx * h, ny * h

    def carve(x, y, a, b, ang=0.0):                        # ellipse semi-axes a, b (m) at (x, y), local window
        R = max(a, b) + h
        i0, i1 = max(0, int((y - R) / h)), min(ny, int((y + R) / h) + 2)
        j0, j1 = max(0, int((x - R) / h)), min(nx, int((x + R) / h) + 2)
        yy, xx = np.mgrid[i0:i1, j0:j1]
        dx, dy = (xx + 0.5) * h - x, (yy + 0.5) * h - y
        u, v = dx * math.cos(ang) + dy * math.sin(ang), -dx * math.sin(ang) + dy * math.cos(ang)
        occ[i0:i1, j0:j1] &= ~((u / a) ** 2 + (v / b) ** 2 <= 1.0)

    line = []                                               # (x, y, heading) drift centreline points
    for d in range(int(n_drifts)):
        if d == 0:
            x, y, a, L = 1.5, H - 1.5, -math.pi / 4, 1.6 * max(W, H)
        else:
            x, y, a0 = line[int(rng.integers(len(line)))]
            a, L = a0 + rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.4), rng.uniform(0.5, 1.0) * max(W, H)
        w = rng.uniform(*drift_m) / 2
        for _ in range(int(L / step_m)):
            a += rng.normal(0.0, turn_sd * math.sqrt(step_m))
            cx, cy = W / 2 - x, H / 2 - y                    # steer back towards the centre near the border
            if min(x, y, W - x, H - y) < 4.0:
                a += 0.3 * math.sin(math.atan2(cy, cx) - a)
            x = float(np.clip(x + step_m * math.cos(a), 1.5, W - 1.5))
            y = float(np.clip(y + step_m * math.sin(a), 1.5, H - 1.5))
            carve(x, y, w, w)
            line.append((x, y, a))
    for _ in range(int(n_adits)):                           # dead-end side tunnels, roughly perpendicular
        x, y, a0 = line[int(rng.integers(len(line)))]
        a = a0 + rng.choice([-1.0, 1.0]) * (math.pi / 2 + rng.normal(0.0, 0.3))
        w, L = rng.uniform(*adit_w_m) / 2, rng.uniform(*adit_m)
        for k in range(int(L / step_m)):
            x = float(np.clip(x + step_m * math.cos(a), 1.0, W - 1.0))
            y = float(np.clip(y + step_m * math.sin(a), 1.0, H - 1.0))
            carve(x, y, w, w)
    for _ in range(int(n_voids)):                           # stopes / chambers on the drift line
        x, y, _a = line[int(rng.integers(len(line)))]
        carve(x, y, rng.uniform(*void_m) / 2, rng.uniform(*void_m) / 2, rng.uniform(0, math.pi))
    occ[ny - _cells(3.0, h) - 1:, : _cells(3.0, h) + 1] = False   # portal
    occ |= _border(ny, nx)
    return occ


AIR_GENERATORS = {"canopy_forest": gen_canopy_forest, "burn_area": gen_burn_area,
                  "building_floor": gen_building_floor, "rubble": gen_rubble,
                  "mine_cave": gen_mine_cave}


# ----------------------------------------------------------------------------------------------------------
# scene assembly
# ----------------------------------------------------------------------------------------------------------
def _density_default(domain_name, key, level=1):
    try:
        from ..params import load_domain
        return float(load_domain(domain_name).data[key][level])
    except Exception:
        return {"clutter_density_per_100m2": 0.5, "warm_clutter_density_per_100m2": 0.1}[key]


def _place(rng, cand_flat, weights, m):
    if m <= 0 or cand_flat.size == 0:
        return np.zeros(0, dtype=np.int64)
    w = weights[cand_flat].astype(float)
    w = w / w.sum() if w.sum() > 0 else None
    return rng.choice(cand_flat, size=min(m, cand_flat.size), replace=False, p=w)


def make_air_scene(gen: str, seed: int, size_m: float | None = None, h: float | None = None, n_targets: int = 2,
                   clutter_density: float | None = None, warm_density: float | None = None,
                   prior: str | None = None, target_class: str = "dark", occlusion_r: float = 10.0,
                   min_start_dist_m: float | None = None, n_start: int = 8, r_max: float | None = None,
                   canopy_prior_a: float = 2.0, corridor_w: float = 0.2, **kw) -> Scene:
    """Build a seeded air-domain scene (same Scene type as make_scene).

    gen: one of AIR_GENERATORS; kw: generator parameters (see gen_* signatures, AIR_LEVELS).
    size_m / h: default DEFAULT_SIZE[gen] (drone: world_hint 200 m / 2 m; swarm floors 40 m / 0.5 m; use 30-60 m and
    h 0.5-1 m). clutter_density: cold person-like clutter per 100 m^2 of free area (camera-rejectable; default = the
    domain YAML middle level); warm_density: warm clutter per 100 m^2 (thermal false alarms; default YAML middle).
    prior: 'canopy' (canopy_forest / burn_area default), 'rooms' (building_floor default), 'structure' (rubble
    default), 'uniform'. Cue/target placement as make_scene: targets drawn from the prior >= min_start_dist_m from
    the start (default 0.15 x map side).
    """
    if gen not in AIR_GENERATORS:
        raise KeyError(f"unknown air generator {gen!r}; known: {sorted(AIR_GENERATORS)}")
    dom = AIR_DOMAIN[gen]
    s0, h0 = DEFAULT_SIZE[gen]
    size_m = float(size_m or s0)
    h = float(h or h0)
    if clutter_density is None:
        clutter_density = _density_default(dom, "clutter_density_per_100m2")
    if warm_density is None:
        warm_density = _density_default(dom, "warm_clutter_density_per_100m2")
    prior = prior or {"canopy_forest": "canopy", "burn_area": "canopy", "building_floor": "rooms",
                      "rubble": "structure", "mine_cave": "uniform"}[gen]
    rng = np.random.default_rng([int(seed), 0xA1D0])
    n = int(round(size_m / h))
    tau = np.ones((n, n))
    ms = np.ones((n, n))
    room = None
    if gen in ("canopy_forest", "burn_area"):
        occ, tau, ms = AIR_GENERATORS[gen](rng, n, n, h, **kw)
    elif gen == "building_floor":
        occ, room = AIR_GENERATORS[gen](rng, n, n, h, **kw)
    else:
        occ = AIR_GENERATORS[gen](rng, n, n, h, **kw)
    occ = _largest_component(occ)
    free = ~occ
    if prior == "uniform":
        w = free.astype(float)
    elif prior == "canopy":
        w = free * (1.0 + canopy_prior_a * (1.0 - tau))
    elif prior == "rooms":
        if room is None:
            raise ValueError("prior 'rooms' needs building_floor")
        w = free * np.where(room, 1.0, corridor_w)
    elif prior == "structure":
        adj = ndimage.binary_dilation(occ, structure=np.ones((3, 3))) & free
        w = free * (1.0 + 2.0 * adj)
    else:
        raise KeyError(prior)
    w = w / w.sum()
    fi, fj = np.nonzero(free)
    d0 = (fi - (n - 3)) ** 2 + (fj - 2) ** 2
    s0i = int(np.argmin(d0))
    dd = (fi - fi[s0i]) ** 2 + (fj - fj[s0i]) ** 2
    order = np.argsort(dd, kind="stable")[:n_start]
    start = np.stack([fi[order], fj[order]], 1).astype(np.int64)
    md = 0.15 * size_m if min_start_dist_m is None else float(min_start_dist_m)
    pw = w.ravel().copy()
    ii, jj = np.divmod(np.arange(pw.size), n)
    pw = pw * ((((ii - fi[s0i]) ** 2 + (jj - fj[s0i]) ** 2) * h * h) >= md ** 2)
    pw /= pw.sum()
    tflat = rng.choice(pw.size, size=n_targets, replace=False, p=pw)
    targets = np.stack(np.divmod(tflat, n), 1).astype(np.int64)
    # clutter: cold uniform over free cells; warm: radiators next to walls in rooms (building), else uniform
    area = free.sum() * h * h
    cand = np.setdiff1d(np.flatnonzero(free.ravel()), tflat)
    m_c = int(round(clutter_density * area / 100.0))
    m_w = int(round(warm_density * area / 100.0))
    ones = np.ones(free.size)
    cold = _place(rng, cand, ones, m_c)
    cand2 = np.setdiff1d(cand, cold)
    if gen == "building_floor":
        wall_adj = (ndimage.binary_dilation(occ, structure=np.ones((3, 3))) & free & room).ravel()
        wwt = 0.2 + wall_adj * 4.0
    elif gen == "burn_area":
        wwt = 0.2 + (ms.ravel() > 1.0)          # embers / hot spots concentrated along the active plume
    else:
        wwt = ones
    warm = _place(rng, cand2, wwt.astype(float), m_w)
    cflat = np.concatenate([cold, warm]).astype(np.int64)
    clutter = np.stack(np.divmod(cflat, n), 1).astype(np.int64) if cflat.size else np.zeros((0, 2), np.int64)
    grid = Grid(occ, h, r_max=r_max)
    params = dict(kw, size_m=size_m, h=h, n_targets=n_targets, clutter_density=float(clutter_density),
                  warm_density=float(warm_density), prior=prior)
    sc = Scene(occ=occ, prior=w, targets=targets, clutter=clutter, start=start, h=h, generator=gen, params=params,
               seed=int(seed), target_class=target_class, occlusion_r=occlusion_r, grid=grid)
    sc.transmission = np.where(occ, 0.0, tau)
    sc.canopy_tau = np.asarray(tau, float)          # raw crown transmission (AIRFIX: slant canopy view; rocks are not canopy)
    sc.medium_scale = ms
    sc.clutter_warm = np.r_[np.zeros(cold.size, bool), np.ones(warm.size, bool)]
    sc.room_mask = room
    sc.domain = dom
    sc.recommended_bands = RECOMMENDED_BANDS[gen]
    sc.occlusion_index = occlusion_index(sc, occlusion_r)
    return sc


# ----------------------------------------------------------------------------------------------------------
# indices
# ----------------------------------------------------------------------------------------------------------
def canopy_index(scene) -> float:
    """Prior-weighted mean nadir canopy occlusion 1 - transmission over free cells (0 without canopy)."""
    tau = getattr(scene, "transmission", None)
    if tau is None:
        return 0.0
    p = scene.prior
    return float(((1.0 - tau) * p).sum() / p.sum())


def air_indices(scene, r: float | None = None, vT: float | None = None, speed: float | None = None) -> dict:
    """Both existing occlusion indices plus the canopy index.

    oi_f0: F0 hiddenness index (scene.occlusion_index, r = scene.occlusion_r).
    oi_local / oi_reach: lumen.theory.t11 local hiddenness and reach occlusion index at radius r (default
    scene.occlusion_r) with time budget vT (default speed x 120 s as mve0; speed from the domain YAML).
    oi_canopy: prior-weighted 1 - transmission. oi_comb: 1 - (1 - oi_local)(1 - oi_canopy) (independence)."""
    from ..theory.t11_occlusion import local_hiddenness_index, reach_occlusion_index
    r = float(r or scene.occlusion_r)
    if vT is None:
        if speed is None:
            from ..params import load_domain
            speed = float(load_domain(getattr(scene, "domain", "swarm")).platform["speed_mps"])
        vT = speed * 120.0
    oi_local = float(local_hiddenness_index(scene.occ, scene.prior, r, scene.h))
    oi_reach = float(reach_occlusion_index(scene.occ, scene.prior, scene.start, r, vT, scene.h))
    oc = canopy_index(scene)
    return dict(oi_f0=float(scene.occlusion_index), oi_local=oi_local, oi_reach=oi_reach, oi_canopy=oc,
                oi_comb=1.0 - (1.0 - oi_local) * (1.0 - oc), occ_frac=float(scene.occ.mean()), r=r, vT=vT)


# ----------------------------------------------------------------------------------------------------------
# reference model for the Env change: slant view through a canopy layer
# ----------------------------------------------------------------------------------------------------------
def slant_transmission(transmission: np.ndarray, h: float, src_ij, dst_ij, altitude_m: float = 30.0,
                       canopy_top_m: float = 20.0, canopy_base_m: float = 5.0, samples_per_cell: int = 4) -> float:
    """Visible fraction of ground cell dst seen from a sensor at altitude_m above cell src through the canopy.

    Each cell's nadir transmission tau_c = exp(-k_c (top - base)) defines a leaf-area extinction k_c. The 3-D ray from
    the target (height 0) to the sensor (height H) is inside the canopy layer only over the horizontal fraction
    [base/H, top/H] of the projected segment, measured from the TARGET end; optical depth = sum over that part of
    k_c * dz / sin(elevation) = -ln(tau_c) * (dz / (top - base)) / sin(e). Nadir (src == dst) gives tau_dst.
    Under-canopy flight (H < top) is not modelled here (use the binary occ / LOS)."""
    if altitude_m <= canopy_top_m:
        raise ValueError("sensor must fly above the canopy top")
    (i0, j0), (i1, j1) = dst_ij, src_ij
    dx, dy = (j1 - j0) * h, (i1 - i0) * h
    d = math.hypot(dx, dy)
    sin_e = altitude_m / math.hypot(d, altitude_m)
    if d < 1e-9:
        return float(transmission[i0, j0])
    f0, f1 = canopy_base_m / altitude_m, canopy_top_m / altitude_m
    n = max(2, int(math.ceil((f1 - f0) * d / h * samples_per_cell)))
    fs = f0 + (np.arange(n) + 0.5) / n * (f1 - f0)
    ii = np.clip(np.floor(i0 + 0.5 + fs * (i1 - i0)).astype(int), 0, transmission.shape[0] - 1)
    jj = np.clip(np.floor(j0 + 0.5 + fs * (j1 - j0)).astype(int), 0, transmission.shape[1] - 1)
    tau = np.clip(transmission[ii, jj], 1e-6, 1.0)
    dz_frac = 1.0 / n                                   # each sample covers 1/n of the canopy depth
    od = float((-np.log(tau) * dz_frac).sum()) / sin_e
    return math.exp(-od)


__all__ = ["AIR_GENERATORS", "AIR_DOMAIN", "AIR_LEVELS", "AIR_OCCLUSION_KNOB", "RECOMMENDED_BANDS", "DEFAULT_SIZE",
           "make_air_scene", "air_indices", "canopy_index", "slant_transmission"]
