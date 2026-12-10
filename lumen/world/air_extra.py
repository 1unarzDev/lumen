"""Held-out fog / air map families for the track-S air confirm (counsel OP-50 / D0115; registry source air_extra).

The S0 audit (docs/v2/S0/S0_RESULT.md (d)) found every air family already exposed (canopy_forest / burn_area in
AIRWAVE; building_floor / rubble / mine_cave in F1). These families are new generators with their own rasterisers,
layouts, crown optics, parameter tables and RNG salt (lumen.world.heldout_common); they share no generator code
path with air.py, scene.py or water_extra.py.

    sc = make_air_extra_scene("orchard_rows", seed, level="o50")          # drone: 200 m map, 2 m cells
    sc = make_air_extra_scene("container_yard", seed, level="y75")

Same interface as lumen.world.air.make_air_scene: family / level / seed -> `Scene` with `transmission` (nadir
visible fraction; 0 in occupied cells), `canopy_tau` (raw crown transmission, for Env's altitude / slant model),
`medium_scale` (ones), `clutter_warm`, `room_mask` (None), `domain` = 'drone', `recommended_bands`, plus `family`,
`level`, `kept_frac`, `region`. Size levels: drone world_hint 200 m / 2 m by default (as canopy_forest / burn_area);
every parameter is metric, so 80-300 m maps keep the same structure scale. Both families suit a drone lidar+camera
team in fog: open lanes / tracks for nadir sweeps, structure that blocks oblique views.

Families (SAR settings):
- orchard_rows: fruit orchard / vineyard / plantation blocks separated by farm tracks. Each block has its own row
  orientation; trees on a row lattice (row_spacing_m x tree_step_m) with missing trees and fallow blocks. Crowns are
  spheres of leaf-area density `lad` (nadir optical depth 0.5 x lad x chord), so the canopy is PARTIAL occlusion via
  `transmission`; dense windbreak hedgerows along some tracks (with gates) and packing sheds are binary occluders.
  A lost walker / collapsed picker shelters under the rows or against windbreaks.
  Knob: crown_r_m (0 -> 2.7) with row_spacing_m / tree_step_m closing + lad + windbreak_frac.
- container_yard: intermodal / port container yard. Blocks of container stacks (40 ft / 20 ft slots, 2.44 m wide,
  stacks adjacent within a row) separated by straddle-carrier / truck lanes; one zone rotated 90 deg; empty slots
  form pockets inside blocks; light masts at lane crossings; a reefer / office building. A worker trapped between
  stacks or in a pocket is the SAR case (port fog). Knob: fill (0.3 -> 0.97) + lane_w_m (16 -> 7).

Priors: orchard 'under_row' (x (1 + 2 (1 - tau)), x2 within 3 m of windbreaks / sheds); yard 'stack_side' (x3
within 2 m of stacks, x5 in pockets); 'uniform' always accepted. Clutter: cold camera-rejectable objects
(bins, ladders, pallets) and warm thermal false alarms (animals / machinery near sheds and tracks; reefer units and
idling trucks along stacks / lanes) at the drone YAML's middle densities unless given.
"""
from __future__ import annotations

import math

import numpy as np

from . import heldout_common as hc

AIR_EXTRA_FAMILIES = ("orchard_rows", "container_yard")
AIR_EXTRA_DOMAIN = {"orchard_rows": "drone", "container_yard": "drone"}
AIR_EXTRA_KNOB = {"orchard_rows": "crown_r_m (0 -> 2.7) + row_spacing_m / tree_step_m + lad + windbreak_frac",
                  "container_yard": "fill (0.3 -> 0.97) + lane_w_m (16 -> 7)"}
AIR_EXTRA_LEVELS = {
    "orchard_rows": [
        ("o00", {"crown_r_m": 0.0, "windbreak_frac": 0.0, "n_sheds": 1}),
        ("o25", {"crown_r_m": 1.2, "row_spacing_m": 6.0, "tree_step_m": 4.0, "lad": 1.5, "windbreak_frac": 0.2}),
        ("o50", {"crown_r_m": 1.8, "row_spacing_m": 5.5, "tree_step_m": 4.0, "lad": 2.0, "windbreak_frac": 0.35}),
        ("o75", {"crown_r_m": 2.3, "row_spacing_m": 5.0, "tree_step_m": 3.5, "lad": 2.5, "windbreak_frac": 0.5}),
        ("o90", {"crown_r_m": 2.7, "row_spacing_m": 4.5, "tree_step_m": 3.0, "lad": 3.0, "windbreak_frac": 0.6}),
    ],
    "container_yard": [
        ("y30", {"fill": 0.30, "lane_w_m": 16.0}),
        ("y55", {"fill": 0.55, "lane_w_m": 13.0}),
        ("y75", {"fill": 0.75, "lane_w_m": 10.0}),
        ("y90", {"fill": 0.90, "lane_w_m": 8.0}),
        ("y97", {"fill": 0.97, "lane_w_m": 7.0}),
    ],
}
AIR_EXTRA_BANDS = {"orchard_rows": ["dark", "light_fog", "fog", "dense_fog"],
                   "container_yard": ["dark", "haze", "light_fog", "fog", "dense_fog"]}
AIR_EXTRA_SIZE = {"orchard_rows": (200.0, 2.0), "container_yard": (200.0, 2.0)}
PRIOR_OF = {"orchard_rows": "under_row", "container_yard": "stack_side"}
_DOMAIN_CODE = 1


# ----------------------------------------------------------------------------------------------------------
# orchard_rows
# ----------------------------------------------------------------------------------------------------------
def _cuts(rng, S, span, first_max):
    out, x = [], rng.uniform(0.25, 1.0) * first_max
    while x < S:
        out.append(x)
        x += rng.uniform(*span)
    return out


def gen_orchard_rows(rng, n, h, crown_r_m=1.8, row_spacing_m=5.5, tree_step_m=4.0, lad=2.0, jitter_m=0.25,
                     block_m=(45.0, 80.0), track_w_m=4.0, p_fallow=0.12, p_missing=0.05, windbreak_frac=0.35,
                     windbreak_w_m=3.0, gate_m=6.0, n_sheds=2, shed_m=((8.0, 14.0), (14.0, 24.0)), tau_occ=0.0):
    S = n * h
    X, Y = hc.centres(n, h)
    xs, ys = _cuts(rng, S, block_m, block_m[0]), _cuts(rng, S, block_m, block_m[0])
    track = np.zeros((n, n), bool)
    for x in xs:
        track |= np.abs(X - x) <= 0.5 * track_w_m
    for y in ys:
        track |= np.abs(Y - y) <= 0.5 * track_w_m
    od = np.zeros((n, n))
    ex, ey = [0.0] + xs + [S], [0.0] + ys + [S]
    for bi in range(len(ey) - 1):
        for bj in range(len(ex) - 1):
            x0, x1 = ex[bj] + 0.5 * track_w_m, ex[bj + 1] - 0.5 * track_w_m
            y0, y1 = ey[bi] + 0.5 * track_w_m, ey[bi + 1] - 0.5 * track_w_m
            if crown_r_m <= 0 or rng.uniform() < p_fallow or x1 - x0 < 2 * crown_r_m or y1 - y0 < 2 * crown_r_m:
                continue
            along_x = rng.uniform() < 0.5
            ang = rng.uniform(-0.08, 0.08)          # rows follow the block edge within ~5 deg
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            lu, lv = (x1 - x0, y1 - y0) if along_x else (y1 - y0, x1 - x0)
            us = np.arange(-0.5 * lu + crown_r_m + 0.5, 0.5 * lu - crown_r_m, tree_step_m)
            vs = np.arange(-0.5 * lv + crown_r_m + 0.5, 0.5 * lv - crown_r_m, row_spacing_m)
            base = 0.0 if along_x else 0.5 * math.pi
            ca, sa = math.cos(base + ang), math.sin(base + ang)
            for v in vs:
                for u in us:
                    if rng.uniform() < p_missing:
                        continue
                    uu, vv = u + rng.normal(0, jitter_m), v + rng.normal(0, jitter_m)
                    tx, ty = cx + uu * ca - vv * sa, cy + uu * sa + vv * ca
                    r = crown_r_m * rng.uniform(0.85, 1.15)
                    i0, i1 = max(0, int((ty - r) / h)), min(n, int((ty + r) / h) + 2)
                    j0, j1 = max(0, int((tx - r) / h)), min(n, int((tx + r) / h) + 2)
                    yy, xx = np.mgrid[i0:i1, j0:j1]
                    d2 = ((xx + 0.5) * h - tx) ** 2 + ((yy + 0.5) * h - ty) ** 2
                    chord = 2.0 * np.sqrt(np.clip(r * r - d2, 0.0, None))
                    od[i0:i1, j0:j1] += 0.5 * lad * chord
    od[track] = 0.0
    tau = np.exp(-od)
    hard = hc.frame(n)
    wind = np.zeros((n, n), bool)
    segs = [("x", x, a, b) for x in xs for a, b in zip(ey[:-1], ey[1:])] + \
           [("y", y, a, b) for y in ys for a, b in zip(ex[:-1], ex[1:])]
    for kind, c, a, b in segs:
        if rng.uniform() >= windbreak_frac or b - a < gate_m + 4.0:
            continue
        off = (0.5 * track_w_m + 0.5 * windbreak_w_m) * (1 if rng.uniform() < 0.5 else -1)
        g = rng.uniform(a + 2.0, b - 2.0 - gate_m)  # one gate per hedgerow segment
        for s0, s1 in ((a, g), (g + gate_m, b)):
            if s1 - s0 <= 0:
                continue
            if kind == "x":
                hc.stamp_box(wind, h, c + off, 0.5 * (s0 + s1), s1 - s0, windbreak_w_m, 0.5 * math.pi)
            else:
                hc.stamp_box(wind, h, 0.5 * (s0 + s1), c + off, s1 - s0, windbreak_w_m, 0.0)
    shed = np.zeros((n, n), bool)
    for _ in range(int(n_sheds)):
        L, W = rng.uniform(*shed_m[1]), rng.uniform(*shed_m[0])
        if xs:
            x = xs[int(rng.integers(len(xs)))] + (0.5 * track_w_m + 0.5 * W + 1.0) * (1 if rng.uniform() < .5 else -1)
        else:
            x = rng.uniform(0.2, 0.8) * S
        hc.stamp_box(shed, h, x, rng.uniform(0.15, 0.85) * S, L, W, 0.5 * math.pi)
    tau = np.where(shed | wind, 1.0, tau)            # binary structure replaces crowns under it
    occ = hard | wind | shed | (tau < tau_occ)
    free = ~occ
    region = np.where(track, 2, np.where(tau < 0.999, 1, 0)).astype(np.int8)
    return dict(occ=occ, tau=tau, near=hc.near(wind | shed, free, 3.0, h), warm_bias=(track | hc.near(shed, free,
                8.0, h)), region=region)


# ----------------------------------------------------------------------------------------------------------
# container_yard
# ----------------------------------------------------------------------------------------------------------
def _yard_zone(rng, mask, pocket, mast, h, x0, y0, x1, y1, rotated, fill, lane_w_m, rows_per_block, bays_per_block,
               p_40ft, cont_w_m, cont_gap_m, mast_every_m):
    """Fill the rectangle [x0, x1] x [y0, y1] with container blocks. Rows run along u (x unless rotated)."""
    U0, U1, V0, V1 = (x0, x1, y0, y1) if not rotated else (y0, y1, x0, x1)

    def put(m, u, v, lu, lv):                      # local (u, v) box -> map
        if rotated:
            hc.stamp_box(m, h, v, u, lv, lu, 0.0)
        else:
            hc.stamp_box(m, h, u, v, lu, lv, 0.0)

    v = V0 + 0.5 * lane_w_m
    while True:
        rows = int(rng.integers(rows_per_block[0], rows_per_block[1] + 1))
        bh = rows * cont_w_m + (rows - 1) * cont_gap_m
        if v + bh > V1 - 0.5 * lane_w_m:
            break
        u = U0 + 0.5 * lane_w_m
        while True:
            slot = 12.19 if rng.uniform() < p_40ft else 6.06
            bays = int(rng.integers(bays_per_block[0], bays_per_block[1] + 1))
            bl = bays * slot + (bays - 1) * cont_gap_m
            if u + bl > U1 - 0.5 * lane_w_m:
                break
            put(pocket, u + 0.5 * bl, v + 0.5 * bh, bl, bh)
            for r in range(rows):
                for b in range(bays):
                    if rng.uniform() < fill:
                        put(mask, u + b * (slot + cont_gap_m) + 0.5 * slot, v + r * (cont_w_m + cont_gap_m)
                            + 0.5 * cont_w_m, slot, cont_w_m)
            if mast_every_m > 0 and rng.uniform() < min(1.0, (bl + lane_w_m) / mast_every_m):
                put(mast, u + bl + 0.5 * lane_w_m, v - 0.5 * lane_w_m, 0.8, 0.8)
            u += bl + lane_w_m * rng.uniform(0.8, 1.2)
        v += bh + lane_w_m * rng.uniform(0.8, 1.2)


def gen_container_yard(rng, n, h, fill=0.75, lane_w_m=10.0, rows_per_block=(4, 7), bays_per_block=(3, 6),
                       p_40ft=0.7, cont_w_m=2.44, cont_gap_m=0.3, p_rotated_zone=0.6, mast_every_m=30.0,
                       n_buildings=1, building_m=((10.0, 16.0), (20.0, 36.0)), margin_m=4.0):
    S = n * h
    stacks = np.zeros((n, n), bool)
    blocks = np.zeros((n, n), bool)
    mast = np.zeros((n, n), bool)
    split = rng.uniform(0.4, 0.65) * S if rng.uniform() < p_rotated_zone else S
    zones = [(margin_m, margin_m, split, S - margin_m, False)]
    if split < S:
        zones.append((split, margin_m, S - margin_m, S - margin_m, True))
    for x0, y0, x1, y1, rot in zones:
        _yard_zone(rng, stacks, blocks, mast, h, x0, y0, x1, y1, rot, fill, lane_w_m, rows_per_block, bays_per_block,
                   p_40ft, cont_w_m, cont_gap_m, mast_every_m)
    bldg = np.zeros((n, n), bool)
    for _ in range(int(n_buildings)):
        W, L = rng.uniform(*building_m[0]), rng.uniform(*building_m[1])
        hc.stamp_box(bldg, h, rng.uniform(0.2, 0.8) * S, margin_m + 0.5 * W + 0.5 * lane_w_m, L, W, 0.0)
    stacks &= ~bldg
    occ = hc.frame(n) | stacks | mast | bldg
    free = ~occ
    pocket = blocks & free
    region = np.where(pocket, 1, np.where(free & ~blocks, 2, 0)).astype(np.int8)
    side = hc.near(stacks | bldg, free, 2.0, h)
    return dict(occ=occ, tau=np.ones((n, n)), near=side, pocket=pocket, warm_bias=side, region=region)


AIR_EXTRA_GENERATORS = {"orchard_rows": gen_orchard_rows, "container_yard": gen_container_yard}


# ----------------------------------------------------------------------------------------------------------
# scene assembly
# ----------------------------------------------------------------------------------------------------------
def _drone_density(key: str) -> float:
    """Middle level of the drone YAML clutter densities (domain config, not a family table)."""
    from ..params import load_domain
    return float(load_domain("drone").data[key][1])


def make_air_extra_scene(gen: str, seed: int, size_m: float | None = None, h: float | None = None,
                         n_targets: int = 2, clutter_density: float | None = None, warm_density: float | None = None,
                         prior: str | None = None, target_class: str = "dark", occlusion_r: float = 10.0,
                         min_start_dist_m: float | None = None, n_start: int = 8, r_max: float | None = None,
                         level: str | None = None, index: bool = True, **kw):
    """Seeded held-out air scene. gen: AIR_EXTRA_FAMILIES; level: a preset name of AIR_EXTRA_LEVELS[gen] (explicit
    kw override it); size_m / h default AIR_EXTRA_SIZE[gen] (200 m / 2 m). clutter_density / warm_density per
    100 m^2 of free area (default: drone YAML middle level). index=False skips the LOS table / occlusion index."""
    if gen not in AIR_EXTRA_GENERATORS:
        raise KeyError(f"unknown held-out air family {gen!r}; known: {list(AIR_EXTRA_FAMILIES)}")
    gkw = dict(dict(AIR_EXTRA_LEVELS[gen])[level]) if level is not None else {}
    gkw.update(kw)
    s0, h0 = AIR_EXTRA_SIZE[gen]
    size_m, h = float(size_m or s0), float(h or h0)
    n = int(round(size_m / h))
    cd = _drone_density("clutter_density_per_100m2") if clutter_density is None else float(clutter_density)
    wd = _drone_density("warm_clutter_density_per_100m2") if warm_density is None else float(warm_density)
    rng = hc.rng_for(seed, _DOMAIN_CODE, AIR_EXTRA_FAMILIES.index(gen))
    out = AIR_EXTRA_GENERATORS[gen](rng, n, h, **gkw)
    occ, kept = hc.keep_connected_free(out["occ"])
    free = ~occ
    tau = out["tau"]
    prior = prior or PRIOR_OF[gen]
    if prior == "uniform":
        w = free.astype(float)
    elif prior == "under_row":
        w = free * (1.0 + 2.0 * (1.0 - tau)) * (1.0 + 1.0 * (out["near"] & free))
    elif prior == "stack_side":
        w = free * (1.0 + 2.0 * (out["near"] & free) + 4.0 * (out["pocket"] & free))
    else:
        raise KeyError(prior)
    w = w / w.sum()
    area = free.sum() * h * h
    m_c, m_w = int(round(cd * area / 100.0)), int(round(wd * area / 100.0))
    start, targets, clutter, (nc, nw) = hc.contacts(
        rng, occ, w, h, size_m, n_targets, min_start_dist_m, n_start,
        [(m_c, np.ones((n, n))), (m_w, 0.2 + 3.0 * (out["warm_bias"] & free))])
    params = dict(gkw, size_m=size_m, h=h, n_targets=n_targets, clutter_density=cd, warm_density=wd, prior=prior,
                  level=level)
    sc = hc.make_scene_obj(occ, w, targets, clutter, start, h, gen, params, seed, target_class, occlusion_r, r_max,
                           index)
    sc.transmission = np.where(occ, 0.0, tau)
    sc.canopy_tau = np.asarray(tau, float)
    sc.medium_scale = np.ones((n, n))
    sc.clutter_warm = np.r_[np.zeros(nc, bool), np.ones(nw, bool)]
    sc.room_mask = None
    sc.region = np.where(occ, 0, out["region"]).astype(np.int8)
    sc.family = gen
    sc.level = level
    sc.kept_frac = kept
    sc.domain = AIR_EXTRA_DOMAIN[gen]
    sc.recommended_bands = AIR_EXTRA_BANDS[gen]
    return sc


__all__ = ["AIR_EXTRA_FAMILIES", "AIR_EXTRA_GENERATORS", "AIR_EXTRA_LEVELS", "AIR_EXTRA_KNOB", "AIR_EXTRA_DOMAIN",
           "AIR_EXTRA_SIZE", "AIR_EXTRA_BANDS", "make_air_extra_scene"]
