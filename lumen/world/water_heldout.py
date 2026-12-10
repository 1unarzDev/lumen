"""Held-out water map families for the track-S water confirm (counsel OP-50 / D0115).

The S0 audit (docs/v2/S0/S0_RESULT.md (d)) found every existing water family already exposed (harbour_berths,
rock_cave, kelp_forest in GEN-WATERENV / regime.py:653; flooded_structure in the 2-seed smoke; scene.py harbour /
cave in the GEN-THEORY forecasts). These two families are new generators with their own rasterisers, layouts,
parameter tables and RNG salt (lumen.world.heldout_common); they share no generator code path with scene.py,
water_extra.py or air.py.

    sc = make_water_scene("debris_slope", seed, level="L2")                  # 40 m / 1 m default
    sc = make_water_scene("canyon_wall", seed, size_m=80.0, h=1.0, level="L3")

Same interface as lumen.world.water_extra.make_water_scene: family / level / seed -> `Scene` (occ, prior, targets,
clutter, start, grid, occlusion index at occlusion_r), plus the attributes Env and the water tools read:
`transmission` = `canopy_tau` (1 in free space, 0 in rock: both families are binary occluders), `region`,
`clutter_kind`, `family`, `level`, `kept_frac`, `domain` = 'water', `recommended_bands`. Size levels: L0..L4
(low -> high occlusion), maps 40 or 80 m (any >= 24 m works; every parameter is metric), h 0.5-1 m.

Families (SAR / inspection settings):
- debris_slope: a bridge span / embankment collapse into a river or harbour channel. Rip-rap bank along the north
  edge with a rough toe; a debris fan spreading downslope (south) from the collapse axis: concrete slabs and blocks
  whose number density decays with distance from the bank (fan_len_m) and laterally (fan widens downslope), size
  sorted coarse-near-source; broken girders lying along the span axis with buried gaps; a bridge-pier footing on
  the axis. Current runs west -> east: victims, vehicles and debris lodge in the LEE (east side) of blocks.
  Knob: block_density (0 -> 15 per 100 m^2 at the bank) + fan_len_m + n_girders.
- canyon_wall: a flooded gorge / quarry slot / submarine-canyon reach crossing the map west -> east, inspected
  along its walls. Meandering centreline (two sinusoids), independently roughened north / south walls, talus spurs
  projecting from the walls, niches (undercuts) carved into the rock, dead-end side gullies, fallen blocks on the
  floor near the walls. Knob: width_m (30 -> 9) + meander_m + spur / niche / gully density.

Target priors: debris_slope 'lee' (x4 in the 2.5 m lee of debris, x2 inside the fan), canyon_wall 'wall_foot' (x3
within 2 m of rock, x5 in niches and gullies); 'uniform' always accepted. Clutter (sonar mine-like / camera
false-alarm objects): debris_slope slab fragments / rebar tangles / tyres / road signs biased to the fan;
canyon_wall fallen blocks / ghost nets / debris biased to the wall foot. Default density CLUTTER_PER_100M2.
"""
from __future__ import annotations

import math

import numpy as np

from . import heldout_common as hc

WATER_HELDOUT_FAMILIES = ("debris_slope", "canyon_wall")
WATER_HELDOUT_KNOB = {
    "debris_slope": "block_density (0 -> 15 per 100 m^2 at the bank) + fan_len_m (10 -> 24) + n_girders (0 -> 4)",
    "canyon_wall": "width_m (30 -> 9) + meander_m (2 -> 8) + spur_every_m / niches_per_100m / gully_every_m",
}
WATER_HELDOUT_LEVELS = {
    "debris_slope": {
        "L0": dict(block_density=0.0, fan_len_m=10.0, n_girders=0, bg_blocks_per_1000=0.5),
        "L1": dict(block_density=3.0, fan_len_m=12.0, n_girders=1, bg_blocks_per_1000=1.0),
        "L2": dict(block_density=6.0, fan_len_m=16.0, n_girders=2, bg_blocks_per_1000=1.5),
        "L3": dict(block_density=10.0, fan_len_m=20.0, n_girders=3, bg_blocks_per_1000=2.0),
        "L4": dict(block_density=15.0, fan_len_m=24.0, n_girders=4, bg_blocks_per_1000=2.5, fan_half_w_m=8.0),
    },
    "canyon_wall": {
        "L0": dict(width_m=30.0, meander_m=2.0, rough_m=0.5, spur_every_m=0.0, niches_per_100m=0.0,
                   gully_every_m=0.0, blocks_per_100m2=0.0),
        "L1": dict(width_m=22.0, meander_m=4.0, rough_m=0.7, spur_every_m=14.0, spur_len_m=2.5,
                   niches_per_100m=2.0, gully_every_m=40.0, blocks_per_100m2=0.2),
        "L2": dict(width_m=16.0, meander_m=6.0, rough_m=0.9, spur_every_m=10.0, spur_len_m=3.5,
                   niches_per_100m=4.0, gully_every_m=28.0, blocks_per_100m2=0.4),
        "L3": dict(width_m=12.0, meander_m=7.0, rough_m=1.0, spur_every_m=7.0, spur_len_m=4.0,
                   niches_per_100m=6.0, gully_every_m=20.0, blocks_per_100m2=0.6),
        "L4": dict(width_m=9.0, meander_m=8.0, rough_m=1.1, spur_every_m=5.0, spur_len_m=4.5,
                   niches_per_100m=8.0, gully_every_m=14.0, blocks_per_100m2=0.8),
    },
}
PRIOR_OF = {"debris_slope": "lee", "canyon_wall": "wall_foot"}
CLUTTER_PER_100M2 = {"debris_slope": 1.2, "canyon_wall": 0.8}
CLUTTER_KIND_OF = {"debris_slope": ("slab_fragment", "rebar_tangle", "tyre", "road_sign"),
                   "canyon_wall": ("fallen_block", "ghost_net", "debris")}
WATER_BANDS = ["clear", "turbid", "murky", "very_turbid"]
_DOMAIN_CODE = 0


# ----------------------------------------------------------------------------------------------------------
# debris_slope
# ----------------------------------------------------------------------------------------------------------
def gen_debris_slope(rng, n, h, block_density=6.0, fan_len_m=16.0, fan_half_w_m=6.0, fan_spread=0.5,
                     size_max_m=3.2, size_min_m=0.9, p_slab=0.6, n_girders=2, girder_len_m=(8.0, 16.0),
                     girder_w_m=0.8, girder_piece_m=3.0, girder_gap_p=0.3, bank_m=3.0, toe_rough_m=0.6,
                     toe_boulders_per_10m=3.0, pier_footing=True, bg_blocks_per_1000=1.5, lee_m=2.5):
    S = n * h
    X, Y = hc.centres(n, h)
    occ = hc.frame(n)
    # rip-rap bank (north edge) with a rough toe line
    toe = bank_m + hc.smooth_walk(rng, n, 3.0 / h, toe_rough_m)
    occ |= Y < toe[None, :]
    for _ in range(int(rng.poisson(toe_boulders_per_10m * S / 10.0))):
        x = rng.uniform(0, S)
        j = min(n - 1, int(x / h))
        a = rng.uniform(0.5, 1.2)
        hc.stamp_ellipse(occ, h, x, toe[j] + rng.uniform(-0.3, 0.8), a, a * rng.uniform(0.6, 1.0),
                         rng.uniform(0, math.pi))
    x0 = rng.uniform(0.35, 0.65) * S               # bridge / collapse axis (runs north-south)
    debris = np.zeros((n, n), bool)

    def fan_rate(x, y):
        d = np.maximum(y - bank_m, 0.0)
        s = fan_half_w_m + fan_spread * d
        return np.exp(-d / fan_len_m) * np.exp(-0.5 * ((x - x0) / s) ** 2)

    if pier_footing:
        hc.stamp_box(debris, h, x0 + rng.normal(0, 1.0), bank_m + rng.uniform(0.4, 0.55) * (S - bank_m),
                     rng.uniform(5.0, 7.0), rng.uniform(2.0, 3.0), rng.normal(0.0, 0.05))
    if block_density > 0:
        m = int(rng.poisson(block_density * S * S / 100.0))
        xs, ys = rng.uniform(0, S, m), rng.uniform(0, S, m)
        keep = rng.uniform(0, 1, m) < fan_rate(xs, ys)
        for x, y in zip(xs[keep], ys[keep]):
            d = max(y - bank_m, 0.0)
            size = size_min_m + (size_max_m - size_min_m) * math.exp(-d / (2.0 * fan_len_m)) * rng.uniform(0.6, 1.0)
            if rng.uniform() < p_slab:
                hc.stamp_box(debris, h, x, y, size, size * rng.uniform(0.35, 0.7), rng.uniform(0, math.pi))
            else:
                a = 0.5 * size
                hc.stamp_ellipse(debris, h, x, y, a, a * rng.uniform(0.6, 1.0), rng.uniform(0, math.pi))
    reach = min(2.5 * fan_len_m, S - bank_m)
    for _ in range(int(n_girders)):
        L = rng.uniform(*girder_len_m)
        cx, cy = x0 + rng.normal(0, 0.5 * fan_half_w_m), bank_m + rng.uniform(0.1, 0.8) * reach
        ang = 0.5 * math.pi + rng.normal(0, 0.35)
        k = max(1, int(round(L / girder_piece_m)))
        for q in range(k):
            if rng.uniform() < girder_gap_p:
                continue                            # buried / broken-off piece: a gap in the girder line
            t = (q + 0.5) / k - 0.5
            hc.stamp_box(debris, h, cx + t * L * math.cos(ang), cy + t * L * math.sin(ang), L / k, girder_w_m, ang)
    for _ in range(int(rng.poisson(bg_blocks_per_1000 * S * S / 1000.0))):
        a = 0.5 * rng.uniform(size_min_m, size_min_m + 1.0)
        hc.stamp_ellipse(debris, h, rng.uniform(0, S), rng.uniform(bank_m, S), a, a * rng.uniform(0.6, 1.0),
                         rng.uniform(0, math.pi))
    occ |= debris
    free = ~occ
    lee = np.zeros((n, n), bool)                    # current flows +x: lee = up to lee_m east of debris
    for k in range(1, max(1, int(math.ceil(lee_m / h))) + 1):
        lee[:, k:] |= debris[:, :-k]
    lee &= free
    fan = (fan_rate(X, Y) > 0.1) & (block_density > 0)
    region = np.where(fan, 1, 0)
    region = np.where(Y < toe[None, :] + 3.0, 2, region)
    return dict(occ=occ, region=region.astype(np.int8), near=lee, fan=fan)


# ----------------------------------------------------------------------------------------------------------
# canyon_wall
# ----------------------------------------------------------------------------------------------------------
def gen_canyon_wall(rng, n, h, width_m=16.0, meander_m=6.0, meander_wl_m=(24.0, 48.0), rough_m=0.9,
                    spur_every_m=10.0, spur_len_m=3.5, spur_base_m=3.0, niches_per_100m=4.0, niche_r_m=(1.0, 2.2),
                    gully_every_m=28.0, gully_w_m=3.0, gully_len_m=(6.0, 14.0), blocks_per_100m2=0.4,
                    block_m=(0.8, 2.0)):
    S = n * h
    X, Y = hc.centres(n, h)
    x = (np.arange(n) + 0.5) * h
    a1 = meander_m * rng.uniform(0.5, 0.8)
    a2 = meander_m - a1
    yc = (0.5 * S + a1 * np.sin(2 * math.pi * x / rng.uniform(*meander_wl_m) + rng.uniform(0, 2 * math.pi))
          + a2 * np.sin(2 * math.pi * x / rng.uniform(*meander_wl_m) + rng.uniform(0, 2 * math.pi)))
    half = 0.5 * width_m
    yc = np.clip(yc, half + 1.5 * h, S - half - 1.5 * h) if S > width_m + 3 * h else np.full(n, 0.5 * S)
    wn = np.maximum(half + hc.smooth_walk(rng, n, 2.0 / h, rough_m), 1.5)     # north wall offset
    ws = np.maximum(half + hc.smooth_walk(rng, n, 2.0 / h, rough_m), 1.5)     # south wall offset
    channel = (Y > (yc - wn)[None, :]) & (Y < (yc + ws)[None, :])
    rock = ~channel
    side = np.zeros((n, n), bool)                   # niches + gullies (region 2)

    def wall_point(xq, sgn):
        j = min(n - 1, max(0, int(xq / h)))
        return (yc[j] - wn[j]) if sgn < 0 else (yc[j] + ws[j])

    for sgn in (-1, 1):                             # -1 north wall (smaller y), +1 south wall
        if spur_every_m > 0:
            xq = rng.uniform(0, spur_every_m)
            while xq < S:
                L = min(spur_len_m * rng.uniform(0.5, 1.0), 0.35 * width_m)
                b = spur_base_m * rng.uniform(0.7, 1.3)
                yw = wall_point(xq, sgn)
                apex = (xq + rng.uniform(-1.0, 1.0), yw - sgn * L)
                hc.stamp_convex(rock, h, [(xq - b / 2, yw + sgn * 1.0), (xq + b / 2, yw + sgn * 1.0), apex])
                xq += spur_every_m * rng.uniform(0.6, 1.4)
        for _ in range(int(rng.poisson(niches_per_100m * S / 100.0))):
            xq = rng.uniform(0, S)
            r = rng.uniform(*niche_r_m)
            cy = wall_point(xq, sgn) + sgn * 0.6 * r
            m = np.zeros((n, n), bool)
            hc.stamp_ellipse(m, h, xq, cy, r * rng.uniform(1.0, 1.6), r, 0.0)
            side |= m & rock
        if gully_every_m > 0:
            xq = rng.uniform(0.3, 1.0) * gully_every_m
            while xq < S:
                L = rng.uniform(*gully_len_m)
                ang = sgn * 0.5 * math.pi + rng.uniform(-0.5, 0.5)
                y0 = wall_point(xq, sgn)
                m = np.zeros((n, n), bool)
                w = gully_w_m * rng.uniform(0.8, 1.2)
                hc.stamp_box(m, h, xq + 0.5 * L * math.cos(ang), y0 + 0.5 * L * math.sin(ang), L + 1.0, w, ang)
                hc.stamp_ellipse(m, h, xq + L * math.cos(ang), y0 + L * math.sin(ang), 0.5 * w, 0.5 * w, 0.0)
                side |= m & rock
                xq += gully_every_m * rng.uniform(0.7, 1.3)
    rock &= ~side
    occ = rock | hc.frame(n)
    free = ~occ
    if blocks_per_100m2 > 0 and free.any():
        foot = hc.near(occ, free, 3.0, h)
        cand = np.flatnonzero(foot.ravel())
        m = int(rng.poisson(blocks_per_100m2 * free.sum() * h * h / 100.0))
        if cand.size and m:
            for c in rng.choice(cand, size=min(m, cand.size), replace=False):
                i, j = divmod(int(c), n)
                a = 0.5 * rng.uniform(*block_m)
                hc.stamp_ellipse(occ, h, (j + 0.5) * h, (i + 0.5) * h, a, a * rng.uniform(0.6, 1.0),
                                 rng.uniform(0, math.pi))
    region = np.where(side, 2, np.where(channel, 1, 0)).astype(np.int8)
    return dict(occ=occ, region=region, near=side)


WATER_HELDOUT_GENERATORS = {"debris_slope": gen_debris_slope, "canyon_wall": gen_canyon_wall}


# ----------------------------------------------------------------------------------------------------------
# scene assembly
# ----------------------------------------------------------------------------------------------------------
def make_water_scene(gen: str, seed: int, size_m: float | None = 40.0, h: float | None = 1.0, n_targets: int = 2,
                     clutter_density: float | None = None, prior: str | None = None, target_class: str = "dark",
                     occlusion_r: float = 10.0, min_start_dist_m: float | None = None, n_start: int = 8,
                     r_max: float | None = None, level: str | None = None, domain=None, index: bool = True, **kw):
    """Seeded held-out water scene. gen: WATER_HELDOUT_FAMILIES; level: 'L0'..'L4' (explicit kw override the
    preset); size_m 40 / 80 (default 40), h 0.5-1 m (default 1). clutter_density per 100 m^2 of free area (default
    CLUTTER_PER_100M2); prior: PRIOR_OF[gen] or 'uniform'. domain: accepted for registry compatibility (unused).
    index=False skips the O(cells^2) LOS table / occlusion index (scene.occlusion_index = nan)."""
    if gen not in WATER_HELDOUT_GENERATORS:
        raise KeyError(f"unknown held-out water family {gen!r}; known: {list(WATER_HELDOUT_FAMILIES)}")
    gkw = dict(WATER_HELDOUT_LEVELS[gen][level]) if level is not None else {}
    gkw.update(kw)
    size_m = float(size_m or 40.0)
    h = float(h or 1.0)
    n = int(round(size_m / h))
    rng = hc.rng_for(seed, _DOMAIN_CODE, WATER_HELDOUT_FAMILIES.index(gen))
    out = WATER_HELDOUT_GENERATORS[gen](rng, n, h, **gkw)
    occ, kept = hc.keep_connected_free(out["occ"])
    free = ~occ
    region = np.where(occ, 0, out["region"]).astype(np.int8)
    prior = prior or PRIOR_OF[gen]
    if prior == "uniform":
        w = free.astype(float)
    elif prior == "lee":
        w = free * (1.0 + 3.0 * (out["near"] & free) + 1.0 * (out["fan"] & free))
    elif prior == "wall_foot":
        w = free * (1.0 + 2.0 * hc.near(occ, free, 2.0, h) + 4.0 * (out["near"] & free))
    else:
        raise KeyError(prior)
    w = w / w.sum()
    cd = CLUTTER_PER_100M2[gen] if clutter_density is None else float(clutter_density)
    m = int(round(cd * free.sum() * h * h / 100.0))
    bias = 0.3 + (out["near"] & free) + (region == 1) * (gen == "debris_slope")
    start, targets, clutter, _ = hc.contacts(rng, occ, w, h, size_m, n_targets, min_start_dist_m, n_start,
                                             [(m, bias)])
    kinds = CLUTTER_KIND_OF[gen]
    ckind = [kinds[int(q)] for q in rng.integers(0, len(kinds), size=len(clutter))]
    params = dict(gkw, size_m=size_m, h=h, n_targets=n_targets, clutter_density=cd, prior=prior, level=level)
    sc = hc.make_scene_obj(occ, w, targets, clutter, start, h, gen, params, seed, target_class, occlusion_r, r_max,
                           index)
    tau = np.where(occ, 0.0, 1.0)
    sc.transmission = tau
    sc.canopy_tau = tau
    sc.region = region
    sc.clutter_kind = ckind
    sc.family = gen
    sc.level = level
    sc.kept_frac = kept
    sc.domain = "water"
    sc.recommended_bands = WATER_BANDS
    return sc


WATER_GENERATORS = WATER_HELDOUT_GENERATORS       # registry name lookup
__all__ = ["WATER_HELDOUT_FAMILIES", "WATER_HELDOUT_GENERATORS", "WATER_HELDOUT_LEVELS", "WATER_HELDOUT_KNOB",
           "PRIOR_OF", "CLUTTER_PER_100M2", "make_water_scene"]
