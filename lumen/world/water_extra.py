"""Held-out murky-water scene families (GEN-WATERENV, owner D0053): new generators never used in tuning.

    sc = make_water_scene("harbour_berths", seed, size_m=80.0, h=1.0, **WATER_LEVELS_KW["harbour_berths"]["L2"])
    sc = make_water_scene("kelp_forest", seed, level="L3")             # 40 m / 1 m default

Returns the standard `lumen.world.scene.Scene` (occ, prior, targets, clutter, start, grid, occlusion index at
`occlusion_r`), so Env / planners run unchanged. Families (all distinct from the tuned scene.py / air.py
generators; parameters in metres, so 40 m and 80 m maps keep the same density and structure scale):

- harbour_berths: quay wall, pier rows carried on PILINGS (pier decks are above water: only the piles, plus optional
  cross-bracing, occlude), moored hulls along the berths (long thin occluders, berth_fill = fraction of berths taken),
  swinging moorings in the outer basin. Knob: pier_spacing_m (24 -> 14) + berth_fill (0 -> 1) + piling_step_m.
- flooded_structure: a sunken building / hull interior. Outer shell (footprint_frac of the map, open-water margin
  outside, n_entries openings), BSP-partitioned rooms (room_m), one door per partition wall (door_m), breached wall
  segments (p_breach), furniture boxes per room. Knob: room_m (14 -> 3.5) + footprint_frac + furniture.
- rock_cave: flooded cave / cenote system. Solid rock with carved chambers (n_chambers / chamber_r_m) joined by
  tunnels along a spanning tree plus loops (tunnel_w_m), walls roughened by a cellular automaton (rough), pillars /
  breakdown blocks inside chambers (pillar_frac). Knob: openness (chamber_r_m up, tunnel_w_m up) vs pillar_frac.
- kelp_forest: rocky reef with kelp patches. PARTIAL occlusion via `scene.transmission` (= `scene.canopy_tau`):
  per-cell transmission tau = exp(-k_kelp * density * h) (horizontal transmission across one cell of kelp; also the
  visible fraction of a target inside that cell). Boulders are the only binary occluders (tau_occ = 0 by default;
  tau_occ > 0 adds a binary proxy for the densest kelp). Env(vis_frac='auto') honours `canopy_tau` in its 2-D mode
  as the TARGET-cell visible fraction (camera pixels and sonar P_d); kelp BETWEEN viewer and target is not
  attenuated by Env (see `path_visibility` / mode 'path' of the indices below for the physical model).
  Knob: kelp_cover (0 -> 0.8) + k_kelp (dense-kelp extinction, 1/m).

Extra per-scene attributes (Env reads only `canopy_tau`/`transmission`): `transmission`, `canopy_tau` (all
families; 1 except kelp), `region` (int map: 0 open water / outside, 1 room / chamber / kelp, 2 corridor / tunnel /
berth band), `clutter_kind` (str per clutter object), `family`, `level`, `recommended_bands`.

Target priors (PRIOR_DEFAULT): harbour 'berth' (x4 within 3 m of quay / piles / hulls: things fall off berths),
flooded 'interior' (x4 inside the shell, rooms x1 vs corridors x0.5 inside), cave 'cave' (x2 next to rock: divers
and objects end up against walls / in breakdown), kelp 'kelp' (x (1 + 3 (1 - tau)): entanglement in kelp).
'uniform' is always accepted. Clutter (false-alarm objects; every object can be flagged mine-like by Env's sonar
persistent_clutter): harbour tyres / drums / debris biased to piles and quay; flooded furniture / machinery inside;
cave breakdown boulders at walls; kelp reef rocks biased into kelp. Default density CLUTTER_DEFAULT per 100 m^2.

Indices / LOS law helpers (numba ray march, 4 samples per cell, conservative: any sample in an occupied cell
blocks): `sensor_occlusion_index(scene, r, mode)` (prior-weighted fraction of free cells within r from which a
target cell is hidden; mode 'binary' (matches t11 local_hiddenness_index), 'path' (1 - visibility with kelp
optical depth along the ray), 'env' (1 - LOS x tau[target]: what Env sees)), `los_curve` + `fit_los_law` (T12b
P_los(r) = exp(-c min(r/1.5, 1) - mu r), `t12b.los_prob`). Measured spans: docs/experiments/GEN-WATERENV/.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np
from scipy import ndimage

from .grid import Grid
from .scene import Scene, _largest_component, occlusion_index

WATER_EXTRA_FAMILIES = ("harbour_berths", "flooded_structure", "rock_cave", "kelp_forest")
WATER_OCCLUSION_KNOB = {
    "harbour_berths": "pier_spacing_m (24 -> 14) + berth_fill (0 -> 1) + piling_step_m (6 -> 2.5) + bracing",
    "flooded_structure": "room_m (14 -> 3.5, smaller = more walls) + footprint_frac (.45 -> .9) + furniture",
    "rock_cave": "chamber_r_m / tunnel_w_m (large = open) + n_chambers + pillar_frac (0 -> .12)",
    "kelp_forest": "kelp_cover (0 -> .8) + k_kelp (1/m, dense-kelp extinction) [partial] + boulder_frac [binary]",
}
# documented low -> high occlusion presets (generator kwargs); L0 is the least occluded level of each family
WATER_LEVELS_KW = {
    "harbour_berths": {
        "L0": dict(pier_spacing_m=24.0, piling_step_m=6.0, berth_fill=0.0, mooring_density=0.0, bracing=0.0),
        "L1": dict(pier_spacing_m=20.0, piling_step_m=4.0, berth_fill=0.3, mooring_density=1.0, bracing=0.0),
        "L2": dict(pier_spacing_m=17.0, piling_step_m=3.0, berth_fill=0.6, mooring_density=2.0, bracing=0.2),
        "L3": dict(pier_spacing_m=15.0, piling_step_m=3.0, berth_fill=0.85, mooring_density=3.0, bracing=0.3),
        "L4": dict(pier_spacing_m=14.0, piling_step_m=2.5, berth_fill=1.0, mooring_density=5.0, bracing=0.4),
    },
    "flooded_structure": {
        "L0": dict(footprint_frac=0.45, room_m=14.0, door_m=4.0, p_breach=0.5, furniture=0, n_entries=4),
        "L1": dict(footprint_frac=0.6, room_m=10.0, door_m=3.0, p_breach=0.3, furniture=1, n_entries=3),
        "L2": dict(footprint_frac=0.75, room_m=7.0, door_m=2.0, p_breach=0.15, furniture=1, n_entries=3),
        "L3": dict(footprint_frac=0.85, room_m=5.0, door_m=1.5, p_breach=0.08, furniture=2, n_entries=2),
        "L4": dict(footprint_frac=0.9, room_m=3.5, door_m=1.0, p_breach=0.0, furniture=2, n_entries=2),
    },
    "rock_cave": {
        "L0": dict(chamber_area_frac=0.55, chamber_r_m=(8.0, 14.0), tunnel_w_m=6.0, pillar_frac=0.0, rough=0.25),
        "L1": dict(chamber_area_frac=0.45, chamber_r_m=(6.0, 10.0), tunnel_w_m=4.0, pillar_frac=0.02, rough=0.35),
        "L2": dict(chamber_area_frac=0.35, chamber_r_m=(4.0, 8.0), tunnel_w_m=3.0, pillar_frac=0.05, rough=0.4),
        "L3": dict(chamber_area_frac=0.3, chamber_r_m=(3.0, 6.0), tunnel_w_m=2.0, pillar_frac=0.08, rough=0.45),
        "L4": dict(chamber_area_frac=0.25, chamber_r_m=(2.5, 4.5), tunnel_w_m=2.0, pillar_frac=0.12, rough=0.5),
    },
    "kelp_forest": {
        "L0": dict(kelp_cover=0.0, k_kelp=0.6, boulder_frac=0.02),
        "L1": dict(kelp_cover=0.2, k_kelp=0.6, boulder_frac=0.03),
        "L2": dict(kelp_cover=0.4, k_kelp=0.8, boulder_frac=0.04),
        "L3": dict(kelp_cover=0.6, k_kelp=1.0, boulder_frac=0.05),
        "L4": dict(kelp_cover=0.8, k_kelp=1.2, boulder_frac=0.06),
    },
}
PRIOR_DEFAULT = {"harbour_berths": "berth", "flooded_structure": "interior", "rock_cave": "cave",
                 "kelp_forest": "kelp"}
CLUTTER_DEFAULT = {"harbour_berths": 1.5, "flooded_structure": 1.0, "rock_cave": 1.0, "kelp_forest": 1.0}
CLUTTER_KINDS = {"harbour_berths": ("tyre", "drum", "debris"), "flooded_structure": ("cabinet", "machinery", "debris"),
                 "rock_cave": ("breakdown_boulder", "debris"), "kelp_forest": ("reef_rock", "debris")}
RECOMMENDED_BANDS = ["clear", "turbid", "murky", "very_turbid"]


def _border(n):
    occ = np.zeros((n, n), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    return occ


def _c(m, h, lo=1):
    return max(lo, int(round(m / h)))


def _xy(n, h):
    yy, xx = np.mgrid[0:n, 0:n]
    return (xx + 0.5) * h, (yy + 0.5) * h


def _hull(X, Y, cx, cy, L, B, ang):
    """Moored hull footprint: rectangle with a pointed bow (last 25 % of length tapers to a point)."""
    u = (X - cx) * math.cos(ang) + (Y - cy) * math.sin(ang)
    v = -(X - cx) * math.sin(ang) + (Y - cy) * math.cos(ang)
    half = np.where(u > 0.25 * L, (B / 2) * np.clip((L / 2 - u) / (0.25 * L), 0, 1), B / 2)
    return (np.abs(u) <= L / 2) & (np.abs(v) <= half)


# ----------------------------------------------------------------------------------------------------------
# generators: return dict(occ=..., region=..., tau=..., near=... (clutter bias weight map))
# ----------------------------------------------------------------------------------------------------------
def gen_harbour_berths(rng, n, h, pier_spacing_m=13.0, pier_len_frac=(0.45, 0.7), pier_w_m=4.0, piling_step_m=3.0,
                       piling_m=0.6, berth_fill=0.6, hull_len_m=(6.0, 14.0), hull_beam_m=(2.0, 4.0),
                       mooring_density=1.0, bracing=0.3, quay_m=2.0, n_debris_per_1000=2.0, fairway_m=3.0):
    """Marina / commercial harbour seen underwater. Quay along the north edge; piers run south from it every
    pier_spacing_m, each carried on two rows of piles (piling_step_m apart along the pier, pier_w_m apart across;
    a pile is max(piling_m, h) wide); `bracing` = fraction of pile bays closed by underwater cross-bracing (short
    walls between the two rows). Berths on both sides of every pier, slots one hull length long; each slot holds a
    moored hull with probability berth_fill (parallel to the pier, 0.6 m off the piles). Swinging moorings:
    mooring_density hulls per 1000 m^2 in the outer basin (south of the pier heads), random heading. A fairway of
    >= fairway_m stays open between the hulls of neighbouring piers (beam capped; berth skipped if the cap is below
    the smallest beam), so every berth stays reachable."""
    occ = _border(n)
    W = n * h
    X, Y = _xy(n, h)
    region = np.zeros((n, n), np.int8)
    qc = _c(quay_m, h)
    occ[:qc + 1, :] = True
    pw = max(piling_m, h)
    xs = np.arange(pier_spacing_m * 0.6, W - 3.0, pier_spacing_m)
    pier_end = []
    for x in xs:
        x = float(x + rng.uniform(-0.1, 0.1) * pier_spacing_m)
        L = rng.uniform(*pier_len_frac) * W
        pier_end.append(L)
        ys = np.arange(quay_m + piling_step_m / 2, L, piling_step_m)
        for side in (-1, 1):
            px = x + side * pier_w_m / 2
            for y in ys:
                occ |= (np.abs(X - px) <= pw / 2) & (np.abs(Y - y) <= pw / 2)
        for y0, y1 in zip(ys[:-1], ys[1:]):
            if rng.random() < bracing:
                yb = rng.choice([y0, y1])
                occ |= (np.abs(X - x) <= pier_w_m / 2) & (np.abs(Y - yb) <= h * 0.5)
        # berth band (region 2) and berths along both sides
        region[(np.abs(X - x) <= pier_w_m / 2 + 5.0) & (Y <= L)] = 2
        beam_cap = (pier_spacing_m - pier_w_m - pw - fairway_m) / 2.0 - 0.6
        for side in (-1, 1):
            y = quay_m + 1.0
            while True:
                hl = rng.uniform(*hull_len_m)
                if y + hl > L:
                    break
                hb = min(rng.uniform(*hull_beam_m), beam_cap)
                if rng.random() < berth_fill and hb >= hull_beam_m[0] - 1e-9:
                    cx = x + side * (pier_w_m / 2 + pw / 2 + 0.6 + hb / 2)
                    ang = math.pi / 2 if rng.random() < 0.5 else -math.pi / 2
                    occ |= _hull(X, Y, cx, y + hl / 2, hl, hb, ang)
                y += hl + rng.uniform(0.5, 2.0)
    # outer basin moorings
    y_basin = (max(pier_end) if pier_end else quay_m) + 3.0
    area = max(0.0, (W - y_basin) * W)
    for _ in range(int(rng.poisson(mooring_density * area / 1000.0))):
        hl, hb = rng.uniform(*hull_len_m), rng.uniform(*hull_beam_m)
        occ |= _hull(X, Y, rng.uniform(4, W - 4), rng.uniform(y_basin + 2, W - 4), hl, hb, rng.uniform(0, 2 * math.pi))
    for _ in range(int(rng.poisson(n_debris_per_1000 * W * W / 1000.0))):   # small sunk debris blocks
        i, j = int(rng.integers(qc + 2, n - 2)), int(rng.integers(1, n - 2))
        occ[i, j] = True
    occ[n - _c(4.0, h) - 1:, :_c(4.0, h) + 1] = False                    # slipway / launch at the SW corner
    occ |= _border(n)
    near = ndimage.binary_dilation(occ, structure=np.ones((3, 3)), iterations=_c(3.0, h)) & ~occ
    return dict(occ=occ, region=region, near=near)


def _bsp(rng, box, room_c, out):
    i0, i1, j0, j1 = box
    hgt, wid = i1 - i0, j1 - j0
    can_i, can_j = hgt >= 2 * room_c + 1, wid >= 2 * room_c + 1
    if not (can_i or can_j):
        out.append(("room", box))
        return
    split_i = can_i and (not can_j or (hgt > wid) or (hgt == wid and rng.random() < 0.5))
    if split_i:
        k = int(rng.integers(i0 + room_c, i1 - room_c))
        out.append(("wall_i", (k, j0, j1)))
        _bsp(rng, (i0, k, j0, j1), room_c, out)
        _bsp(rng, (k + 1, i1, j0, j1), room_c, out)
    else:
        k = int(rng.integers(j0 + room_c, j1 - room_c))
        out.append(("wall_j", (k, i0, i1)))
        _bsp(rng, (i0, i1, j0, k), room_c, out)
        _bsp(rng, (i0, i1, k + 1, j1), room_c, out)


def _cut(occ, horiz, k, a, b, g, rng):
    """Open a gap of g cells in the wall line k (row if horiz else column) within [a, b), preferring positions where
    the cells on both sides of the gap are free (a perpendicular wall abutting a 1-cell door would block it)."""
    n0, n1 = occ.shape
    g = max(1, min(g, b - a))
    cand = []
    for d in range(a, max(a + 1, b - g + 1)):
        if horiz:
            ok = 0 < k < n0 - 1 and not occ[k - 1, d:d + g].any() and not occ[k + 1, d:d + g].any()
        else:
            ok = 0 < k < n1 - 1 and not occ[d:d + g, k - 1].any() and not occ[d:d + g, k + 1].any()
        if ok:
            cand.append(d)
    d0 = int(rng.choice(cand)) if cand else int(rng.integers(a, max(a + 1, b - g + 1)))
    if horiz:
        occ[k, d0:d0 + g] = False
    else:
        occ[d0:d0 + g, k] = False


def gen_flooded_structure(rng, n, h, footprint_frac=0.75, room_m=7.0, door_m=2.0, p_breach=0.15, furniture=1,
                          furniture_m=(0.8, 2.0), n_entries=3, entry_m=2.5, corridor_p=0.5, margin_m=3.0):
    """Sunken building / ship interior. A rectangular shell (side sqrt(footprint_frac) x map, centred towards the NE
    so the SW start is in open water; >= margin_m of water all round) is BSP-split into rooms of side >= room_m;
    every partition wall gets one door (door_m; the tree of splits keeps every room reachable) and with p_breach
    a second, collapsed gap of 1-3 x door_m. With corridor_p the first split of each axis is a corridor (2 x door_m
    wide hallway instead of a single wall). n_entries openings (entry_m) in the shell, one always on the S or W wall
    facing the start. `furniture` boxes per room, kept off the walls."""
    occ = np.zeros((n, n), dtype=bool)
    region = np.zeros((n, n), np.int8)
    side = math.sqrt(footprint_frac) * n * h
    side = min(side, n * h - 2 * margin_m)
    s = _c(side, h, 6)
    m = _c(margin_m, h)
    i0 = max(m, min(n - m - s, int(rng.integers(m, max(m + 1, n - m - s + 1)))))
    j0 = max(m, min(n - m - s, int(rng.integers(m, max(m + 1, n - m - s + 1)))))
    i1, j1 = i0 + s, j0 + s
    occ[i0, j0:j1 + 1] = occ[i1, j0:j1 + 1] = True
    occ[i0:i1 + 1, j0] = occ[i0:i1 + 1, j1] = True
    region[i0 + 1:i1, j0 + 1:j1] = 1
    rc, dc = _c(room_m, h, 2), _c(door_m, h)
    parts = []
    if rng.random() < corridor_p and s > 4 * rc:
        # central hallway along the longer axis (2 door widths), rooms on both sides
        cw = max(2, 2 * dc)
        k = int(rng.integers(i0 + rc, i1 - rc - cw))
        occ[k, j0:j1 + 1] = True
        occ[k + cw + 1, j0:j1 + 1] = True
        region[k + 1:k + cw + 1, j0 + 1:j1] = 2
        corr_walls = [(a, max(1, (j1 - j0) // (2 * rc))) for a in (k, k + cw + 1)]
        _bsp(rng, (i0 + 1, k, j0 + 1, j1), rc, parts)
        _bsp(rng, (k + cw + 2, i1, j0 + 1, j1), rc, parts)
    else:
        corr_walls = []
        _bsp(rng, (i0 + 1, i1, j0 + 1, j1), rc, parts)
    for kind, spec in parts:
        if kind == "room":
            continue
        k, a, b = spec
        if kind == "wall_i":
            occ[k, a:b] = True
        else:
            occ[a:b, k] = True
    for kind, spec in parts:                                  # doors after all walls (BSP nesting)
        if kind == "room":
            continue
        k, a, b = spec
        L = b - a
        gaps = [dc]
        if rng.random() < p_breach:
            gaps.append(min(L - 1, dc * int(rng.integers(1, 4))))
        for g in gaps:
            _cut(occ, kind == "wall_i", k, a, b, g, rng)
    for a, nd in corr_walls:
        for _ in range(nd):
            _cut(occ, True, a, j0 + 1, j1, dc, rng)
    # entries in the shell: one on S or W wall (towards the SW start), rest anywhere
    ec = _c(entry_m, h)
    walls = [("S", i1), ("W", j0), ("N", i0), ("E", j1)]
    first = walls[int(rng.integers(2))]
    chosen = [first] + [walls[int(q)] for q in rng.integers(0, 4, size=max(0, int(n_entries) - 1))]
    for name, k in chosen:
        if name in ("S", "N"):
            _cut(occ, True, k, j0 + 1, j1, ec, rng)
        else:
            _cut(occ, False, k, i0 + 1, i1, ec, rng)
    for kind, (a, b, c, d) in [p for p in parts if p[0] == "room"]:
        for _ in range(int(furniture)):
            s1, s2 = _c(rng.uniform(*furniture_m), h), _c(rng.uniform(*furniture_m), h)
            if b - a - 2 <= s1 + 1 or d - c - 2 <= s2 + 1:
                continue
            ii = int(rng.integers(a + 1, b - 1 - s1))
            jj = int(rng.integers(c + 1, d - 1 - s2))
            occ[ii:ii + s1, jj:jj + s2] = True
    occ |= _border(n)
    near = (region > 0) & ~occ
    return dict(occ=occ, region=np.where(occ, 0, region).astype(np.int8), near=near)


def gen_rock_cave(rng, n, h, chamber_area_frac=0.35, chamber_r_m=(4.0, 8.0), tunnel_w_m=3.0, extra_loops=0.3,
                  pillar_frac=0.05, pillar_m=(0.5, 2.0), rough=0.4, ca_iters=3):
    """Flooded cave system. Start from solid rock; carve circular chambers (radius chamber_r_m, until
    chamber_area_frac of the map is chamber; the first one at the SW entrance), join them by tunnels of width
    tunnel_w_m along a Euclidean minimum spanning tree plus extra_loops x n extra edges (wobbly polyline tunnels),
    then roughen walls: rock cells within 1.5 cells of the free space are flipped free with probability rough and
    free cells next to rock become rock with probability rough / 2, followed by ca_iters 4-5 cellular-automaton
    smoothing passes restricted to that band (carved cores never close). pillar_frac of chamber area becomes
    pillars / breakdown blocks (ellipses pillar_m)."""
    occ = np.ones((n, n), dtype=bool)
    W = n * h
    X, Y = _xy(n, h)
    region = np.zeros((n, n), np.int8)
    cent = [(4.0 + chamber_r_m[0] * 0.5, W - 4.0 - chamber_r_m[0] * 0.5, chamber_r_m[0] * 1.0)]
    cham = np.zeros((n, n), bool)
    tries = 0
    while tries < 500:
        tries += 1
        x, y, r = cent[-1]
        cham |= (X - x) ** 2 + (Y - y) ** 2 <= r * r
        if cham.mean() >= chamber_area_frac:
            break
        r = rng.uniform(*chamber_r_m)
        x, y = rng.uniform(r + 1, W - r - 1), rng.uniform(r + 1, W - r - 1)
        d = [math.hypot(x - a, y - b) - (r + c) for a, b, c in cent]
        if min(d) < 1.0 and tries < 400:
            continue
        cent.append((x, y, r))
    k = len(cent)
    P = np.array([(a, b) for a, b, _ in cent])
    # Prim MST
    inT = [0]
    edges = []
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    while len(inT) < k:
        best = None
        for a in inT:
            for b in range(k):
                if b in inT:
                    continue
                if best is None or D[a, b] < best[0]:
                    best = (D[a, b], a, b)
        edges.append(best[1:])
        inT.append(best[2])
    for _ in range(int(round(extra_loops * k))):
        a, b = rng.integers(k, size=2)
        if a != b:
            edges.append((int(a), int(b)))
    tun = np.zeros((n, n), bool)
    for a, b in edges:
        (xa, ya), (xb, yb) = P[a], P[b]
        nseg = max(2, int(D[a, b] / 6.0))
        pts = [(xa, ya)]
        for t in np.linspace(0, 1, nseg + 1)[1:-1]:
            pts.append((xa + t * (xb - xa) + rng.normal(0, 1.5), ya + t * (yb - ya) + rng.normal(0, 1.5)))
        pts.append((xb, yb))
        w = tunnel_w_m * rng.uniform(0.8, 1.2)
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            dx, dy = x1 - x0, y1 - y0
            L2 = dx * dx + dy * dy + 1e-12
            t = np.clip(((X - x0) * dx + (Y - y0) * dy) / L2, 0, 1)
            tun |= (X - x0 - t * dx) ** 2 + (Y - y0 - t * dy) ** 2 <= (w / 2) ** 2
    free = cham | tun
    core = ndimage.binary_erosion(free, iterations=1)
    band = ndimage.binary_dilation(free, iterations=2) & ~core
    flip_free = band & ~free & (rng.random((n, n)) < rough)
    flip_rock = band & free & (rng.random((n, n)) < rough / 2)
    free = (free | flip_free) & ~flip_rock
    kk = np.ones((3, 3), int)
    for _ in range(int(ca_iters)):
        nbr = ndimage.convolve((~free).astype(int), kk, mode="constant", cval=1)
        rock = np.where(band, nbr >= 5, ~free)
        free = ~rock
    free |= core
    occ = ~free
    region[cham & free] = 1
    region[tun & ~cham & free] = 2
    # pillars inside chambers
    ca = (cham & free).sum() * h * h
    target = pillar_frac * ca
    got, tries = 0.0, 0
    while got < target and tries < 2000:
        tries += 1
        A, B = rng.uniform(*pillar_m), rng.uniform(*pillar_m)
        ii, jj = np.nonzero(cham & ~occ)
        if ii.size == 0:
            break
        q = int(rng.integers(ii.size))
        cx, cy, ang = (jj[q] + 0.5) * h, (ii[q] + 0.5) * h, rng.uniform(0, math.pi)
        u = (X - cx) * math.cos(ang) + (Y - cy) * math.sin(ang)
        v = -(X - cx) * math.sin(ang) + (Y - cy) * math.cos(ang)
        blob = ((u / max(A / 2, h / 2)) ** 2 + (v / max(B / 2, h / 2)) ** 2 <= 1.0) & ~occ
        occ |= blob
        got += blob.sum() * h * h
    x, y, r = cent[0]
    occ[(X - x) ** 2 + (Y - y) ** 2 <= (0.6 * r) ** 2] = False        # entrance pool stays clear
    occ[n - _c(3.0, h) - 1:, :_c(3.0, h) + 1] = False
    occ |= _border(n)
    near = ndimage.binary_dilation(occ, iterations=1) & ~occ
    return dict(occ=occ, region=np.where(occ, 0, region).astype(np.int8), near=near)


def gen_kelp_forest(rng, n, h, kelp_cover=0.4, k_kelp=0.8, patch_m=6.0, density_floor=0.35, boulder_frac=0.04,
                    boulder_m=(0.8, 2.5), tau_occ=0.0, start_clear_m=6.0):
    """Rocky reef with kelp. Kelp patches: a Gaussian random field (correlation ~patch_m) thresholded at its
    (1 - kelp_cover) quantile; inside a patch the stipe density rises from density_floor at the edge to 1 in the
    core. Per-cell horizontal transmission tau = exp(-k_kelp * density * h) (k_kelp ~ 0.4-1.2 /m for dense
    Macrocystis / Laminaria canopy at mid-water, ASSUMPTION; diver reports of 2-5 m sight lines inside dense kelp
    in clear water). Boulders (binary occluders, area fraction boulder_frac, ellipses boulder_m) are 3 x more likely
    inside kelp (kelp holdfasts need rock). tau_occ > 0: cells with tau < tau_occ become binary occluders."""
    occ = _border(n)
    X, Y = _xy(n, h)
    tau = np.ones((n, n))
    region = np.zeros((n, n), np.int8)
    if kelp_cover > 0:
        g = ndimage.gaussian_filter(rng.normal(size=(n, n)), sigma=max(1.0, patch_m / h / 2), mode="wrap")
        thr = np.quantile(g, 1.0 - kelp_cover)
        mask = g > thr
        if mask.any():
            z = (g - thr) / max(g[mask].max() - thr, 1e-9)
            dens = np.where(mask, density_floor + (1 - density_floor) * np.sqrt(np.clip(z, 0, 1)), 0.0)
            tau = np.exp(-k_kelp * dens * h)
            region[mask] = 1
    target = boulder_frac * n * n * h * h
    got, tries = 0.0, 0
    wk = np.where(region == 1, 3.0, 1.0).ravel()
    wk /= wk.sum()
    while got < target and tries < 3000:
        tries += 1
        q = int(rng.choice(n * n, p=wk))
        cy, cx = (q // n + 0.5) * h, (q % n + 0.5) * h
        A, B, ang = rng.uniform(*boulder_m), rng.uniform(*boulder_m), rng.uniform(0, math.pi)
        u = (X - cx) * math.cos(ang) + (Y - cy) * math.sin(ang)
        v = -(X - cx) * math.sin(ang) + (Y - cy) * math.cos(ang)
        blob = ((u / max(A / 2, h / 2)) ** 2 + (v / max(B / 2, h / 2)) ** 2 <= 1.0) & ~occ
        occ |= blob
        got += blob.sum() * h * h
    if tau_occ > 0:
        occ |= tau < tau_occ
    sc = _c(start_clear_m, h)
    occ[n - sc - 1:, :sc + 1] = False                                   # sand patch at the SW start
    tau[n - sc - 1:, :sc + 1] = 1.0
    region[n - sc - 1:, :sc + 1] = 0
    occ |= _border(n)
    near = (region == 1) & ~occ
    return dict(occ=occ, region=np.where(occ, 0, region).astype(np.int8), tau=tau, near=near)


WATER_EXTRA_GENERATORS = {"harbour_berths": gen_harbour_berths, "flooded_structure": gen_flooded_structure,
                          "rock_cave": gen_rock_cave, "kelp_forest": gen_kelp_forest}


# ----------------------------------------------------------------------------------------------------------
# scene assembly
# ----------------------------------------------------------------------------------------------------------
def _place(rng, cand_flat, weights, m):
    if m <= 0 or cand_flat.size == 0:
        return np.zeros(0, dtype=np.int64)
    w = weights[cand_flat].astype(float)
    w = w / w.sum() if w.sum() > 0 else None
    return rng.choice(cand_flat, size=min(m, cand_flat.size), replace=False, p=w).astype(np.int64)


def make_water_scene(gen: str, seed: int, size_m: float = 40.0, h: float = 1.0, n_targets: int = 2,
                     clutter_density: float | None = None, prior: str | None = None, target_class: str = "dark",
                     occlusion_r: float = 10.0, min_start_dist_m: float | None = None, n_start: int = 8,
                     r_max: float | None = None, level: str | None = None, **kw) -> Scene:
    """Build a seeded held-out water scene (same Scene type as make_scene).

    gen: one of WATER_EXTRA_FAMILIES. level: preset name of WATER_LEVELS_KW[gen] ('L0' .. 'L4'); explicit kw
    override the preset. size_m 40 or 80 (any >= 20 works; generator parameters are metric), h 0.5-1 m.
    clutter_density: false-alarm objects per 100 m^2 free area (default CLUTTER_DEFAULT). prior: PRIOR_DEFAULT[gen]
    or 'uniform'. Targets are drawn from the prior >= min_start_dist_m (default 0.15 x size_m) from the start.
    r_max: LOS table radius (default whole map; pass 52 m for maps > 80 m)."""
    if gen not in WATER_EXTRA_GENERATORS:
        raise KeyError(f"unknown water family {gen!r}; known: {list(WATER_EXTRA_FAMILIES)}")
    gkw = dict(WATER_LEVELS_KW[gen][level]) if level is not None else {}
    gkw.update(kw)
    size_m, h = float(size_m), float(h)
    n = int(round(size_m / h))
    rng = np.random.default_rng([int(seed), 0x3A7E, WATER_EXTRA_FAMILIES.index(gen)])
    out = WATER_EXTRA_GENERATORS[gen](rng, n, h, **gkw)
    occ = _largest_component(out["occ"])
    free = ~occ
    kept_frac = float(free.sum() / max(1, (~out["occ"]).sum()))
    tau = np.where(occ, 0.0, out.get("tau", np.ones((n, n))))
    region = np.where(occ, 0, out["region"]).astype(np.int8)
    prior = prior or PRIOR_DEFAULT[gen]
    if prior == "uniform":
        w = free.astype(float)
    elif prior == "berth":
        w = free * (1.0 + 3.0 * (out["near"] & free))
    elif prior == "interior":
        w = free * np.where(region == 1, 4.0, np.where(region == 2, 2.0, 1.0))
    elif prior == "cave":
        adj = ndimage.binary_dilation(occ, structure=np.ones((3, 3))) & free
        w = free * (1.0 + 1.0 * adj)
    elif prior == "kelp":
        w = free * (1.0 + 3.0 * (1.0 - tau))
    else:
        raise KeyError(prior)
    w = w / w.sum()
    fi, fj = np.nonzero(free)
    d0 = (fi - (n - 3)) ** 2 + (fj - 2) ** 2
    s0 = int(np.argmin(d0))
    dd = (fi - fi[s0]) ** 2 + (fj - fj[s0]) ** 2
    order = np.argsort(dd, kind="stable")[:n_start]
    start = np.stack([fi[order], fj[order]], 1).astype(np.int64)
    md = 0.15 * size_m if min_start_dist_m is None else float(min_start_dist_m)
    pw = w.ravel().copy()
    ii, jj = np.divmod(np.arange(pw.size), n)
    pw = pw * ((((ii - fi[s0]) ** 2 + (jj - fj[s0]) ** 2) * h * h) >= md ** 2)
    pw /= pw.sum()
    tflat = rng.choice(pw.size, size=n_targets, replace=False, p=pw)
    targets = np.stack(np.divmod(tflat, n), 1).astype(np.int64)
    cd = CLUTTER_DEFAULT[gen] if clutter_density is None else float(clutter_density)
    m = int(round(cd * free.sum() * h * h / 100.0))
    cand = np.setdiff1d(np.flatnonzero(free.ravel()), tflat)
    cw = (0.25 + (out["near"] & free)).ravel().astype(float)
    cflat = _place(rng, cand, cw, m)
    clutter = np.stack(np.divmod(cflat, n), 1).astype(np.int64) if cflat.size else np.zeros((0, 2), np.int64)
    kinds = CLUTTER_KINDS[gen]
    ckind = [kinds[int(q)] for q in rng.integers(0, len(kinds), size=len(cflat))]
    grid = Grid(occ, h, r_max=r_max)
    params = dict(gkw, size_m=size_m, h=h, n_targets=n_targets, clutter_density=cd, prior=prior, level=level)
    sc = Scene(occ=occ, prior=w, targets=targets, clutter=clutter, start=start, h=h, generator=gen, params=params,
               seed=int(seed), target_class=target_class, occlusion_r=occlusion_r, grid=grid)
    sc.transmission = tau
    sc.canopy_tau = tau
    sc.region = region
    sc.clutter_kind = ckind
    sc.family = gen
    sc.kept_frac = kept_frac          # free area kept by the largest-component cut (QA: should be > ~0.9)
    sc.level = level
    sc.domain = "water"
    sc.recommended_bands = RECOMMENDED_BANDS
    sc.occlusion_index = occlusion_index(sc, occlusion_r)
    return sc


# ----------------------------------------------------------------------------------------------------------
# visibility, sensor-range occlusion indices and the T12b LOS law
# ----------------------------------------------------------------------------------------------------------
@nb.njit(cache=True)
def _vis(occ, od, i0, j0, i1, j1, h, mode):
    """Visibility of cell (i1, j1) from (i0, j0). mode 0 binary LOS, 1 LOS x exp(-optical depth along the segment;
    od = -ln tau per cell crossing, trapezoid over 4 samples per cell), 2 LOS x tau[target] (Env 2-D model)."""
    di = i1 - i0
    dj = j1 - j0
    ns = int(4 * max(abs(di), abs(dj))) + 1
    acc = 0.0
    for k in range(0, ns + 1):
        t = k / ns
        ii = int(math.floor(i0 + 0.5 + t * di))
        jj = int(math.floor(j0 + 0.5 + t * dj))
        if occ[ii, jj]:
            return 0.0
        if mode == 1:
            wgt = 0.5 if (k == 0 or k == ns) else 1.0
            acc += wgt * od[ii, jj] / ns * math.sqrt(di * di + dj * dj)
    if mode == 1:
        return math.exp(-acc)
    if mode == 2:
        return math.exp(-od[i1, j1])
    return 1.0


@nb.njit(cache=True)
def _hidden_frac(occ, od, src, R2, h, mode):
    ny, nx = occ.shape
    out = np.zeros(src.shape[0])
    R = int(math.sqrt(R2)) + 1
    for s in range(src.shape[0]):
        a, b = src[s, 0], src[s, 1]
        tot = 0.0
        hid = 0.0
        for i in range(max(0, a - R), min(ny, a + R + 1)):
            for j in range(max(0, b - R), min(nx, b + R + 1)):
                if occ[i, j]:
                    continue
                d2 = (i - a) ** 2 + (j - b) ** 2
                if d2 == 0 or d2 > R2:
                    continue
                tot += 1.0
                hid += 1.0 - _vis(occ, od, i, j, a, b, h, mode)      # viewer (i, j) -> target (a, b)
        out[s] = hid / tot if tot > 0 else 0.0
    return out


_MODES = {"binary": 0, "path": 1, "env": 2}


def _od(scene):
    tau = np.clip(np.asarray(getattr(scene, "transmission", np.ones(scene.occ.shape)), float), 1e-9, 1.0)
    return np.ascontiguousarray(-np.log(tau))


def sensor_occlusion_index(scene, r: float, mode: str = "binary", n_src: int = 600, seed: int = 0) -> float:
    """Prior-weighted mean over target cells of the fraction of free cells within r (m) from which the target is
    hidden (1 - visibility). n_src target cells are drawn from the prior (n_src = 0: every free cell, exact)."""
    occ = np.ascontiguousarray(scene.occ, dtype=np.bool_)
    p = scene.prior.ravel()
    if n_src and n_src < (p > 0).sum():
        rng = np.random.default_rng(seed)
        q = rng.choice(p.size, size=n_src, replace=True, p=p / p.sum())
        src = np.stack(np.divmod(q, occ.shape[1]), 1).astype(np.int64)
        wts = np.ones(len(src))
    else:
        q = np.flatnonzero(p > 0)
        src = np.stack(np.divmod(q, occ.shape[1]), 1).astype(np.int64)
        wts = p[q]
    rc = r / scene.h
    hf = _hidden_frac(occ, _od(scene), src, int(math.floor(rc * rc + 1e-9)), scene.h, _MODES[mode])
    return float((hf * wts).sum() / wts.sum())


@nb.njit(cache=True)
def _pairs_vis(occ, od, a, b, h, mode):
    out = np.zeros(a.shape[0])
    for k in range(a.shape[0]):
        out[k] = _vis(occ, od, a[k, 0], a[k, 1], b[k, 0], b[k, 1], h, mode)
    return out


def los_curve(scene, r_max: float = 30.0, n_pairs: int = 40000, bin_m: float = 1.0, mode: str = "binary",
              seed: int = 0):
    """P(visible | distance r) over random free-cell pairs: source uniform over free cells, partner at distance
    U(h, r_max) and uniform bearing (kept if free). Returns (r_centres, P, counts) per bin_m bin."""
    occ = np.ascontiguousarray(scene.occ, dtype=np.bool_)
    n0, n1 = occ.shape
    rng = np.random.default_rng(seed)
    free = np.argwhere(~occ)
    a = free[rng.integers(len(free), size=n_pairs)]
    d = rng.uniform(scene.h, r_max, n_pairs)
    th = rng.uniform(0, 2 * math.pi, n_pairs)
    bi = np.floor(a[:, 0] + 0.5 + d / scene.h * np.sin(th)).astype(np.int64)
    bj = np.floor(a[:, 1] + 0.5 + d / scene.h * np.cos(th)).astype(np.int64)
    ok = (bi >= 0) & (bi < n0) & (bj >= 0) & (bj < n1)
    a, bi, bj = a[ok], bi[ok], bj[ok]
    ok = ~occ[bi, bj]
    a, b = a[ok].astype(np.int64), np.stack([bi[ok], bj[ok]], 1)
    dist = np.hypot(*(a - b).T) * scene.h
    v = _pairs_vis(occ, _od(scene), a, b, scene.h, _MODES[mode])
    edges = np.arange(0.0, r_max + bin_m, bin_m)
    k = np.digitize(dist, edges) - 1
    rs, P, cnt = [], [], []
    for q in range(len(edges) - 1):
        m = k == q
        if m.sum() >= 20:
            rs.append(dist[m].mean())
            P.append(v[m].mean())
            cnt.append(int(m.sum()))
    return np.array(rs), np.array(P), np.array(cnt)


def fit_los_law(rs, P, cnt, r0: float = 1.5, p_min: float = 0.01):
    """Fit P_los(r) = exp(-c min(r/r0, 1) - mu r) (t12b.los_prob) by count-weighted least squares on log P over
    bins with P > p_min. Returns dict(mu, c, rms_logP, r_fit_max)."""
    from scipy.optimize import least_squares
    rs, P, cnt = map(np.asarray, (rs, P, cnt))
    m = (P > p_min) & (rs > 0)
    if m.sum() < 3:
        return dict(mu=float("nan"), c=float("nan"), rms_logP=float("nan"), r_fit_max=float("nan"))
    x, y, wt = rs[m], np.log(P[m]), np.sqrt(cnt[m] / cnt[m].mean())

    def res(p):
        return wt * (y - (-p[1] * np.minimum(x / r0, 1.0) - p[0] * x))

    sol = least_squares(res, x0=[0.05, 0.1], bounds=([0.0, 0.0], [5.0, 10.0]))
    mu, c = map(float, sol.x)
    rms = float(np.sqrt(np.mean((y - (-c * np.minimum(x / r0, 1.0) - mu * x)) ** 2)))
    return dict(mu=mu, c=c, rms_logP=rms, r_fit_max=float(x.max()))


def water_indices(scene, r_cam: dict | None = None, r_sonar: float = 20.0, n_src: int = 400, seed: int = 0) -> dict:
    """Sensor-range occlusion indices. r_cam: {band: camera headlamp range (m)} (default the water domain's
    clear 9.19 / turbid 3.93 / murky 2.06 m); r_sonar: Ping360 r50 (20 m). Binary index for every family; for
    scenes with partial transmission also 'path' (kelp along the ray) and 'env' (target-cell tau, what Env sees)."""
    r_cam = r_cam or {"clear": 9.19, "turbid": 3.93, "murky": 2.06}
    soft = bool((np.asarray(scene.transmission)[~scene.occ] < 1 - 1e-12).any())
    out = {"occ_frac": float(scene.occ.mean()), "oi_f0": float(scene.occlusion_index)}
    for name, r in list(r_cam.items()) + [("sonar", r_sonar)]:
        out[f"oi_{name}"] = sensor_occlusion_index(scene, r, "binary", n_src, seed)
        if soft:
            out[f"oi_{name}_path"] = sensor_occlusion_index(scene, r, "path", n_src, seed)
            out[f"oi_{name}_env"] = sensor_occlusion_index(scene, r, "env", n_src, seed)
    return out


__all__ = ["WATER_EXTRA_FAMILIES", "WATER_EXTRA_GENERATORS", "WATER_LEVELS_KW", "WATER_OCCLUSION_KNOB",
           "PRIOR_DEFAULT", "CLUTTER_DEFAULT", "make_water_scene", "sensor_occlusion_index", "los_curve",
           "fit_los_law", "water_indices"]
