"""Fig 1 / Fig 2 drafts for the C1 F2 confined cross-check (local resolution: <= 256 px, <= 64 spp).

  python -m lumen.f2.confined_figs fig1 --out DIR [--npz NPZDIR]
  python -m lumen.f2.confined_figs fig2 --out DIR [--npz NPZDIR]

Fig 1: corridor bend / room through a door / void x {co-located headlamp, boom 1 m, parked light}: path-traced
camera view (log10 radiance, interreflection on), over a top-down floor irradiance map (E = pi L / rho_floor) with
the interreflection-off camera view as an inset. Fig 2: building_floor r5 (room_m 5) shadow / lit-and-seen maps
(F0 grid LOS + photometry, P_d >= 0.5) for the co-located lamp vs a placed light (best free cell by lit-and-seen
area, target-agnostic), with the F2 floor irradiance of each lamp.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np

from . import confined as C

MEDIA = "clear (sigma = 0), walls/floor/ceiling rho 0.2, target rho 0.07 (0.5 m sphere), 1000 lm, beam half 40 deg"


def _cam_view(geo, light, max_depth, w=256, hgt=160, spp=64):
    from . import scene as S
    mi = C._mi()
    cx, cy = C._xy(geo["cam"])
    tx, ty = C._xy(geo["tgt"])
    sens = {"type": "perspective", "fov": 90.0, "fov_axis": "x", "near_clip": 1e-3, "far_clip": 1e4,
            "to_world": S._look((cx, cy, 0.0), (tx, ty, 0.0)),
            "film": {"type": "hdrfilm", "width": w, "height": hgt, "rfilter": {"type": "box"},
                     "pixel_format": "luminance"}, "sampler": {"type": "independent", "sample_count": spp}}
    sc = mi.load_dict(C.scene_dict(geo, [light], sens, max_depth, rr_depth=5))
    return np.asarray(mi.render(sc, spp=spp), dtype=np.float64)[..., 0]


def _top_down(geo, light, max_depth, px=256, spp=64):
    """Floor irradiance (lux) seen from just under the ceiling (orthographic), shape (ny_px, nx_px), row 0 = y max."""
    mi = C._mi()
    ny, nx = geo["occ"].shape
    W, Hh = nx * C.H, ny * C.H
    s = px / max(W, Hh)
    fw, fh = max(8, int(round(W * s))), max(8, int(round(Hh * s)))
    T = mi.ScalarTransform4f()
    to_world = T.look_at(origin=[W / 2, Hh / 2, geo["z_ceil"] - 1e-3], target=[W / 2, Hh / 2, C.Z_FLOOR],
                         up=[0, 1, 0]) @ T.scale([W / 2, W / 2, 1.0])
    sens = {"type": "orthographic", "to_world": to_world, "near_clip": 1e-4, "far_clip": 100.0,
            "film": {"type": "hdrfilm", "width": fw, "height": fh, "rfilter": {"type": "box"},
                     "pixel_format": "luminance"}, "sampler": {"type": "independent", "sample_count": spp}}
    sc = mi.load_dict(C.scene_dict(geo, [light], sens, max_depth, rr_depth=5))
    L = np.asarray(mi.render(sc, spp=spp), dtype=np.float64)[..., 0]
    E = math.pi * L / C.LEVELS["rho_wall"]
    # orientation check against the occupancy grid (walls render as the floor beneath them; mask them anyway)
    occ_px = np.kron(geo["occ"], np.ones((int(math.ceil(fh / ny)), int(math.ceil(fw / nx))), bool))
    occ_px = occ_px[np.linspace(0, occ_px.shape[0] - 1, fh).astype(int)][:, np.linspace(0, occ_px.shape[1] - 1,
                                                                                         fw).astype(int)]
    return E, occ_px


def _orient(E, occ_px):
    """Return E with row 0 = y min, col 0 = x min, choosing the flip that puts least light under walls."""
    best = None
    for fy in (False, True):
        for fx in (False, True):
            e = E[::-1] if fy else E
            e = e[:, ::-1] if fx else e
            sc = float(e[occ_px].mean()) if occ_px.any() else 0.0
            if best is None or sc < best[0]:
                best = (sc, e)
    return best[1]


def _save_small(fig, path, dpi=80):
    """PNG at 80 dpi, quantised to a 256-colour palette (Pillow) when available: ~4-5x smaller than RGBA 110 dpi."""
    fig.savefig(path, dpi=dpi)
    try:
        from PIL import Image
        Image.open(path).convert("RGB").quantize(256).save(path, optimize=True)
    except Exception:
        pass


def _need_mpl():
    """Cluster venvs (lumen.cluster.submit DEPS) carry no matplotlib: install the local pin (lumen-llf2-2 fig jobs
    died on ModuleNotFoundError)."""
    C._ensure_pkgs({"matplotlib": "matplotlib==3.11.2"})


def fig1(out, npz=None):
    _need_mpl()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    geos = [C.make_geometry("bend", 2), C.make_geometry("room", 0), C.make_geometry("void", 3)]
    labels = {"colo": "co-located headlamp", "boom": "boom 1 m", "station": "parked light robot"}
    station_lbl = {"bend": "at the corner", "room": "in the room", "void": "in the void"}
    fig, axes = plt.subplots(6, 3, figsize=(11, 13.5), gridspec_kw={"height_ratios": [1, 1.2] * 3})
    store = {}
    for gi, geo in enumerate(geos):
        for pi, p in enumerate(("colo", "boom", "station")):
            L = C.placement_light(geo, p)
            on = _cam_view(geo, L, 128)
            off = _cam_view(geo, L, 2, w=128, hgt=80, spp=32)
            E, occ_px = _top_down(geo, L, 128)
            E = _orient(E, occ_px)
            store[f"{geo['id']}_{p}_cam_on"], store[f"{geo['id']}_{p}_cam_off"] = on, off
            store[f"{geo['id']}_{p}_E"] = E
            ax = axes[2 * gi, pi]
            ax.imshow(np.log10(np.maximum(on, 1e-4)), cmap="inferno", vmin=-4, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            t = labels[p] + (" " + station_lbl[geo["kind"]] if p == "station" else "")
            ax.set_title(f"{geo['id']}: {t}", fontsize=8)
            ins = ax.inset_axes([0.66, 0.0, 0.34, 0.34])
            ins.imshow(np.log10(np.maximum(off, 1e-4)), cmap="inferno", vmin=-4, vmax=1)
            ins.set_xticks([]); ins.set_yticks([])
            ins.set_title("interrefl. off", fontsize=6, color="w", pad=1)
            ax2 = axes[2 * gi + 1, pi]
            ny, nx = geo["occ"].shape
            im = ax2.imshow(np.log10(np.maximum(E, 1e-3)), origin="lower", cmap="viridis", vmin=-3, vmax=2.5,
                            extent=[0, nx * C.H, 0, ny * C.H])
            ax2.imshow(np.where(geo["occ"], 1.0, np.nan), origin="lower", cmap="Greys", vmin=0, vmax=1.5,
                       extent=[0, nx * C.H, 0, ny * C.H])
            cx, cy = C._xy(geo["cam"]); tx, ty = C._xy(geo["tgt"])
            ax2.plot(cx, cy, "c^", ms=6); ax2.plot(tx, ty, "wo", ms=5, mec="k"); ax2.plot(L["x"], L["y"], "y*", ms=9)
            ax2.tick_params(labelsize=6)
    fig.subplots_adjust(left=0.04, right=0.86, top=0.93, bottom=0.03, hspace=0.25, wspace=0.08)
    cax = fig.add_axes([0.89, 0.25, 0.018, 0.5])                 # own axis: no overlap with the panels
    fig.colorbar(im, cax=cax, label="log10 floor irradiance (lx)")
    fig.suptitle("Fig 1 (draft, local 256 px / 64 spp): path-traced lighting geometry, F2 Mitsuba llvm_ad_mono\n"
                 + MEDIA + "; camera view = log10 radiance (cd/m^2); cyan = camera, white = target, star = lamp",
                 fontsize=8)
    os.makedirs(out, exist_ok=True)
    _save_small(fig, os.path.join(out, "fig1_lighting_geometry.png"))
    if npz:
        os.makedirs(npz, exist_ok=True)
        np.savez_compressed(os.path.join(npz, "fig1_renders.npz"), **store)
    return os.path.join(out, "fig1_lighting_geometry.png")


def _building_r5(seed=20000):
    from ..world.air import gen_building_floor
    rng = np.random.default_rng(seed)
    occ, _ = gen_building_floor(rng, 36, 40, 0.5, room_m=5.0)
    occ = np.kron(occ, np.ones((2, 2), bool))                     # to the 0.25 m F2 grid
    return occ


def lit_seen_maps(occ, cam, aim, light_cell, light_xy=None, fov_deg=90.0, pd_th=0.5):
    """F0 maps on the grid: seen (camera LOS within FOV), lit (target at the cell detected with P_d >= pd_th
    under this lamp, i.e. lamp LOS + photometry), lit-and-seen, shadow (seen but lamp LOS blocked)."""
    from ..photometry import f0 as ph
    from ..world.grid import Grid
    g = Grid(occ, C.H)
    ny, nx = occ.shape
    cx, cy = C._xy(cam)
    free = [(i, j) for i in range(ny) for j in range(nx) if not occ[i, j]]
    seen = np.zeros_like(occ)
    for c in free:
        x, y = C._xy(c)
        a = math.atan2(y - cy, x - cx) - aim
        a = (a + math.pi) % (2 * math.pi) - math.pi
        if c != cam and abs(a) <= math.radians(fov_deg / 2) and g.visible(cam, c):
            seen[c] = True
    lx, ly = light_xy or C._xy(light_cell)
    lam_los = np.zeros_like(occ)
    for c in free:
        lam_los[c] = c == light_cell or g.visible(light_cell, c)
    idx = np.array([g.idx(*c) for c in free])
    xy = np.array([C._xy(c) for c in free])
    th = math.radians(C.LEVELS["theta_deg"])
    pd = np.zeros(occ.shape)
    # lamp aimed along the camera axis for the headlamp; a parked lamp aims at the seen region's centroid
    sxy = np.array([C._xy(c) for c in zip(*np.nonzero(seen))])
    tgt_aim = math.atan2(sxy[:, 1].mean() - ly, sxy[:, 0].mean() - lx) if light_cell != cam else aim
    lig = ph.make_lights(lx, ly, tgt_aim, th, C.LEVELS["flux_lm"], cells=[g.idx(*light_cell)])
    tgt = ph.target_params(C.LEVELS["rho_target"], 0.0, math.radians(2.0), 2 * C.R_T, 1.0, incidence="sphere")
    out = ph.camera_pd((cx, cy), xy, lig, ph.medium_vec(0.0), C._camp(), tgt, grid=g, cells_idx=idx, n_quad=16,
                       pd_floor=0.0)
    for k, c in enumerate(free):
        pd[c] = out.pd[k]
    lit = (pd >= pd_th)
    return {"seen": seen, "lamp_los": lam_los, "lit_seen": seen & lit, "shadow": seen & ~lam_los, "pd": pd,
            "aim": tgt_aim, "g": g}


def fig2(out, npz=None):
    _need_mpl()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ..world.grid import Grid
    occ = _building_r5()
    g = Grid(occ, C.H)
    ny, nx = occ.shape
    # camera: in the west corridor near the south-west entrance, looking east along the first cross corridor
    free = [(i, j) for i in range(ny) for j in range(nx) if not occ[i, j]]
    ok = C._free_clear(occ)
    cand = [c for c in free if ok[c] and c[1] <= 6]
    best = None
    for c in cand:
        n = int(sum(g.los_row(g.idx(*c))))
        if best is None or n > best[0]:
            best = (n, c)
    cam = best[1]
    aim = 0.0
    colo = lit_seen_maps(occ, cam, aim, cam, light_xy=(C._xy(cam)[0], C._xy(cam)[1] + C.LEVELS["s0_m"]))
    # placed light: best free cell (within 8 m of the camera) by lit-and-seen area -- target-agnostic
    pool = [c for c in free if ok[c] and C._d(c, cam) <= 8.0 and c != cam]
    rng = np.random.default_rng(0)
    if len(pool) > 250:
        pool = [pool[k] for k in rng.choice(len(pool), 250, replace=False)]
    scores = []
    for c in pool:
        m = lit_seen_maps(occ, cam, aim, c)
        scores.append((int(m["lit_seen"].sum()), c))
    sbest, st = max(scores)
    placed = lit_seen_maps(occ, cam, aim, st)
    geo = {"id": "building_floor-r5", "kind": "building", "occ": occ, "cam": cam, "tgt": cam, "cells": {},
           "z_ceil": C.Z_FLOOR + 2.4}
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.5))
    ext = [0, nx * C.H, 0, ny * C.H]
    store = {"occ": occ}
    for col, (name, m, lc) in enumerate((("co-located headlamp", colo, cam), ("placed light (best cell)", placed,
                                                                              st))):
        ax = axes[0, col]
        rgb = np.ones(occ.shape + (3,))
        rgb[occ] = (0.25, 0.25, 0.25)
        rgb[m["seen"]] = (0.75, 0.85, 1.0)                            # seen (camera LOS + FOV)
        rgb[m["shadow"]] = (0.35, 0.35, 0.6)                          # seen, in the lamp's cast shadow
        rgb[m["lit_seen"]] = (1.0, 0.8, 0.2)                          # lit-and-seen (P_d >= 0.5)
        ax.imshow(rgb, origin="lower", extent=ext, interpolation="nearest")
        cx, cy = C._xy(cam)
        ax.plot(cx, cy, "c^", ms=8, mec="k")
        lx, ly = C._xy(lc)
        ax.plot(lx, ly, "r*", ms=12, mec="k")
        ax.set_title(f"{name}: lit-and-seen {int(m['lit_seen'].sum()) * C.H ** 2:.1f} m^2, "
                     f"shadow {int(m['shadow'].sum()) * C.H ** 2:.1f} m^2", fontsize=8)
        ax.tick_params(labelsize=6)
        geo["tgt"] = (int(np.round(np.mean(np.nonzero(m['seen'])[0]))), int(np.round(np.mean(np.nonzero(m['seen'])[1]))))
        L = {"x": float(lx if lc != cam else cx), "y": float(ly if lc != cam else cy + C.LEVELS["s0_m"]),
             "aim": float(m["aim"]), "theta": math.radians(C.LEVELS["theta_deg"]), "flux": C.LEVELS["flux_lm"]}
        E, occ_px = _top_down(geo, L, 128, px=256, spp=64)
        E = _orient(E, occ_px)
        store[f"E_{col}"] = E
        store[f"lit_seen_{col}"] = m["lit_seen"]
        store[f"shadow_{col}"] = m["shadow"]
        ax2 = axes[1, col]
        im = ax2.imshow(np.log10(np.maximum(E, 1e-3)), origin="lower", cmap="viridis", vmin=-3, vmax=2.5, extent=ext)
        ax2.imshow(np.where(occ, 1.0, np.nan), origin="lower", cmap="Greys", vmin=0, vmax=1.5, extent=ext)
        ax2.contour(np.arange(nx) * C.H + C.H / 2, np.arange(ny) * C.H + C.H / 2, m["seen"].astype(float), [0.5],
                    colors="c", linewidths=0.8)
        ax2.plot(cx, cy, "c^", ms=8, mec="k"); ax2.plot(L["x"], L["y"], "r*", ms=12, mec="k")
        ax2.set_title("F2 floor irradiance (interreflection on), camera LOS outline", fontsize=8)
        ax2.tick_params(labelsize=6)
    fig.subplots_adjust(left=0.05, right=0.86, top=0.9, bottom=0.04, hspace=0.2, wspace=0.12)
    cax = fig.add_axes([0.89, 0.08, 0.018, 0.35])
    fig.colorbar(im, cax=cax, label="log10 floor irradiance (lx)")
    fig.suptitle("Fig 2 (draft): building_floor r5 shadow / lit-and-seen maps, co-located vs placed light\n"
                 "F0 grid LOS + photometry, P_d >= 0.5 (yellow = lit-and-seen, blue = seen, slate = cast shadow); "
                 + MEDIA, fontsize=8)
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "fig2_lit_and_seen_r5.png")
    _save_small(fig, p)
    if npz:
        os.makedirs(npz, exist_ok=True)
        np.savez_compressed(os.path.join(npz, "fig2_maps.npz"), **store)
    # tidy CSV for the figure
    import csv
    with open(os.path.join(out, "fig2_lit_and_seen_r5.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["placement", "light_i", "light_j", "seen_m2", "lit_seen_m2", "shadow_m2"])
        for name, m, lc in (("colo", colo, cam), ("placed", placed, st)):
            w.writerow([name, lc[0], lc[1], m["seen"].sum() * C.H ** 2, m["lit_seen"].sum() * C.H ** 2,
                        m["shadow"].sum() * C.H ** 2])
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lumen.f2.confined_figs")
    ap.add_argument("which", choices=["fig1", "fig2"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--npz")
    a = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    print((fig1 if a.which == "fig1" else fig2)(a.out, a.npz))


if __name__ == "__main__":
    main()
