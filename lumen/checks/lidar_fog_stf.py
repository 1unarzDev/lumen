"""Real-data check of lumen/phys/lidar.py in fog, rain and snow: SeeingThroughFog / DENSE (Bijelic et al., CVPR 2020)
and the DENSE Pixel-Accurate Depth Benchmark (Gruber et al., 3DV 2019), both from the dataset owners (registration).

Data (see docs/knowledge/CHECK_lidar_fog_stf.md):
  * PixelAccurateBenchmark (PAB): Velodyne HDL64-S3D on the DENSE test car in the CEREMA fog/rain chamber, 4 static
    scenes x day/night x {clear, rain 15 / 55 mm/h, fog V = 20..100 m in 5 m steps}, 10 frames each (1,600). The lidar
    is supplied projected into the rectified left RGB camera (1920 x 1024 depth images, camera z-depth; the projection
    keeps z_cam > 1 m only) together with a dense Leica ground-truth depth image per scene. Visibility in the chamber is
    MOR V = -ln(0.05) / beta (5 % contrast), NOT Koschmieder's 3.912 / V (2 %): beta = 3.0 / V.
  * SeeingThroughFog (STF): field drives in N. Europe, 12,998 key frames, HDL64-S3D and VLP-32C, strongest and last
    echo (separate point clouds of the same scan), x y z intensity ring (float32 x 5); weather per frame from human
    annotators (light fog = visibility < 1 km, dense fog < 100 m, by eye; no visibility measurement exists: the
    Airmar weather station logs temperature, humidity, wind, rain only); 3-D boxes in the left camera frame (KITTI
    columns + rotation angles + quaternion + visibility flags).
All parsing is numpy/json only (run with `python -I`); nothing from the downloads is executed.

Stages:
  stf    <data>                  -> results/real/lidar_stf_{rings,frames,range_hist,objects}.csv   (python -I)
  pab    <data>/pab + rings csv  -> results/real/lidar_stf_pab_{counts,early_hist,scene_hist,inview}.csv (python -I)
  model  reads only the CSVs above -> results/real/lidar_stf_model_*.csv and PNGs (lumen.phys.lidar called directly),
         incl. lidar_stf_model_pab_shot_pdf.csv (the model's per-shot fog-return pdf for pabclus)
  pabclus <data>/pab + rings + pdf csv -> results/real/lidar_stf_pab_clusters.csv: cluster-level fog clutter, data vs
         Monte Carlo of the model's fog points, and the thinning / azimuth-shuffle correlation test  (python -I)
  perc   regenerates lumen.phys.lidar.PERC_LOG10_G (2-D percolation cluster table; scipy, no data)

Usage:
  .venv/bin/python -I -m lumen.checks.lidar_fog_stf stf --data /data/lumen/stf
  .venv/bin/python -I -m lumen.checks.lidar_fog_stf pab --data /data/lumen/stf/pab
  JAX_PLATFORMS=cpu .venv/bin/python -I -m lumen.checks.lidar_fog_stf model
  .venv/bin/python -I -m lumen.checks.lidar_fog_stf pabclus --data /data/lumen/stf/pab
  JAX_PLATFORMS=cpu .venv/bin/python -m lumen.checks.lidar_fog_stf perc
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

OUT = "results/real"
SETS = ("lidar_hdl64_strongest", "lidar_hdl64_last", "lidar_vlp32_strongest", "lidar_vlp32_last")
TF_FRAME = {"hdl64": "lidar_hdl64_s3_roof", "vlp32": "lidar_vlp32_roof"}
CLUS_TOL = 0.7                     # lumen LidarSpec.clus_tol default (Autoware euclidean_cluster tolerance)
KS = (1, 3, 10, 30)                # lumen k_min sweep
CROP = 3.0                         # lumen near-field crop (horizontal range, m)
R_EDGES = np.concatenate([np.arange(0.0, 10.0, 0.1), np.arange(10.0, 30.0, 1.0), [30, 40, 50, 60, 80, 100, 130]])
HALO_BINS = ((1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0), (6.0, 10.0))
MOR_TO_K = 3.912 / -math.log(0.05)  # Koschmieder-equivalent visibility = 1.306 x MOR visibility (same beta)


def _w(path, rows, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", path, len(rows), "rows")


def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# =================================================================================================== geometry
def _quat_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _tf(path):
    """child -> (parent, R, t) with p_parent = R p_child + t (ROS tf convention)."""
    tree = {}
    for e in json.load(open(path)):
        tr, q = e["transform"]["translation"], e["transform"]["rotation"]
        tree[e["child_frame_id"]] = (e["header"]["frame_id"], _quat_R(q["x"], q["y"], q["z"], q["w"]),
                                     np.array([tr["x"], tr["y"], tr["z"]], float))
    return tree


def _to_body(tree, frame):
    """(R, t): p_body = R p_frame + t."""
    R, t = np.eye(3), np.zeros(3)
    while frame != "body":
        parent, Rp, tp = tree[frame]
        R, t = Rp @ R, Rp @ t + tp
        frame = parent
    return R, t


# =================================================================================================== STF stage
def _labels(path):
    d = json.load(open(path))
    fog = "dense" if d["fog"]["yes"]["denseFog"] else ("light" if d["fog"]["yes"]["lightFog"] else "no")
    p = d["precipitation"]["yes"]
    pr = ("rain" if p["rain"] else "heavysnow" if p["snow"]["heavySnow"] else "lightsnow" if p["snow"]["lightSnow"]
          else "none")
    return fog, pr, ("day" if d["daytime"]["day"] else "night")


def _boxes(path):
    """3-D boxes (KITTI-style, left camera optical frame): (cls, h, w, l, x, y, z, ry, vis_lidar, trunc, occl)."""
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        s = line.strip().split(" ")
        if len(s) < 27 or s[0] == "DontCare":
            continue
        h, w, l, x, y, z, ry = (float(v) for v in s[8:15])
        if h <= 0 or z < -999:
            continue
        out.append((s[0], h, w, l, x, y, z, ry, s[25], float(s[1]), float(s[2])))
    return out


def _in_box(Pc, b, bottom=True, margin=0.0):
    """mask of camera-frame points inside box b (KITTI: location = bottom centre, rotation ry about camera y)."""
    _, h, w, l, x, y, z, ry = b[:8]
    d = Pc - np.array([x, y, z])                # bottom: (x, y, z) is the bottom centre; else the box centre
    c, s = math.cos(ry), math.sin(ry)
    xo = c * d[:, 0] - s * d[:, 2]            # along length
    zo = s * d[:, 0] + c * d[:, 2]            # along width
    yo = d[:, 1]
    ylo, yhi = (-h, 0.0) if bottom else (-0.5 * h, 0.5 * h)
    return ((np.abs(xo) <= 0.5 * l + margin) & (np.abs(zo) <= 0.5 * w + margin) & (yo >= ylo - margin)
            & (yo <= yhi + margin))


def _clusters(xy, tol=CLUS_TOL, vox=0.1):
    """2-D Euclidean clustering (connected components, link distance tol) -> cluster sizes (points). numpy only.
    Points are first merged into vox x vox cells (centroid, count); links use cell centroids, so the effective link
    distance is tol +- vox / sqrt(2)."""
    if len(xy) == 0:
        return np.zeros(0, int)
    vk = np.floor(xy / vox).astype(np.int64)
    uk, inv, cnt0 = np.unique(vk[:, 0] * (1 << 32) + vk[:, 1], return_inverse=True, return_counts=True)
    c = np.zeros((len(uk), 2))
    np.add.at(c, inv, xy)
    xy = c / cnt0[:, None]
    n = len(xy)
    cell = np.floor(xy / tol).astype(np.int64)
    K = 1 << 21
    key = (cell[:, 0] + K // 2) * K + (cell[:, 1] + K // 2)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    lab = np.arange(n)
    pairs_i, pairs_j = [], []
    for dx, dy in ((0, 0), (1, -1), (1, 0), (1, 1), (0, 1)):
        tk = key + dx * K + dy
        lo = np.searchsorted(ks, tk, "left")
        hi = np.searchsorted(ks, tk, "right")
        cnt = hi - lo
        if cnt.sum() == 0:
            continue
        ii = np.repeat(np.arange(n), cnt)
        jj = order[np.repeat(lo, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))]
        keep = (ii != jj) & (np.sum((xy[ii] - xy[jj]) ** 2, 1) <= tol * tol)
        pairs_i.append(ii[keep])
        pairs_j.append(jj[keep])
    if pairs_i:
        pi, pj = np.concatenate(pairs_i), np.concatenate(pairs_j)
        while True:
            m = np.minimum(lab[pi], lab[pj])
            new = lab.copy()
            np.minimum.at(new, pi, m)
            np.minimum.at(new, pj, m)
            new = new[new]
            while not np.array_equal(new, new[new]):
                new = new[new]
            if np.array_equal(new, lab):
                break
            lab = new
    return np.bincount(np.unique(lab, return_inverse=True)[1], weights=cnt0).astype(int)


def stage_stf(data, out=OUT, max_frames=None):
    tree = _tf(os.path.join(data, "meta", "calib_tf_tree_full.json"))
    Rc, tc = _to_body(tree, "cam_stereo_left_optical")
    ids_all = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(data, "lidar_hdl64_last", "*.bin")))
    meta = {i: _labels(os.path.join(data, "meta", "labeltool_labels_refined", i + ".json")) for i in ids_all}
    frows, orows, ring_rows = [], [], []
    wx = {}
    for i in ids_all:
        fp = os.path.join(data, "meta", "weather_station", i + ".json")
        if os.path.exists(fp):
            d = json.load(open(fp))
            wx[i] = (d.get("rain_intensity", ""), d.get("outTemp", ""), d.get("outHumidity", ""))
    hist = defaultdict(lambda: np.zeros(len(R_EDGES) - 1))       # (set, cat, day, kind) -> summed counts
    inten = defaultdict(lambda: np.zeros(len(R_EDGES) - 1))
    nfr = defaultdict(int)
    for s in SETS:
        sensor, echo = s.split("_")[1], s.split("_")[2]
        RL, tL = _to_body(tree, TF_FRAME[sensor])
        L2C_R, L2C_t = Rc.T @ RL, Rc.T @ (tL - tc)              # p_cam = L2C_R p_lidar + L2C_t
        files = sorted(glob.glob(os.path.join(data, s, "*.bin")))[:max_frames]
        elev_acc = defaultdict(list)
        nring = 64 if sensor == "hdl64" else 32
        shots_ring = []
        for f in files:
            fid = os.path.basename(f)[:-4]
            if fid not in meta:
                continue
            fog, pr, day = meta[fid]
            a = np.fromfile(f, np.float32)
            if a.size % 5:
                continue
            a = a.reshape(-1, 5).astype(np.float64)
            P, I, ring = a[:, :3], a[:, 3], a[:, 4].astype(int)
            r = np.linalg.norm(P, axis=1)
            rho_h = np.hypot(P[:, 0], P[:, 1])
            # ground height: median z of low points 4-10 m out (road); lidar height h = -z_ground
            g = (rho_h > 4) & (rho_h < 10) & (P[:, 2] < -1.0)
            zg = float(np.median(P[g, 2])) if g.sum() > 50 else -1.7
            above = P[:, 2] > zg + 0.3
            # labelled objects (camera frame) -> points inside, and mask to exclude them from clutter
            Pc = P @ L2C_R.T + L2C_t
            obj_mask = np.zeros(len(P), bool)
            for b in _boxes(os.path.join(data, "meta", "cam_left_labels_TMP", fid + ".txt")):
                m_in = _in_box(Pc, b, True)
                obj_mask |= _in_box(Pc, b, True, margin=0.3)
                ctr_c = np.array([b[4], b[5] - 0.5 * b[1], b[6]])
                ctr_l = L2C_R.T @ (ctr_c - L2C_t)
                # apparent width: footprint extent perpendicular to the line of sight (camera x-z plane)
                c_, s_ = math.cos(b[7]), math.sin(b[7])
                cx_ = np.array([1, 1, -1, -1]) * 0.5 * b[3]
                cz_ = np.array([1, -1, 1, -1]) * 0.5 * b[2]
                fx_, fz_ = b[4] + c_ * cx_ + s_ * cz_, b[6] - s_ * cx_ + c_ * cz_
                los = np.array([b[4], b[6]]) / max(math.hypot(b[4], b[6]), 1e-6)
                perp = -los[1] * fx_ + los[0] * fz_
                orows.append([fid, s, fog, pr, day, b[0], round(b[1], 2), round(b[2], 2), round(b[3], 2),
                              round(float(np.linalg.norm(ctr_l)), 2), round(float(np.hypot(ctr_l[0], ctr_l[1])), 2),
                              int(m_in.sum()), int(_in_box(Pc, b, False).sum()), b[8], b[9], b[10],
                              round(float(perp.max() - perp.min()), 2)])
            free = above & ~obj_mask
            cat = f"{fog}|{pr}"
            hist[(s, cat, day, "all")] += np.histogram(r, R_EDGES)[0]
            hist[(s, cat, day, "free")] += np.histogram(r[free], R_EDGES)[0]
            inten[(s, cat, day, "free")] += np.histogram(r[free], R_EDGES, weights=I[free])[0]
            nfr[(s, cat, day)] += 1
            # clutter candidates beyond the crop: above ground, outside labelled objects, 3-15 m horizontal
            row = [fid, s, fog, pr, day, len(P), round(-zg, 3), round(float(r.min()), 3),
                   int(((r >= 1.0) & (r < 1.5) & above).sum()), int(((r >= 1.5) & (r < 3.0) & above).sum()),
                   int((free & (rho_h >= 3) & (rho_h < 6)).sum()), int((free & (rho_h >= 6) & (rho_h < 15)).sum())]
            # air returns near the car, outside the own-vehicle footprint (lidar frame x -2.75..3.0, |y| < 1.3)
            own = (P[:, 0] > -2.75) & (P[:, 0] < 3.0) & (np.abs(P[:, 1]) < 1.3)
            halo = free & ~own
            row += [int((halo & (r >= lo) & (r < hi)).sum()) for lo, hi in HALO_BINS]
            row += [int((halo & (r < 3.0) & (I <= 30)).sum())]
            row += list(wx.get(fid, ("", "", "")))
            for lo, hi in ((3.0, 6.0), (3.0, 15.0)):
                sel = free & (rho_h >= lo) & (rho_h < hi)
                sizes = _clusters(P[sel, :2])
                row += [int((sizes >= k).sum()) for k in KS]
            frows.append(row)
            if fog == "no" and pr == "none":
                far = r > 2.5
                for k in np.unique(ring[far]):
                    mk = far & (ring == k)
                    if len(elev_acc[k]) < 200000:
                        elev_acc[k].extend(np.degrees(np.arctan2(P[mk, 2], rho_h[mk])).tolist())
                shots_ring.append(np.bincount(ring, minlength=nring)[:nring])
        sr = np.percentile(np.array(shots_ring), 99, axis=0) if shots_ring else np.zeros(nring)
        for k in sorted(elev_acc):
            ring_rows.append([sensor, echo, int(k), round(float(np.median(elev_acc[k])), 3), len(elev_acc[k]),
                              int(sr[k]) if k < len(sr) else 0])
        print(s, len(files), "frames", flush=True)
    _w(os.path.join(out, "lidar_stf_rings.csv"), ring_rows,
       ["sensor", "echo", "ring", "elev_deg", "n_pts", "pts_per_rev_p99_clear"])
    _w(os.path.join(out, "lidar_stf_frames.csv"), frows,
       ["frame", "set", "fog", "precip", "daytime", "n_pts", "lidar_h_m", "r_min_m", "n_above_1.0_1.5m",
        "n_above_1.5_3m", "n_free_3_6m", "n_free_6_15m"] + [f"halo_{lo:g}_{hi:g}m" for lo, hi in HALO_BINS]
       + ["halo_lt3m_int_le30", "ws_rain_intensity", "ws_temp_raw", "ws_humidity"]
       + [f"clus_3_6m_k{k}" for k in KS] + [f"clus_3_15m_k{k}" for k in KS])
    hrows = []
    for (s, cat, day, kind), h in sorted(hist.items()):
        n = nfr[(s, cat, day)]
        ih = inten.get((s, cat, day, kind))
        for j in range(len(R_EDGES) - 1):
            mi = (ih[j] / h[j]) if (ih is not None and h[j] > 0) else float("nan")
            hrows.append([s, cat, day, kind, n, R_EDGES[j], R_EDGES[j + 1], round(h[j] / n, 3),
                          round(mi, 2) if mi == mi else ""])
    _w(os.path.join(out, "lidar_stf_range_hist.csv"), hrows,
       ["set", "cat", "daytime", "kind", "frames", "r_lo", "r_hi", "pts_per_frame", "mean_intensity"])
    _w(os.path.join(out, "lidar_stf_objects.csv"), orows,
       ["frame", "set", "fog", "precip", "daytime", "cls", "h", "w", "l", "range_m", "range_h_m", "pts_in_box",
        "pts_in_box_centre_conv", "visible_lidar_flag", "truncated", "occlusion", "apparent_width_m"])


# =================================================================================================== PAB stage
def _pab_cam(data):
    cal = json.load(open(os.path.join(data, "calib", "calib_cam_stereo_left.json")))
    P = np.array(cal["P"], float).reshape(3, 4)
    tree = _tf(os.path.join(data, "calib", "calib_tf_tree.json"))
    Rc, tc = _to_body(tree, "cam_stereo_left_optical")
    RL, tL = _to_body(tree, "lidar_hdl64_s3_roof")
    return P, Rc, tc, RL, tL, int(cal["width"]), int(cal["height"])


def _pab_cond(name):
    """'scene3_night_fog45_7' -> (scene, light, cond, V_mor or rain rate)."""
    sc, light, cond, _ = name.split("_")
    if cond.startswith("fog"):
        return int(sc[5:]), light, cond, float(cond[3:])
    if cond.startswith("rain"):
        return int(sc[5:]), light, cond, float(cond[4:])
    return int(sc[5:]), light, cond, -1.0


def stage_pab(data, rings_csv, out=OUT):
    P, Rc, tc, RL, tL, W, H = _pab_cam(data)
    fx, fy, cx, cy = P[0, 0], P[1, 1], P[0, 2], P[1, 2]
    C2L_R = RL.T @ Rc                                  # p_lidar = C2L_R p_cam + C2L_t
    C2L_t = RL.T @ (tc - tL)
    gt = {s: np.load(os.path.join(data, "intermetric_rgb_left", f"scene{s}.npz"), allow_pickle=False)["arr_0"]
          for s in (1, 2, 3, 4)}
    e_edges = np.arange(1.0, 30.01, 0.1)
    g_edges = np.arange(0.0, 32.01, 2.0)
    acc = defaultdict(lambda: {"n": 0, "tot": 0, "scene": 0, "early": 0, "late": 0, "nogt": 0,
                               "eh": np.zeros(len(e_edges) - 1), "gh": np.zeros(len(g_edges) - 1),
                               "gall": np.zeros(len(g_edges) - 1), "ehz": np.zeros(len(e_edges) - 1)})
    for f in sorted(glob.glob(os.path.join(data, "lidar_hdl64_rgb_left", "*.npz"))):
        name = os.path.basename(f)[:-4]
        sc, light, cond, val = _pab_cond(name)
        D = np.load(f, allow_pickle=False)["arr_0"]
        v, u = np.nonzero(D > 0)
        z = D[v, u].astype(np.float64)
        zg = gt[sc][v, u].astype(np.float64)
        ray = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(z)], 1)
        rl = np.linalg.norm((ray * z[:, None]) @ C2L_R.T + C2L_t, axis=1)        # lidar range of the point
        rg = np.linalg.norm((ray * zg[:, None]) @ C2L_R.T + C2L_t, axis=1)       # lidar range of the GT surface
        ok = zg > 0
        tol = 0.25 + 0.03 * zg
        scene = ok & (np.abs(z - zg) <= tol)
        early = ok & (z < zg - tol)
        a = acc[(sc, light, cond, val)]
        a["n"] += 1
        a["tot"] += len(z)
        a["scene"] += int(scene.sum())
        a["early"] += int(early.sum())
        a["late"] += int((ok & (z > zg + tol)).sum())
        a["nogt"] += int((~ok).sum())
        a["eh"] += np.histogram(rl[early], e_edges)[0]
        a["ehz"] += np.histogram(z[early], e_edges)[0]
        a["gh"] += np.histogram(rg[scene], g_edges)[0]
        a["gall"] += np.histogram(rg[ok], g_edges)[0]
    crow, erow, grow = [], [], []
    for (sc, light, cond, val), a in sorted(acc.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        n = a["n"]
        crow.append([sc, light, cond, val, n] + [round(a[k] / n, 1) for k in ("tot", "scene", "early", "late", "nogt")])
        for j in range(len(e_edges) - 1):
            if a["eh"][j] or a["ehz"][j]:
                erow.append([sc, light, cond, val, round(e_edges[j], 2), round(e_edges[j + 1], 2),
                             round(a["eh"][j] / n, 2), round(a["ehz"][j] / n, 2)])
        for j in range(len(g_edges) - 1):
            grow.append([sc, light, cond, val, g_edges[j], g_edges[j + 1], round(a["gh"][j] / n, 2),
                         round(a["gall"][j] / n, 2)])
    _w(os.path.join(out, "lidar_stf_pab_counts.csv"), crow,
       ["scene", "light", "cond", "V_mor_or_rain", "frames", "pts", "pts_scene", "pts_early", "pts_late", "pts_nogt"])
    _w(os.path.join(out, "lidar_stf_pab_early_hist.csv"), erow,
       ["scene", "light", "cond", "V_mor_or_rain", "r_lo", "r_hi", "early_pts_per_frame_by_lidar_range",
        "early_pts_per_frame_by_cam_z"])
    _w(os.path.join(out, "lidar_stf_pab_scene_hist.csv"), grow,
       ["scene", "light", "cond", "V_mor_or_rain", "rg_lo", "rg_hi", "scene_pts_per_frame", "all_pts_with_gt"])
    # in-view lidar directions vs range: a point at lidar range r on (ring, azimuth) is in the data iff it projects
    # inside the image with z_cam > 1 m. HDL64 ring elevations from the STF clear frames (same sensor model and car).
    rings = [float(x["elev_deg"]) for x in _read(rings_csv) if x["sensor"] == "hdl64" and x["echo"] == "last"]
    ppr = [float(x["pts_per_rev_p99_clear"]) for x in _read(rings_csv) if x["sensor"] == "hdl64" and x["echo"] == "last"]
    az_step = 2 * math.pi / float(np.median(ppr))
    az = np.arange(-math.pi / 3, math.pi / 3, az_step)
    E = np.radians(np.array(rings))[:, None]
    d = np.stack([np.cos(E) * np.cos(az), np.cos(E) * np.sin(az), np.sin(E) * np.ones_like(az)], -1).reshape(-1, 3)
    L2C_R, L2C_t = C2L_R.T, -C2L_R.T @ C2L_t
    irow = []
    for r in np.arange(1.0, 30.01, 0.1):
        pc = (r * d) @ L2C_R.T + L2C_t
        zc = pc[:, 2]
        uu = fx * pc[:, 0] / np.maximum(zc, 1e-6) + cx
        vv = fy * pc[:, 1] / np.maximum(zc, 1e-6) + cy
        inview = (zc > 1.0) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        irow.append([round(r, 2), int(inview.sum())])
    _w(os.path.join(out, "lidar_stf_pab_inview.csv"), irow, ["r_lidar_m", "inview_shots_per_frame"])


# =================================================================================================== PAB clusters
CLUS_WIN = ((3.0, 6.0), (3.0, 15.0))


def _clus_row(xy, rh):
    row = []
    for lo, hi in CLUS_WIN:
        m = (rh >= lo) & (rh < hi)
        sz = _clusters(xy[m])
        row += [int(m.sum())] + [int((sz >= k).sum()) for k in KS] + [int(sz.max()) if len(sz) else 0]
    return row


def _thin_shuffle(data, gt, cx, cy, fx, fy, C2L_R, C2L_t, z_ground, acc, rng, qs=(1.0, 0.5, 0.25, 0.125)):
    """Spatial-correlation test on the real fog points (stage pabclus). Each fog frame's early points (pixels that are
    early in any clear frame of the scene, dilated 2 px, masked: calibration edges) are thinned at random to a
    fraction q (sparser lidars: a VLP-16 has ~1/4 of the HDL64's shots per solid angle) and clustered as they are
    ('real') and with each point's azimuth redrawn uniformly inside the in-view wedge at its range ('shuffled': same
    range profile, any clumping removed). Equal counts = Poisson-like at the clustering scale."""
    def pts(f, sc):
        D = np.load(f, allow_pickle=False)["arr_0"]
        v, u = np.nonzero(D > 0)
        z = D[v, u].astype(np.float64)
        zg = gt[sc][v, u].astype(np.float64)
        pl = (np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(z)], 1) * z[:, None]) @ C2L_R.T + C2L_t
        m = (zg > 0) & (z < zg - (0.25 + 0.03 * zg)) & (pl[:, 2] > z_ground + 0.3)
        return v[m], u[m], pl[m]
    files = sorted(glob.glob(os.path.join(data, "lidar_hdl64_rgb_left", "*.npz")))
    mask = {}
    for f in files:
        sc, light, cond, val = _pab_cond(os.path.basename(f)[:-4])
        if cond == "clear":
            v, u, _ = pts(f, sc)
            mk = mask.setdefault(sc, np.zeros(gt[sc].shape, bool))
            for dv in range(-2, 3):
                for du in range(-2, 3):
                    mk[np.clip(v + dv, 0, mk.shape[0] - 1), np.clip(u + du, 0, mk.shape[1] - 1)] = True
    fog = []
    for f in files:
        sc, light, cond, val = _pab_cond(os.path.basename(f)[:-4])
        if cond.startswith("fog"):
            v, u, pl = pts(f, sc)
            fog.append((light, val, pl[~mask[sc][v, u]]))
    allp = np.concatenate([p for _, _, p in fog])
    rh_all, az_all = np.hypot(allp[:, 0], allp[:, 1]), np.arctan2(allp[:, 1], allp[:, 0])
    edges = np.arange(3.0, 15.01, 0.5)
    lo_hi = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (rh_all >= a) & (rh_all < b)
        lo_hi.append((np.percentile(az_all[sel], 0.5), np.percentile(az_all[sel], 99.5)) if sel.sum() > 100
                     else (-0.35, 0.39))
    for light, val, pl in fog:
        rh = np.hypot(pl[:, 0], pl[:, 1])
        for q in qs:
            keep = rng.random(len(pl)) < q
            xy, r_ = pl[keep, :2], rh[keep]
            acc[(f"thin{q:g}_real", light, val)].append(_clus_row(xy, r_))
            j = np.clip(np.searchsorted(edges, r_) - 1, 0, len(lo_hi) - 1)
            lo = np.array([lo_hi[k][0] for k in j])
            hi = np.array([lo_hi[k][1] for k in j])
            a = lo + (hi - lo) * rng.random(len(r_))
            acc[(f"thin{q:g}_shuf", light, val)].append(_clus_row(np.stack([r_ * np.cos(a), r_ * np.sin(a)], 1), r_))


def stage_pabclus(data, rings_csv, pdf_csv, out=OUT, n_mc=10, seed=3):
    """Cluster-level fog clutter in the CEREMA chamber: lumen's clustering rule (2-D Euclidean link CLUS_TOL, k >=
    1/3/10/30, horizontal range windows beyond the 3 m crop, above ground) on (a) the PAB fog points (lidar earlier
    than the ground-truth surface) and (b) Monte Carlo point clouds of the model's own fog returns on the same in-view
    shots, with the same 'early' and in-image tests against the ground-truth depth (pdf_csv: model stage section H).
    Each MC cloud gets the early points of one clear frame of the same scene (calibration edges), as the data have.
    numpy only (python -I)."""
    P, Rc, tc, RL, tL, W, H = _pab_cam(data)
    fx, fy, cx, cy = P[0, 0], P[1, 1], P[0, 2], P[1, 2]
    C2L_R, C2L_t = RL.T @ Rc, RL.T @ (tc - tL)
    L2C_R, L2C_t = C2L_R.T, -C2L_R.T @ C2L_t
    gt = {s: np.load(os.path.join(data, "intermetric_rgb_left", f"scene{s}.npz"), allow_pickle=False)["arr_0"]
          for s in (1, 2, 3, 4)}
    zs = []
    for s in gt:                                         # ground plane height in the lidar frame (GT road 6-8 m)
        v, u = np.nonzero(gt[s] > 0)
        z = gt[s][v, u].astype(np.float64)
        pl = (np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(z)], 1) * z[:, None]) @ C2L_R.T + C2L_t
        rh = np.hypot(pl[:, 0], pl[:, 1])
        zs.append(np.median(pl[(rh > 6) & (rh < 8) & (pl[:, 2] < -1.3), 2]))
    z_ground = float(np.median(zs))
    print("PAB ground z in lidar frame", round(z_ground, 3))

    def early_pts(pl, z, zg):
        ok = zg > 0
        early = ok & (z < zg - (0.25 + 0.03 * zg)) & (pl[:, 2] > z_ground + 0.3)
        return pl[early]

    rows, base = [], defaultdict(list)
    acc = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(data, "lidar_hdl64_rgb_left", "*.npz"))):
        sc, light, cond, val = _pab_cond(os.path.basename(f)[:-4])
        if cond.startswith("rain"):
            continue
        D = np.load(f, allow_pickle=False)["arr_0"]
        v, u = np.nonzero(D > 0)
        z = D[v, u].astype(np.float64)
        pl = (np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(z)], 1) * z[:, None]) @ C2L_R.T + C2L_t
        e = early_pts(pl, z, gt[sc][v, u].astype(np.float64))
        if cond == "clear":
            base[(sc, light)].append(e)
        acc[("data", light, val)].append(_clus_row(e[:, :2], np.hypot(e[:, 0], e[:, 1])))
    # model Monte Carlo on the in-view shots (HDL64 rings from the STF clear frames, as stage pab)
    rr_ = [x for x in _read(rings_csv) if x["sensor"] == "hdl64" and x["echo"] == "last"]
    el = np.radians(np.array([float(x["elev_deg"]) for x in rr_]))[:, None]
    ppr = float(np.median([float(x["pts_per_rev_p99_clear"]) for x in rr_]))
    az = np.arange(-math.pi / 3, math.pi / 3, 2 * math.pi / ppr)
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el) * np.ones_like(az)], -1).reshape(-1, 3)
    pdfs = defaultdict(lambda: ([], [], []))
    for x in _read(pdf_csv):
        pdfs[(x["model"], float(x["V_mor"]))][0].append(float(x["r_m"]))
        pdfs[(x["model"], float(x["V_mor"]))][1].append(float(x["pdf_per_m"]))
        pdfs[(x["model"], float(x["V_mor"]))][2].append(float(x["fog_survival_model"]))
    rng = np.random.default_rng(seed)
    # every in-view shot here hits the chamber scene; a single-echo image shows a fog point only on the shots that
    # lost their scene return: 'sky' = every shot may carry a fog return (as lumen's sky shots), 'preempt' = fog
    # returns only on a fraction min(P_any, 1 - s(V)) of the shots (s = the model's fog survival)
    jobs = [(t, V, c, np.array(rq), np.array(pq), sq[0]) for (t, V), (rq, pq, sq) in sorted(pdfs.items())
            for c in ("sky", "preempt")]
    for tag0, V, coupling, rq, pq, s_model in jobs:
        p_any = min(float(pq.sum() * 0.02), 1.0)
        if coupling == "preempt":
            p_any = min(p_any, 1.0 - s_model)
        cdf = np.cumsum(pq) / pq.sum()
        for sc in (1, 2, 3, 4):
            for light in ("day", "night"):
                for i in range(n_mc):
                    hit = rng.random(len(d)) < p_any
                    r = np.interp(rng.random(int(hit.sum())), cdf, rq)
                    pl = d[hit] * r[:, None]
                    pc_ = pl @ L2C_R.T + L2C_t
                    zc = pc_[:, 2]
                    uu = np.floor(fx * pc_[:, 0] / np.maximum(zc, 1e-6) + cx).astype(int)
                    vv = np.floor(fy * pc_[:, 1] / np.maximum(zc, 1e-6) + cy).astype(int)
                    inv = (zc > 1.0) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                    zg = np.zeros(len(zc))
                    zg[inv] = gt[sc][vv[inv], uu[inv]]
                    e = early_pts(pl[inv], zc[inv], zg[inv])
                    b = base[(sc, light)][i % len(base[(sc, light)])]
                    e = np.concatenate([e, b])
                    acc[(f"mc_{tag0}_{coupling}", light, V)].append(_clus_row(e[:, :2], np.hypot(e[:, 0], e[:, 1])))
    _thin_shuffle(data, gt, cx, cy, fx, fy, C2L_R, C2L_t, z_ground, acc, rng)
    for (src, light, V), v in sorted(acc.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2])):
        a = np.array(v, float)
        rows.append([src, light, V, len(v)] + [round(q, 2) for q in a.mean(0)])
    hdr = []
    for lo, hi in CLUS_WIN:
        t = f"{lo:g}_{hi:g}m"
        hdr += [f"n_fog_pts_{t}"] + [f"clus_{t}_k{k}" for k in KS] + [f"max_cluster_{t}"]
    _w(os.path.join(out, "lidar_stf_pab_clusters.csv"), rows, ["src", "light", "V_mor", "frames"] + hdr)


def stage_perc(L=400.0, n_seed=8):
    """Regenerate lumen.phys.lidar.PERC_LOG10_G (finite 2-D Euclidean clusters per pi tol^2 vs x = lam pi tol^2) by
    Monte Carlo and print the largest difference to the table in lidar.py (scipy; no data read)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from lumen.phys import lidar as LJ
    ks = LJ.PERC_K
    xs = 10.0 ** np.linspace(LJ.PERC_LOG10_X0, LJ.PERC_LOG10_X1, LJ.PERC_NX)
    cnt = np.zeros((len(xs), len(ks)))
    for i, x in enumerate(xs):
        for sd in range(n_seed):
            rng = np.random.default_rng(1000 * i + sd)
            n = rng.poisson(x / math.pi * L * L)
            pts = rng.uniform(0, L, (n, 2))
            pr = cKDTree(pts, boxsize=L).query_pairs(1.0, output_type="ndarray")
            _, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)),
                                          directed=False)
            sz = np.sort(np.bincount(lab))[:-1]           # largest component excluded
            cnt[i] += [(sz >= k).sum() for k in ks]
    g = cnt / (n_seed * L * L / math.pi)
    lg = np.full_like(g, np.nan)
    ok = cnt >= 30
    lg[ok] = np.log10(g[ok])
    lx = np.log10(xs)
    for j, k in enumerate(ks):
        idx = np.where(ok[:, j])[0]
        i0, i1 = idx[0], idx[-1]
        lg[:i0, j] = lg[i0, j] + k * (lx[:i0] - lx[i0])
        sl = (lg[i1, j] - lg[i1 - 1, j]) / (xs[i1] - xs[i1 - 1])
        lg[i1 + 1:, j] = np.maximum(lg[i1, j] + sl * (xs[i1 + 1:] - xs[i1]), -12.0)
        bad = np.isnan(lg[:, j])
        if bad.any():
            lg[bad, j] = np.interp(xs[bad], xs[~bad], lg[~bad, j])
    for row in lg:
        print("    (" + ", ".join(f"{v:.3f}" for v in row) + "),")
    rel = np.abs(lg - LJ.PERC_LOG10_G)[lg > -6]
    print("max |log10 diff| vs lidar.PERC_LOG10_G where g > 1e-6:", float(rel.max()))


# =================================================================================================== model stage
def _ring_spec(out):
    rows = _read(os.path.join(out, "lidar_stf_rings.csv"))
    res = {}
    for sensor in ("hdl64", "vlp32"):
        rr = [x for x in rows if x["sensor"] == sensor and int(x["n_pts"]) >= 200]
        rr = [x for x in rr if x["echo"] == rr[0]["echo"]]
        el = np.sort(np.array([float(x["elev_deg"]) for x in rr]))
        ppr = float(np.median([float(x["pts_per_rev_p99_clear"]) for x in rr]))
        res[sensor] = (el, 2 * math.pi / ppr)
    return res


def _pab_agg(out):
    """PAB data aggregated over the 4 scenes: per (light, cond) dicts of counts, early pdf, scene survival."""
    cnt = defaultdict(lambda: np.zeros(4))
    for x in _read(os.path.join(out, "lidar_stf_pab_counts.csv")):
        cnt[(x["light"], x["cond"])] += np.array([float(x[k]) for k in ("pts", "pts_scene", "pts_early", "pts_late")]) / 4
    iv = {round(float(x["r_lidar_m"]), 2): float(x["inview_shots_per_frame"])
          for x in _read(os.path.join(out, "lidar_stf_pab_inview.csv"))}
    r_ed = np.round(np.arange(1.0, 30.01, 0.1), 2)
    eh = defaultdict(lambda: np.zeros(len(r_ed) - 1))
    for x in _read(os.path.join(out, "lidar_stf_pab_early_hist.csv")):
        j = int(round((float(x["r_lo"]) - 1.0) / 0.1))
        eh[(x["light"], x["cond"])][j] += float(x["early_pts_per_frame_by_lidar_range"]) / 4
    ivv = np.array([iv.get(round(r + 0.05, 2), iv.get(round(r, 2), 0.0)) for r in r_ed[:-1]])
    g_ed = np.arange(0.0, 32.01, 2.0)
    sh = defaultdict(lambda: np.zeros(len(g_ed) - 1))
    for x in _read(os.path.join(out, "lidar_stf_pab_scene_hist.csv")):
        sh[(x["light"], x["cond"])][int(float(x["rg_lo"]) // 2)] += float(x["scene_pts_per_frame"]) / 4
    return cnt, r_ed, eh, ivv, g_ed, sh


def stage_model(out=OUT):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import ndtr

    from lumen.core.types import ClutterCtx, Lights, SensorPose, TargetPhys
    from lumen.phys import lidar as LJ
    from lumen.phys import medium as PM
    from lumen.sense.medium_jax import air

    D2R = math.pi / 180.0
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    medK = lambda VK: air(f32(1.0 / VK), 0, f32(0.0))          # lumen medium at Koschmieder visibility VK
    medM = lambda Vm: medK(PM.vis_koschmieder_from_mor(Vm))     # chamber MOR visibility -> same beta
    assert abs(PM.MOR_TO_KOSCHMIEDER - MOR_TO_K) < 1e-9
    I3 = jnp.eye(3, dtype=jnp.float32)
    rs = _ring_spec(out)

    def hdl64(**kw):   # HDL64-S3D: rings / az step from STF data; 10 % at 50 m (Bijelic 2018 Tab. I), p_cal 0.5 ASSUMED
        el, az = rs["hdl64"]
        kw.setdefault("return_mode", 1)
        return LJ._spec(el * D2R, az, 10.0, 2e-3, 2e-3, 5e-3, 5e-3, 50.0, 0.10, 0.5, 0.02, 0.02, 0.0, 60.0, 0.9,
                        120.0, 1e-4, **kw)

    def vlp32(**kw):   # VLP-32C: rings / az from data; 120 m (STF paper) at rho_cal 0.8 ASSUMED (as lumen VLP-16), VLP-16 optics
        el, az = rs["vlp32"]
        kw.setdefault("return_mode", 1)
        return LJ._spec(el * D2R, az, 10.0, 3e-3, 1.5e-3, 12.4e-3, 9.5e-3, 120.0, 0.8, 0.5, 0.03, 0.03, 0.0, 10.0, 1.0,
                        200.0, 1e-4, **kw)

    pc = jax.jit(LJ.point_clutter)
    cd = jax.jit(LJ.clutter_density)
    ctx = lambda rain=0.0: ClutterCtx(f32(0.0), f32(rain), f32(jnp.inf), f32(-27.0), f32(0.0), f32(0.0))
    rgrid = np.round(np.arange(0.905, 30.0, 0.01), 3)
    rg = jnp.asarray(rgrid, jnp.float32)

    def shot_pdf(spec, med, h, rain=0.0):
        """medium-only return per shot: pdf over range (per m) and P_any."""
        pose = SensorPose(jnp.array([0.0, 0.0, h], jnp.float32), I3)
        lam = np.asarray(pc(spec, pose, med, ctx(rain), rg)[0])
        pdf = lam * 2 * math.pi * rgrid / float(LJ._shots_per_frame(spec))
        return pdf

    def stats(r, w, lo=1.6):
        m = r >= lo
        r, w = r[m], np.clip(w[m], 0, None)
        tot = w.sum()
        if tot <= 0:
            return float("nan"), float("nan")
        c = np.cumsum(w) / tot
        return float(r[np.searchsorted(c, 0.5)]), float(r[np.searchsorted(c, 0.9)])

    # ============================================================ A. PAB fog halo (HDL64-S3D, CEREMA, V = MOR)
    cnt, r_ed, eh, ivv, g_ed, sh = _pab_agg(out)
    rc = 0.5 * (r_ed[1:] + r_ed[:-1])
    fogs = [f"fog{v}" for v in range(20, 101, 5)]
    data_rows, model_rows = [], []
    halo_data = {}
    for light in ("day", "night"):
        base = eh[(light, "clear")]
        s_clear = cnt[(light, "clear")][1]
        for c in fogs + ["rain15", "rain55"]:
            ex = np.clip(eh[(light, c)] - base, 0, None)
            pdf = np.where(ivv > 50, ex / np.maximum(ivv, 1.0) / 0.1, 0.0)        # per in-view shot per m
            m_vis = (rc >= 1.6) & (rc < 10.0)
            p_vis = float(np.sum(pdf[m_vis]) * 0.1)
            r50, r90 = stats(rc, pdf)
            f_far = float(np.sum(pdf[(rc >= 3.0) & (rc < 10)]) * 0.1) / max(p_vis, 1e-9)
            s = cnt[(light, c)][1] / s_clear
            halo_data[(light, c)] = pdf
            data_rows.append([light, c, round(s, 3), round(p_vis, 4), round(r50, 2), round(r90, 2), round(f_far, 3),
                              round(cnt[(light, c)][2] - cnt[(light, "clear")][2], 1)])
    _w(os.path.join(out, "lidar_stf_model_pab_halo_data.csv"), data_rows,
       ["light", "cond", "scene_survival_vs_clear", "fog_return_per_inview_shot_1.6_10m", "halo_r50_m_ge1.6",
        "halo_r90_m_ge1.6", "frac_of_visible_halo_beyond_3m", "excess_early_pts_per_frame"])
    surv = {(r[0], r[1]): r[2] for r in data_rows}
    h_pab = 1.656                                               # body z 1.306 + base_link->body 0.35 (calib tf)
    for mode in (1, 0):
        for eta in (0.75, 1.0):
            for rfo in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 12.0, 15.0):
                spec = hdl64(return_mode=mode, r_full_ovl=rfo, eta_ext=eta)
                for conv in ("MOR", "asK"):
                    for V in (20, 25, 30, 40, 50, 60, 80, 100):
                        med = medM(V) if conv == "MOR" else medK(V)
                        pdf = shot_pdf(spec, med, h_pab)
                        p_any = float(np.sum(pdf) * 0.01)
                        sv = 0.5 * (surv[("day", f"fog{V}")] + surv[("night", f"fog{V}")])
                        m_vis = (rgrid >= 1.6) & (rgrid < 10.0)
                        p_vis = float(np.sum(pdf[m_vis]) * 0.01) * (1 - sv)
                        r50, r90 = stats(rgrid, pdf)
                        f_far = float(np.sum(pdf[(rgrid >= 3.0) & (rgrid < 10)]) * 0.01) / max(np.sum(pdf[m_vis]) * 0.01, 1e-12)
                        model_rows.append(["Last" if mode else "Strongest", eta, rfo, conv, V, round(p_any, 4),
                                           round(p_vis, 4), round(r50, 2), round(r90, 2), round(f_far, 3)])
    _w(os.path.join(out, "lidar_stf_model_pab_halo_model.csv"), model_rows,
       ["mode", "eta_ext", "r_full_ovl", "V_convention", "V_mor_m", "p_any_per_shot", "visible_fog_return_per_shot_1.6_10m_x(1-surv)",
        "halo_r50_m_ge1.6", "halo_r90_m_ge1.6", "frac_of_visible_halo_beyond_3m"])
    # fit score per (mode, eta, rfo, conv): mean |log ratio| of visible fog-return rate + |dr50| + |dr90| over V
    dday = {r[1]: r for r in data_rows if r[0] == "day"}
    dn = {r[1]: r for r in data_rows if r[0] == "night"}
    score = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0, 0.0])
    for m in model_rows:
        key = tuple(m[:4])
        c = f"fog{m[4]}"
        dv = 0.5 * (dday[c][3] + dn[c][3])
        d50 = 0.5 * (dday[c][4] + dn[c][4])
        d90 = 0.5 * (dday[c][5] + dn[c][5])
        dfar = 0.5 * (dday[c][6] + dn[c][6])
        surv_v = 0.5 * (dday[c][2] + dn[c][2])
        sc = score[key]
        sc[0] += abs(math.log(max(m[6], 1e-4) / max(dv, 1e-4)))
        sc[1] += abs(m[7] - d50) if m[7] == m[7] else 5.0
        sc[2] += abs(m[8] - d90) if m[8] == m[8] else 5.0
        sc[3] += abs(m[9] - dfar)
        sc[4] += 1
        sc[5] += abs(m[5] - (1.0 - surv_v))
    srows = [list(k) + [round(v[0] / v[4], 3), round(v[1] / v[4], 2), round(v[2] / v[4], 2), round(v[3] / v[4], 3),
                        round(v[5] / v[4], 3)] for k, v in score.items()]
    srows.sort(key=lambda r: r[5] + r[6])
    _w(os.path.join(out, "lidar_stf_model_pab_halo_fit.csv"), srows,
       ["mode", "eta_ext", "r_full_ovl", "V_convention", "mean_abs_log_ratio_visible_rate", "mean_abs_err_r50_m",
        "mean_abs_err_r90_m", "mean_abs_err_frac_beyond_3m", "mean_abs_err_p_any_vs_1_minus_survival"])

    # ============================================================ B. PAB scene survival vs V (target points)
    s_rows = []
    for light in ("day", "night"):
        s0 = sh[(light, "clear")]
        for c in fogs + ["rain15", "rain55"]:
            v = sh[(light, c)] / np.maximum(s0, 1e-9)
            for j in range(len(g_ed) - 1):
                if s0[j] >= 50:
                    s_rows.append(["data", light, c, "", "", "data", g_ed[j] + 1.0, round(float(v[j]), 3)])
    margin = jax.jit(LJ.ln_margin)
    for mode in (1, 0):
        for eta in (0.75, 1.0):
            for rho in (0.05, 0.1, 0.3, 0.9):
              for rfo in (3.0, 12.0):
                spec = hdl64(return_mode=mode, eta_ext=eta, r_full_ovl=rfo)
                for V in range(20, 101, 5):
                    for conv in (f"MOR rfo{rfo:g}",):
                        med = medM(V)
                        a = LJ.eff_ext(spec, med.c_nir)
                        mc = LJ.medium_ctx(spec, a, med.beta_pi_nir)
                        cl = medK(20000.0)
                        a0 = LJ.eff_ext(spec, cl.c_nir)
                        mc0 = LJ.medium_ctx(spec, a0, cl.beta_pi_nir)
                        for rr in (7.0, 11.0, 15.0, 19.0, 23.0, 27.0):
                            p = float(ndtr(margin(spec, f32(rr), f32(math.log(rho)), a, med.beta_pi_nir, f32(1.0), mc) / spec.sigma_ln))
                            p0 = float(ndtr(margin(spec, f32(rr), f32(math.log(rho)), a0, cl.beta_pi_nir, f32(1.0), mc0) / spec.sigma_ln))
                            s_rows.append(["model", "Last" if mode else "Strongest", f"fog{V}", eta, rho, conv, rr,
                                           round(p / max(p0, 1e-9), 3)])
                            if eta == 1.0 and rfo == 12.0:      # + range-independent survival (new default model)
                                sv_ = float(LJ.fog_survival(med.c_nir))
                                spec10 = hdl64(return_mode=mode, eta_ext=1.0, r_full_ovl=10.0)
                                mc10 = LJ.medium_ctx(spec10, a, med.beta_pi_nir)
                                mc010 = LJ.medium_ctx(spec10, a0, cl.beta_pi_nir)
                                p10 = float(ndtr(margin(spec10, f32(rr), f32(math.log(rho)), a, med.beta_pi_nir, f32(1.0), mc10) / spec10.sigma_ln))
                                p010 = float(ndtr(margin(spec10, f32(rr), f32(math.log(rho)), a0, cl.beta_pi_nir, f32(1.0), mc010) / spec10.sigma_ln))
                                s_rows.append(["model", "Last" if mode else "Strongest", f"fog{V}", 1.0, rho,
                                               "MOR rfo10 x s(V)", rr, round(sv_ * p10 / max(p010, 1e-9), 3)])
    _w(os.path.join(out, "lidar_stf_model_pab_survival.csv"), s_rows,
       ["src", "light_or_mode", "cond", "eta_ext", "rho", "V_convention", "range_m", "survival_vs_clear"])

    # ============================================================ C. PAB rain (15 / 55 mm/h) vs the rain term
    r_rows = []
    for light in ("day", "night"):
        for c in ("rain15", "rain55"):
            d = next(r for r in data_rows if r[0] == light and r[1] == c)
            r_rows.append(["data", light, c, d[3], d[4], d[5], d[2]])
    for rr_mm in (15.0, 55.0):
        for rfo in (3.0, 12.0):
            pdf = shot_pdf(hdl64(r_full_ovl=rfo), medK(20000.0), h_pab, rain=rr_mm)
            r50, r90 = stats(rgrid, pdf)
            r_rows.append(["model", f"rfo{rfo:g} (either mode)", f"rain{int(rr_mm)}",
                           round(float(np.sum(pdf[(rgrid >= 1.6) & (rgrid < 10)]) * 0.01), 6), round(r50, 2),
                           round(r90, 2), ""])
    _w(os.path.join(out, "lidar_stf_model_pab_rain.csv"), r_rows,
       ["src", "light_or_mode", "cond", "rain_return_per_inview_shot_1.6_10m", "r50_m", "r90_m", "scene_survival"])

    # ============================================================ D. STF field: halo and false clusters per frame
    # HDL64 sessions split by the near-range artefact: whole recording sessions (any weather, clear included) carry
    # ~10^4 low-intensity (<= 30) returns within 3 m on all rings; other sessions have none. VLP-32C never shows it.
    fr = _read(os.path.join(out, "lidar_stf_frames.csv"))
    hk = [f"halo_{lo:g}_{hi:g}m" for lo, hi in HALO_BINS]
    keys = hk + ["n_free_3_6m"] + [f"clus_3_6m_k{k}" for k in KS] + [f"clus_3_15m_k{k}" for k in KS]
    grp = defaultdict(list)
    for x in fr:
        flag = "hdl_near_artefact" if (x["set"].startswith("lidar_hdl64") and float(x["halo_lt3m_int_le30"]) > 500) \
            else "clean"
        grp[(x["set"], flag, f"{x['fog']}|{x['precip']}")].append([float(x[k]) for k in keys])
    f_rows = []
    for (s_, flag, cat), v in sorted(grp.items()):
        a = np.array(v)
        f_rows.append(["data", s_, f"{cat} [{flag}]", len(v)] + [round(float(q), 2) for q in a.mean(0)])
    hs = float(np.median([float(x["lidar_h_m"]) for x in fr if x["set"].startswith("lidar_hdl64")]))
    hv = float(np.median([float(x["lidar_h_m"]) for x in fr if x["set"].startswith("lidar_vlp32")]))
    rgb = jnp.linspace(0.3, 20.0, 1971, dtype=jnp.float32)
    rgn = np.asarray(rgb)
    ring_area = 2 * math.pi * rgn * float(rgb[1] - rgb[0])
    # fraction of each horizontal-range circle outside the own-vehicle footprint used by the data stage
    th = np.linspace(-math.pi, math.pi, 3600, endpoint=False)
    outside = np.array([np.mean(~((r * np.cos(th) > -2.75) & (r * np.cos(th) < 3.0) & (np.abs(r * np.sin(th)) < 1.3)))
                        for r in rgn])
    for sname, mk, h in (("lidar_hdl64", hdl64, hs), ("lidar_vlp32", vlp32, hv)):
        for rfo in (1.0, 3.0, 5.0, 8.0, 10.0, 12.0):
            for VK in (30.0, 50.0, 100.0, 150.0, 200.0, 300.0, 1000.0, 20000.0):
                pose = SensorPose(jnp.array([0.0, 0.0, h], jnp.float32), I3)
                vol = np.asarray(pc(mk(r_full_ovl=rfo), pose, medK(VK), ctx(), rgb)[0]) * ring_area * outside
                row = ["model", f"{sname} (either mode)", f"V_K={VK:g} rfo={rfo:g}", ""]
                row += [round(float(vol[(rgn >= lo) & (rgn < hi)].sum()), 1) for lo, hi in HALO_BINS]
                row += [round(float(vol[(rgn >= 3.0) & (rgn < 6.0)].sum()), 1)]
                for lo, hi in ((3.0, 6.0), (3.0, 15.0)):
                    for k in KS:
                        dens = np.asarray(cd(mk(r_full_ovl=rfo, k_min=k), pose, medK(VK), ctx(), rgb))
                        row.append(round(float((dens * ring_area)[(rgn >= lo) & (rgn < hi)].sum()), 3))
                f_rows.append(row)
    _w(os.path.join(out, "lidar_stf_model_field_clutter.csv"), f_rows, ["src", "set", "cat_or_model", "frames"] + keys)

    # ============================================================ E. STF field: points on labelled objects vs range
    # unoccluded, untruncated cars / pedestrians only; the model target uses the median apparent width (footprint
    # extent across the line of sight) and height of the clear-weather objects in the same range bin.
    ob = _read(os.path.join(out, "lidar_stf_objects.csv"))
    bins = [0, 10, 20, 30, 40, 50, 60, 80]
    o_rows = []
    og = defaultdict(list)
    geo = defaultdict(list)
    for x in ob:
        cls = {"PassengerCar": "car", "Pedestrian": "ped"}.get(x["cls"])
        if cls is None or float(x.get("occlusion", 0) or 0) > 0 or float(x.get("truncated", 0) or 0) > 0:
            continue
        j = int(np.searchsorted(bins, float(x["range_h_m"]), "right") - 1)
        if 0 <= j < len(bins) - 1:
            cat = f"{x['fog']}|{x['precip']}"
            og[(x["set"], cat, cls, j)].append(int(x["pts_in_box"]))
            if cat == "no|none" and x["set"].endswith("last"):
                geo[(x["set"].split("_")[1], cls, j)].append((float(x["apparent_width_m"]), float(x["h"])))
    for (s_, cat, cls, j), v in sorted(og.items()):
        a = np.array(v)
        o_rows.append(["data", s_, cat, cls, bins[j], bins[j + 1], len(a), float(np.median(a)), round(float(a.mean()), 1),
                       round(float((a >= 3).mean()), 3), round(float((a >= 10).mean()), 3), round(float((a == 0).mean()), 3)])
    LIGHTS = Lights(jnp.zeros((1, 3)), jnp.array([[1.0, 0, 0]]), jnp.zeros(1), jnp.zeros(1), jnp.ones(1),
                    jnp.zeros(1, jnp.int32), jnp.zeros(1))
    cap = jax.jit(LJ.capability)

    def tphys(w, h, rho):
        return TargetPhys(f32(w), f32(h), jnp.full(3, 0.5), f32(rho), f32(0.0), f32(-15.0), f32(0.0),
                          jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    for sname, mk, h in (("lidar_hdl64", hdl64, hs), ("lidar_vlp32", vlp32, hv)):
        for cls, dflt in (("car", (2.5, 1.5)), ("ped", (0.6, 1.7))):
            for rho in (0.1, 0.3, 0.6):
                for VK in (50.0, 100.0, 300.0, 1000.0, 20000.0):
                    for mode in (0, 1):
                        spec = mk(return_mode=mode, k_min=3)
                        spec10 = mk(return_mode=mode, k_min=10)
                        for j in range(len(bins) - 1):
                            g_ = geo.get((sname.split("_")[1], cls, j))
                            w, ht = (float(np.median([q[0] for q in g_])), float(np.median([q[1] for q in g_]))) \
                                if g_ and len(g_) >= 5 else dflt
                            rr = 0.5 * (bins[j] + bins[j + 1])
                            pose = SensorPose(jnp.array([0.0, 0.0, h], jnp.float32), I3)
                            x_ = jnp.array([rr, 0.0, 0.5 * ht], jnp.float32)
                            c = cap(spec, pose, LIGHTS, jnp.zeros(1), x_, tphys(w, ht, rho), medK(VK))
                            c10 = cap(spec10, pose, LIGHTS, jnp.zeros(1), x_, tphys(w, ht, rho), medK(VK))
                            o_rows.append(["model", f"{sname}_{'last' if mode else 'strongest'}", f"V_K={VK:g}", cls,
                                           bins[j], bins[j + 1], f"rho={rho} w={w:.2f} h={ht:.2f}",
                                           round(float(c.n_px), 1), round(float(c.n_px), 1), round(float(c.p_det), 3),
                                           round(float(c10.p_det), 3), ""])
    # silhouette fill: clear-air data / solid-cylinder model (rho 0.3, Last, k 3) median points at 10-30 m
    fill_rows, fill_fit = [], {}
    for st in ("lidar_hdl64_last", "lidar_vlp32_last"):
        for cls in ("car", "ped"):
            rats = []
            for lo in (10, 20):
                d_ = [r for r in o_rows if r[0] == "data" and r[1] == st and r[2] == "no|none" and r[3] == cls
                      and r[4] == lo]
                m_ = [r for r in o_rows if r[0] == "model" and r[1] == st and r[2] == "V_K=20000" and r[3] == cls
                      and r[4] == lo and r[6].startswith("rho=0.3")]
                if d_ and m_ and m_[0][7] > 0:
                    rats.append(d_[0][7] / m_[0][7])
                    fill_rows.append([st, cls, lo, lo + 10, d_[0][6], d_[0][7], m_[0][7], round(rats[-1], 3)])
            fill_fit[(st, cls)] = float(np.mean(rats)) if rats else 1.0
    _w(os.path.join(out, "lidar_stf_model_fill.csv"), fill_rows,
       ["set", "cls", "r_lo", "r_hi", "n_objects", "data_median_pts_clear", "model_solid_rho0.3", "fill_ratio"])
    f_person = float(LJ.SILHOUETTE_FILL[3])
    for sname, mk, h in (("lidar_hdl64", hdl64, hs), ("lidar_vlp32", vlp32, hv)):
        for cls, dflt in (("car", (2.5, 1.5)), ("ped", (0.6, 1.7))):
            fs = f_person if cls == "ped" else fill_fit[(sname + "_last", "car")]
            for VK in (100.0, 300.0, 1000.0, 20000.0):
                spec = mk(return_mode=1, k_min=3)
                spec10 = mk(return_mode=1, k_min=10)
                for j in range(len(bins) - 1):
                    g_ = geo.get((sname.split("_")[1], cls, j))
                    w, ht = (float(np.median([q[0] for q in g_])), float(np.median([q[1] for q in g_]))) \
                        if g_ and len(g_) >= 5 else dflt
                    rr = 0.5 * (bins[j] + bins[j + 1])
                    pose = SensorPose(jnp.array([0.0, 0.0, h], jnp.float32), I3)
                    x_ = jnp.array([rr, 0.0, 0.5 * ht], jnp.float32)
                    c = cap(spec, pose, LIGHTS, jnp.zeros(1), x_, tphys(w, ht, 0.3), medK(VK), f32(fs))
                    c10 = cap(spec10, pose, LIGHTS, jnp.zeros(1), x_, tphys(w, ht, 0.3), medK(VK), f32(fs))
                    o_rows.append(["model_fill", f"{sname}_last", f"V_K={VK:g}", cls, bins[j], bins[j + 1],
                                   f"rho=0.3 w={w:.2f} h={ht:.2f} f_sil={fs:.2f}", round(float(c.n_px), 1),
                                   round(float(c.n_px), 1), round(float(c.p_det), 3), round(float(c10.p_det), 3), ""])
    _w(os.path.join(out, "lidar_stf_model_objects.csv"), o_rows,
       ["src", "set", "cat_or_V", "cls", "r_lo", "r_hi", "n_or_target", "median_pts", "mean_pts_model_is_mean",
        "P_ge3", "P_ge10", "P_zero"])
    _plot_objects(out, o_rows)
    # ============================================================ F. W7's chamber fits redone with V = MOR (beta = 3.0 / V)
    from lumen.checks.lidar_maritime import BIJELIC_FIG7, JOKELA_V, JOKELA_VLP16
    from jax.scipy.special import ndtri

    def r_at(spec, rho, med, a=0.5, p0=0.5):
        ae = LJ.eff_ext(spec, med.c_nir)
        mc = LJ.medium_ctx(spec, ae, med.beta_pi_nir)
        rgr = jnp.arange(0.3, 130.0, 0.05, dtype=jnp.float32)
        mm = margin(spec, rgr, f32(math.log(rho)), ae, med.beta_pi_nir, LJ.fill_square(spec, rgr, a), mc)
        ok = np.asarray(mm >= float(spec.sigma_ln) * float(ndtri(p0)))
        return float(rgr[np.max(np.where(ok)[0])]) if ok.any() else 0.0

    j_rows = []
    for conv in ("asK", "MOR"):
        for eta in (0.6, 0.75, 0.9, 1.0):
            for rc_ in (0.1, 0.8):
                for rfo in (3.0, 12.0):
                    spec = LJ.vlp16(rho_cal=rc_, eta_ext=eta, r_full_ovl=rfo)
                    hits, firsts = 0, []
                    for rho, rng, vd in JOKELA_VLP16:
                        vs = [V for V in JOKELA_V if not (rng > 20 and V < 20)]
                        first = next((V for V in vs if r_at(spec, rho, medM(V) if conv == "MOR" else medK(V)) >= rng),
                                     None)
                        firsts.append(first)
                        hits += first == vd
                    hspec = hdl64(eta_ext=eta, r_full_ovl=rfo)
                    b = [round(r_at(hspec, 0.9, medM(V) if conv == "MOR" else medK(V)), 1)
                         for V, _ in BIJELIC_FIG7["HDL64-S3D last"]]
                    j_rows.append([conv, eta, rc_, rfo, hits, " ".join(str(x) for x in firsts), " ".join(str(x) for x in b)])
    _w(os.path.join(out, "lidar_stf_model_chamber_refit.csv"), j_rows,
       ["V_convention", "eta_ext", "vlp16_rho_cal", "r_full_ovl", "jokela_matches_of6", "jokela_first_V_per_case",
        "hdl64_r50_90pct_at_bijelic_fig7_V (meas 8.6 16.8 21.6 24.1)"])
    # ============================================================ G. consequence for lumen's ASV lidar (vlp16(), h 1 m)
    # analytic false clusters (clutter_density, integrated as lumen/sense/measure.py does: NR_GRID log bins from the
    # crop) and a brute-force check of the clustering rule: Monte Carlo looks of the model's own point process
    # (independent shots, the volume term's per-shot P_any and range pdf, 2-D Euclidean clustering `_clusters`).
    from jax.scipy.special import gammaincc

    from lumen.sense.measure import NF, NR_GRID
    p1 = SensorPose(jnp.array([0.0, 0.0, 1.0], jnp.float32), I3)
    rg2 = jnp.linspace(0.3, 131.0, 13071, dtype=jnp.float32)
    rg2n = np.asarray(rg2)
    ring2 = 2 * math.pi * rg2n * float(rg2[1] - rg2[0])

    def mc360(spec, med, n_look=4, seed=0, ks=(3, 10)):
        rng = np.random.default_rng(seed)
        rq = np.arange(0.905, 60.0, 0.01)
        nsh = float(LJ._shots_per_frame(spec))
        pdf = np.asarray(pc(spec, p1, med, ctx(), jnp.asarray(rq, jnp.float32))[0]) * 2 * math.pi * rq / nsh
        p_any = float(pdf.sum() * 0.01)
        if p_any < 1e-6:
            return [0.0] * len(ks)
        cdf = np.cumsum(pdf) / pdf.sum()
        nshot = int(round(nsh))
        res = np.zeros(len(ks))
        for _ in range(n_look):
            nh = rng.binomial(nshot, min(p_any, 1.0))
            rr = np.interp(rng.random(nh), cdf, rq)
            az = rng.random(nh) * 2 * math.pi          # azimuth step 0.2 deg << tol / r: continuous
            keep = rr >= CROP
            xy = np.stack([rr[keep] * np.cos(az[keep]), rr[keep] * np.sin(az[keep])], 1)
            sz = _clusters(xy)
            res += [(sz >= k).sum() for k in ks]
        return list(res / n_look)

    g_rows = []
    for rfo in (3.0, 8.0, 10.0, 12.0):
        for eta in (0.75, 1.0):
            spec = LJ.vlp16(r_full_ovl=rfo, eta_ext=eta)
            spec10 = LJ.vlp16(r_full_ovl=rfo, eta_ext=eta, k_min=10)
            for VK in (15.0, 30.0, 44.0, 65.0, 100.0, 150.0, 200.0, 300.0, 1000.0, 20000.0):
                vol = np.asarray(pc(spec, p1, medK(VK), ctx(), rg2)[0]) * ring2
                tot = float(vol.sum())
                fc = np.asarray(cd(spec, p1, medK(VK), ctx(), rg2)) * ring2
                fc10 = np.asarray(cd(spec10, p1, medK(VK), ctx(), rg2)) * ring2
                r0 = max(float(spec.r_blank), CROP)
                r = r0 * (float(spec.r_max) / r0) ** jnp.linspace(0.0, 1.0, NR_GRID + 1)
                rcn, dd_ = 0.5 * (r[1:] + r[:-1]), r[1:] - r[:-1]
                lam = float(jnp.sum(cd(spec, p1, medK(VK), ctx(), rcn) * 2 * math.pi * rcn * dd_))
                p_cap = 1.0 - float(gammaincc(NF + 1.0, lam)) if lam > 0 else 0.0
                r50, r90 = stats(rg2n, vol / max(tot, 1e-12), lo=0.0) if tot > 1e-6 else (float("nan"), float("nan"))
                mc = mc360(spec, medK(VK)) if (rfo, eta) in ((3.0, 0.75), (10.0, 1.0)) else ["", ""]
                g_rows.append([rfo, eta, VK, round(tot), round(tot / float(LJ._shots_per_frame(spec)), 3), round(r50, 2),
                               round(r90, 2), round(float(vol[rg2n >= CROP].sum())), round(float(fc[rg2n >= CROP].sum()), 2),
                               round(float(fc10[rg2n >= CROP].sum()), 2), round(lam, 2), round(p_cap, 3)]
                              + [round(v, 2) if v != "" else "" for v in mc])
    _w(os.path.join(out, "lidar_stf_model_asv_vlp16_fog.csv"), g_rows,
       ["r_full_ovl", "eta_ext", "V_K_m", "fog_pts_per_look", "p_any_per_shot", "halo_r50_m", "halo_r90_m",
        "fog_pts_beyond_3m", "fc_per_look_beyond_3m_k3", "fc_per_look_beyond_3m_k10", "sim_log48bin_fc_per_look_crop3",
        "p_nf8_cap_binds", "mc_point_process_clusters_k3", "mc_point_process_clusters_k10"])

    # ============================================================ H. per-shot fog-return pdf for the PAB Monte Carlo
    # (stage `pabclus` draws the model's fog points on the PAB in-view shots and clusters them like the data)
    h_rows = []
    for tag, rfo, eta in (("before_rfo3_eta0.75", 3.0, 0.75), ("after_rfo10_eta1", 10.0, 1.0)):
        for V in range(20, 101, 5):
            pdf = shot_pdf(hdl64(r_full_ovl=rfo, eta_ext=eta), medM(V), h_pab)
            sv_ = round(float(LJ.fog_survival(medM(V).c_nir)), 4)
            for j in range(0, len(rgrid), 2):
                if pdf[j] > 1e-7:
                    h_rows.append([tag, V, rgrid[j], f"{pdf[j]:.6g}", sv_])
    _w(os.path.join(out, "lidar_stf_model_pab_shot_pdf.csv"), h_rows,
       ["model", "V_mor", "r_m", "pdf_per_m", "fog_survival_model"])
    _plots(out, halo_data, rc, rgrid, shot_pdf, hdl64, medM, h_pab, s_rows, surv)


def _plots(out, halo_data, rc, rgrid, shot_pdf, hdl64, medM, h_pab, s_rows, surv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(17, 4), sharey=False)
    for ax, V in zip(axs, (20, 30, 50, 100)):
        d = 0.5 * (halo_data[("day", f"fog{V}")] + halo_data[("night", f"fog{V}")])
        m = rc >= 1.7
        ax.step(rc[m], d[m], where="mid", color="k", label="PAB HDL64 data (excess over clear)")
        for rfo, col in ((1.0, "C0"), (3.0, "C1"), (8.0, "C2"), (12.0, "C3")):
            p = shot_pdf(hdl64(r_full_ovl=rfo, eta_ext=1.0), medM(V), h_pab)
            p = p * (1.0 - 0.5 * (surv[("day", f"fog{V}")] + surv[("night", f"fog{V}")]))
            ax.plot(rgrid[rgrid >= 1.6], p[rgrid >= 1.6], color=col, label=f"model x (1 - scene surv.), r_full_ovl {rfo:g} m")
        ax.set_xlim(1.5, 10)
        ax.set_title(f"CEREMA fog, MOR V = {V} m")
        ax.set_xlabel("lidar range (m)")
    axs[0].set_ylabel("fog returns per shot per m")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "lidar_stf_pab_halo.png"), dpi=110)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, rr in zip(axs, ((7.0, 11.0), (23.0, 27.0))):
        for light, ls in (("day", "-"), ("night", "--")):
            xs, ys = [], []
            for V in range(20, 101, 5):
                v = [r[7] for r in s_rows if r[0] == "data" and r[1] == light and r[2] == f"fog{V}" and r[6] in rr]
                if v:
                    xs.append(V)
                    ys.append(np.mean(v))
            ax.plot(xs, ys, "k" + ls, marker="o", label=f"PAB data {light}")
        for rho, col in ((0.05, "C0"), (0.1, "C1"), (0.3, "C2"), (0.9, "C3")):
            for mode, ls in (("Last", "-"), ("Strongest", ":")):
                xs = list(range(20, 101, 5))
                ys = [np.mean([r[7] for r in s_rows if r[0] == "model" and r[1] == mode and r[2] == f"fog{V}"
                               and r[3] == 1.0 and r[4] == rho and r[5] == "MOR rfo3" and r[6] in rr]) for V in xs]
                ax.plot(xs, ys, color=col, ls=ls, label=f"model {mode} rho {rho}" if ax is axs[0] else None)
        ax.set_title(f"scene-point survival vs clear, range {rr[0] - 2:g}-{rr[1] + 2:g} m")
        ax.set_xlabel("MOR visibility (m)")
        ax.set_ylim(0, 1.05)
    axs[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "lidar_stf_pab_survival.png"), dpi=110)
    plt.close(fig)


def _plot_objects(out, o_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, (st, cls) in zip(axs, (("lidar_hdl64_last", "car"), ("lidar_vlp32_last", "car"), ("lidar_vlp32_last", "ped"))):
        for cat, col in (("no|none", "k"), ("light|none", "C0"), ("dense|none", "C3"), ("no|heavysnow", "C2")):
            rr = [r for r in o_rows if r[0] == "data" and r[1] == st and r[2] == cat and r[3] == cls and r[6] >= 5]
            ax.plot([0.5 * (r[4] + r[5]) for r in rr], [max(r[7], 0.5) for r in rr], "o-", color=col,
                    label=f"STF {cat} (median, unoccluded)")
        for VK, ls in ((20000.0, "-"), (300.0, "--"), (100.0, ":")):
            rr = [r for r in o_rows if r[0] == "model" and r[1] == st and r[2] == f"V_K={VK:g}" and r[3] == cls
                  and r[6].startswith("rho=0.3")]
            ax.plot([0.5 * (r[4] + r[5]) for r in rr], [max(r[7], 0.5) for r in rr], color="C1", ls=ls,
                    label=f"model rho 0.3, V_K {VK:g} m")
        ax.set_yscale("log")
        ax.set_title(f"{st.replace('lidar_', '')}: points on {cls}")
        ax.set_xlabel("horizontal range (m)")
    axs[0].set_ylabel("points per object per scan")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "lidar_stf_objects.png"), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("stf", "pab", "model", "pabclus", "perc"))
    ap.add_argument("--pdf", default=os.path.join(OUT, "lidar_stf_model_pab_shot_pdf.csv"))
    ap.add_argument("--data", default="/data/lumen/stf")
    ap.add_argument("--rings", default=os.path.join(OUT, "lidar_stf_rings.csv"))
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()
    if a.stage == "stf":
        stage_stf(a.data, max_frames=a.max_frames)
    elif a.stage == "pab":
        stage_pab(a.data, a.rings)
    elif a.stage == "pabclus":
        stage_pabclus(a.data, a.rings, a.pdf)
    elif a.stage == "perc":
        stage_perc()
    else:
        stage_model()


if __name__ == "__main__":
    main()
