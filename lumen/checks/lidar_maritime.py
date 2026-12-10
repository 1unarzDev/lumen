"""Real-data check of lumen/phys/lidar.py: small floating objects, water-surface returns, fog.

Data (all public, no request form; see docs/knowledge/CHECK_lidar_maritime.md):
  * Pohang Canal dataset (Chung et al., IJRR 2023), AWS Open Data bucket s3://pohang-canal-dataset (anonymous
    read): pohang00 lidar_front (Ouster OS1-64 gen1, 33.2 deg VFOV, 2048 x 10 Hz, bow, ~level) and lidar_port /
    lidar_starboard (OS1-32 gen1, tilted 30 deg down), extrinsics, AHRS. A strided subset of frames is read through
    HTTP range requests on the zip members (no full download). Point layout per lumen: 28 B/point
    (x, y, z, intensity f4; t u4; refl u2; ambient u2; range u4), row-major by ring; only x, y, z are used.
  * SeePerSea sample sequences (Jeong et al., IEEE T-FR 2025; github.com/dartmouthrobotics/SeePerSea, public Google
    Drive sample, CC BY-NC-SA 4.0): Ouster OS1-64 gen2 (45 deg VFOV, 1024 x 10 Hz) on Catabot ASVs, organised
    64 x 1024 ascii PCD, 3-D boxes for buoys/ships/other.
  * Published fog-chamber measurements, digitised from the vector graphics of the papers (PyMuPDF path extraction,
    see `digitised_*` constants): Jokela, Kutila, Pyykonen, Appl. Sci. 9:2341 (2019) Figs 4-9 (VLP-16, CEREMA);
    Bijelic, Gruber, Ritter, IEEE IV 2018 (arXiv 1912.03251) Figs 7-8 (HDL-64 S2/S3D, CEREMA); Carballo et al.,
    LIBRE, IEEE IV 2020 (arXiv 2003.06129) Fig 7 (clear-air points on A0 targets vs range, VLP-16 and OS1-64).

Stages:
  pohang     <data>/pohang_subset   -> results/real/lidar_pohang_*.csv          (numpy only; run with python -I)
  seepersea  <data>/seepersea_sample -> results/real/lidar_seepersea_*.csv      (numpy only; run with python -I)
  model      reads only the CSVs above + digitised constants -> results/real/lidar_model_*.csv and PNGs

Usage:
  .venv/bin/python -I -m lumen.checks.lidar_maritime pohang --data .tmp/data/pohang_subset/pohang00
  .venv/bin/python -I -m lumen.checks.lidar_maritime seepersea --data .tmp/data/seepersea_sample
  JAX_PLATFORMS=cpu .venv/bin/python -I -m lumen.checks.lidar_maritime model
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

# =================================================================================================== digitised data
# Jokela et al. 2019, VLP-16 in the CEREMA chamber, small-droplet fog, 0.5 x 0.5 m calibrated plates, factory
# settings (VLP-16 factory return mode = Strongest). Figs 4-9 plot the range std of target points; a marker on the
# zero line = no target points. Value: lowest tested visibility (m) at which the VLP-16 had target points
# (grid 10, 15, 20, 25, 30, 40, 50 m; the 20.5 m runs start at 20 m). None = not detected up to 50 m (detected in clear).
JOKELA_VLP16 = [  # (reflectance, range m, first V detected)
    (0.90, 10.5, 15), (0.05, 10.5, 30), (0.90, 15.5, 25), (0.05, 15.5, 30), (0.90, 20.5, 40), (0.05, 20.5, None)]
JOKELA_V = (10, 15, 20, 25, 30, 40, 50)

# Bijelic et al. 2018 Fig 7: max viewing distance (last visible point) of a 90 % 0.5 x 0.5 m target vs visibility,
# advection fog; chamber end for the Velodynes ~24.5 m. (V m, dmax m)
BIJELIC_FIG7 = {
    "HDL64-S3D last": [(15.3, 8.6), (24.9, 16.8), (33.7, 21.6), (43.8, 24.1)],
    "HDL64-S2": [(10.7, 5.1), (23.1, 11.8), (26.9, 15.0), (36.4, 18.7), (42.1, 20.0)],
}
# Bijelic Fig 8: mean points per 0.25 m depth bin (100 frames, HDL64-S3D, advection fog, auto power, noise 24),
# bins from 1.5 m ahead of the car; listed 1.5..6.0 m. Legend colours: grey = clear, dark red = 'V ~ 35 m',
# blue = 'V ~ 15 m'. NOTE: the dark-red curve has no returns beyond 3.5 m although Fig 7 gives dmax ~ 21 m at V = 34 m;
# the blue curve keeps targets to ~11 m, consistent with Fig 7 at V = 15 m. The dark-red label is therefore doubtful
# (it behaves like denser fog); it is kept but only the blue curve is used quantitatively.
BIJELIC_FIG8_X = [1.5 + 0.25 * k for k in range(19)]
BIJELIC_FIG8 = {
    ("clear", "last"): [1, 1, 60, 228, 143, 1034, 1679, 1808, 2519, 2430, 1717, 1895, 1561, 1794, 1424, 1232, 1145, 991, 793],
    ("V15", "last"): [4, 270, 361, 391, 806, 1392, 1740, 2125, 2619, 2274, 1368, 1213, 822, 464, 472, 378, 324, 221, 139],
    ("V15", "strongest"): [25, 631, 1146, 1155, 887, 1593, 1446, 1733, 2099, 1595, 840, 803, 527, 291, 291, 273, 221, 158, 94],
    ("V35?", "last"): [450, 648, 1085, 637, 462, 423, 383, 411, 122, 5, 2, 1, 10, 1, 19, 16, 9, 7, 1],
    ("V35?", "strongest"): [487, 393, 372, 161, 73, 5, 6, 78, 18, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1],
}
BIJELIC_FIG8_FAR = {  # sums over 4-11.5 m (target points beyond the fog halo)
    ("clear", "last"): None, ("V15", "last"): None, ("V15", "strongest"): None}
# LIBRE Fig 7: per-frame points on the three A0 targets (0.841 x 1.189 m each, side by side, 0.6-1.8 m above the
# ground: 10 % black velvet, white polyboard, 3M diamond-grade retroreflector), lidar ~2 m above ground, clear air.
LIBRE_R = [5, 10, 15, 20, 25, 35, 50, 65, 85, 100, 120, 140, 160, 180]
LIBRE = {
    "VLP-16 measured": [971, 238, 112, 55, 53.5, 18.2, 7.3, 5.1, 3.4, 2.7, 2.2, None, None, None],
    "VLP-16 expected": [1028, 226, 154, 78, 63, 22.8, 16.6, 13.1, 10.5, 9.1, 7.9, None, None, None],
    "OS1-64 measured": [1772, 426, 185, 89, 46, 36, 17.2, 15.0, 7.2, 5.0, 5.0, 4.3, 2.1, None],
    "OS1-64 expected": [2344, 603, 288, 154, 106, 64, 27.5, 21.7, 11.4, 9.9, 8.5, 3.7, 3.4, 3.1],
}
# SeePerSea paper (arXiv 2404.18411 Table): lidar points per labelled object, all sequences.
SEEPERSEA_PAPER = {"buoy": (11.0, 35.6, 2), "other": (15.8, 17.8, 8), "ship": (360.1, 1477.2, 37)}  # mean, sd, median


def _w(path, rows, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", path, len(rows), "rows")


# =================================================================================================== Pohang
PH_DT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<f4"), ("t", "<u4"), ("refl", "<u2"),
                  ("amb", "<u2"), ("rng", "<u4")])
PH_ROWS = {"front": 64, "port": 32, "starboard": 32}


def _rot_q(q):
    x, y, z, w = q  # Pohang stores [x, y, z, w] (front lidar = 180 deg about x: body z-down -> sensor z-up)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _roll_pitch(q):
    R = _rot_q(q)
    pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    return roll, pitch


def _R_rp(roll, pitch):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Ry @ Rx


def _load_ph(f, rows):
    a = np.fromfile(f, PH_DT)
    P = np.stack([a["x"], a["y"], a["z"]], -1).astype(np.float64).reshape(rows, -1, 3)
    return P


def stage_pohang(data, out=OUT, max_frames=None):
    ext = json.load(open(os.path.join(data, "calibration", "extrinsics.json")))
    ah = np.loadtxt(os.path.join(data, "navigation", "ahrs.txt"), usecols=(0, 1, 2, 3, 4))
    t_ah = ah[:, 0]
    sensors = {}
    for name in ("front", "port", "starboard"):
        fs = sorted(glob.glob(os.path.join(data, name, "*.bin")))[:max_frames]
        if not fs:
            continue
        rows = PH_ROWS[name]
        P = np.stack([_load_ph(f, rows) for f in fs])                          # [F, rows, cols, 3]
        t = np.array([int(os.path.basename(f)[:-4]) * 1e-9 for f in fs])
        r = np.linalg.norm(P, axis=-1)
        v = r > 0.05
        # per-cell sensor-frame direction (median of unit vectors over frames where valid)
        U = np.where(v[..., None], P / np.maximum(r, 1e-9)[..., None], np.nan)
        D = np.nanmedian(U, axis=0)
        D /= np.linalg.norm(D, axis=-1, keepdims=True)
        rr = np.where(v, r, np.nan)
        vf = v.mean(0)
        with np.errstate(all="ignore"):
            med = np.nanmedian(rr, 0)
            iqr = np.nanpercentile(rr, 75, 0) - np.nanpercentile(rr, 25, 0)
        # own boat (hull, cabin, rail, mast): cells returning a nearly constant range in most frames. The front
        # lidar at the bow sees the whole 7.9 m boat behind it, so the cut is 12 m, not the hull box.
        selfm = ((vf > 0.3) & (med < 4.0) & (iqr < 0.3)) | ((vf > 0.5) & (med < 12.0) & (iqr < 0.3))
        e = ext["lidar_" + name]
        Re, te = _rot_q(e["quaternion"]), np.array(e["translation"])
        k = np.clip(np.searchsorted(t_ah, t), 1, len(t_ah) - 1)
        rp = [_roll_pitch(ah[i, 1:5]) for i in k]
        sensors[name] = dict(P=P, v=v, D=D, self=selfm, Re=Re, te=te, rp=rp, t=t, files=fs)
        print(name, len(fs), "frames; self-mask cells", int(selfm.sum()), "of", selfm.size,
              "roll/pitch std deg", np.degrees(np.std(np.array(rp), 0)).round(2))

    def level(s, i):
        R = _R_rp(*s["rp"][i])
        return R @ s["Re"], R @ s["te"]

    # open-water frames: front lidar sees < 50 non-self points beyond 6 m more than 1 m above the mean water level
    # (water level itself estimated below; first pass uses the port/starboard near-hull return mode)
    zs = []
    for name in ("port", "starboard"):
        s = sensors.get(name)
        if s is None:
            continue
        for i in range(len(s["t"])):
            R, tt = level(s, i)
            m = s["v"][i] & ~s["self"]
            Q = s["P"][i][m] @ R.T + tt
            dh = np.hypot(Q[:, 0] - tt[0], Q[:, 1] - tt[1])
            zs.append(Q[(dh > 1.5) & (dh < 15.0), 2])
    zs = np.concatenate(zs)
    hst, edges = np.histogram(zs, bins=np.arange(-1.0, 3.0, 0.05))
    z_w = float(edges[np.argmax(hst)] + 0.025)
    print("water level (NED z, body origin) from near-hull returns:", round(z_w, 3))
    sf = sensors["front"]
    open_f = []
    for i in range(len(sf["t"])):
        R, tt = level(sf, i)
        m = sf["v"][i] & ~sf["self"]
        Q = sf["P"][i][m] @ R.T + tt
        rr = np.linalg.norm(Q - tt, axis=1)
        open_f.append(int(np.sum((rr > 6.0) & (Q[:, 2] < z_w - 1.0))) < 50)
    open_f = np.array(open_f)
    print("open-water front frames:", int(open_f.sum()), "of", len(open_f))

    def regime(t):
        j = int(np.argmin(np.abs(sf["t"] - t)))
        return "open" if open_f[j] else "canal_port"

    th_edges = np.arange(0.0, 91.0, 5.0)
    acc = defaultdict(lambda: np.zeros((2, len(th_edges) - 1)))
    frame_rows, dist_rows = [], []
    dh_bins = np.arange(0.0, 30.01, 0.5)
    dist_acc = defaultdict(lambda: np.zeros(len(dh_bins) - 1))
    for name, s in sensors.items():
        for i in range(len(s["t"])):
            R, tt = level(s, i)
            reg = regime(s["t"][i])
            Dl = s["D"] @ R.T                                                   # [rows, cols, 3] level frame
            dz = Dl[..., 2]
            h = z_w - tt[2]                                                     # sensor height above water (m)
            with np.errstate(all="ignore"):
                sl = np.where(dz > 1e-3, h / dz, np.inf)
            look = (~s["self"]) & np.isfinite(sl) & (sl > 1.0) & (sl < 60.0) & np.isfinite(dz)
            Pw = s["P"][i] @ R.T + tt
            rng = np.linalg.norm(s["P"][i], axis=-1)
            vi = s["v"][i]
            water = vi & (np.abs(Pw[..., 2] - z_w) < 0.35)
            blocked = vi & ~water & (rng < sl - 1.0)
            use = look & ~blocked
            th = np.degrees(np.arccos(np.clip(dz, -1, 1)))
            b = np.clip(np.digitize(th, th_edges) - 1, 0, len(th_edges) - 2)
            for kk in np.unique(b[use]):
                sel = use & (b == kk)
                acc[(name, reg)][0, kk] += sel.sum()
                acc[(name, reg)][1, kk] += (sel & water).sum()
            # water / spray points near the hull (all non-self points within 0.35 m of the water plane)
            wm = water & ~s["self"]
            dh = np.hypot(Pw[wm][:, 0] - tt[0], Pw[wm][:, 1] - tt[1])
            dist_acc[(name, reg)] += np.histogram(dh, dh_bins)[0]
            d90 = float(np.percentile(dh, 90)) if dh.size else float("nan")
            am = vi & ~s["self"] & (Pw[..., 2] < z_w - 0.35) & (Pw[..., 2] > z_w - 1.5)
            dha = np.hypot(Pw[am][:, 0] - tt[0], Pw[am][:, 1] - tt[1])
            n_above = int(np.sum(dha < 15.0))
            frame_rows.append([name, reg, os.path.basename(s["files"][i])[:-4], round(h, 3),
                               round(math.degrees(s["rp"][i][0]), 2), round(math.degrees(s["rp"][i][1]), 2),
                               int(wm.sum()), int(np.sum(dh < 3.0)), int(np.sum((dh >= 3.0) & (dh < 10.0))),
                               int(np.sum(dh >= 10.0)), round(d90, 2), int(use.sum()), n_above])
    _w(os.path.join(out, "lidar_pohang_frames.csv"), frame_rows,
       ["sensor", "regime", "t_ns", "h_m", "roll_deg", "pitch_deg", "n_water_pts", "n_lt3m", "n_3to10m", "n_ge10m",
        "d90_m", "n_water_beams", "n_above_water_0.35to1.5m_within15m"])
    rows = []
    for (name, reg), a in sorted(acc.items()):
        for kk in range(len(th_edges) - 1):
            if a[0, kk] > 0:
                rows.append([name, reg, th_edges[kk], th_edges[kk + 1], int(a[0, kk]), int(a[1, kk]),
                             a[1, kk] / a[0, kk]])
    _w(os.path.join(out, "lidar_pohang_water_returns.csv"), rows,
       ["sensor", "regime", "theta_lo_deg", "theta_hi_deg", "n_beams", "n_returns", "p_return"])
    rows = []
    for (name, reg), hcount in sorted(dist_acc.items()):
        nfr = sum(1 for r_ in frame_rows if r_[0] == name and r_[1] == reg)
        for kk in range(len(dh_bins) - 1):
            rows.append([name, reg, dh_bins[kk], dh_bins[kk + 1], hcount[kk] / max(nfr, 1)])
    _w(os.path.join(out, "lidar_pohang_water_dist.csv"), rows,
       ["sensor", "regime", "dh_lo_m", "dh_hi_m", "pts_per_frame"])
    meta = {"z_w_ned": z_w, "h_front": float(z_w - sensors["front"]["te"][2]),
            "h_port": float(z_w - sensors["port"]["te"][2]) if "port" in sensors else None,
            "n_open_front": int(open_f.sum()), "n_front": int(len(open_f))}
    json.dump(meta, open(os.path.join(out, "lidar_pohang_meta.json"), "w"), indent=1)
    print(meta)


# =================================================================================================== SeePerSea
def _load_pcd(f):
    with open(f) as fh:
        hdr = [next(fh) for _ in range(11)]
    w = int([l for l in hdr if l.startswith("WIDTH")][0].split()[1])
    h = int([l for l in hdr if l.startswith("HEIGHT")][0].split()[1])
    a = np.loadtxt(f, skiprows=11, dtype=np.float64)
    return a[:, :3].reshape(h, w, 3)


def stage_seepersea(data, out=OUT, stride=1):
    obj_rows, frame_rows = [], []
    th_edges = np.arange(0.0, 91.0, 5.0)
    acc = defaultdict(lambda: np.zeros((2, len(th_edges) - 1)))
    for seq in sorted(glob.glob(os.path.join(data, "*/"))):
        sname = os.path.basename(seq.rstrip("/"))
        fs = sorted(glob.glob(os.path.join(seq, "point_clouds", "*.pcd")))[::stride]
        for f in fs:
            fa = f.replace("point_clouds", "annotations").replace(".pcd", ".json")
            try:
                labs = json.load(open(fa)).get("labels", [])
            except (OSError, ValueError):       # test-split frames ship empty label files
                continue
            P = _load_pcd(f)
            r = np.linalg.norm(P, axis=-1)
            v = r > 0.05
            Pv = P[v]
            inside_any = np.zeros(Pv.shape[0], bool)
            inside_grid = np.zeros(v.shape, bool)
            cents = []
            for L in labs:
                b = L["box3d"]
                c = np.array([b["location"][k] for k in "xyz"])
                dm = np.array([b["dimension"]["length"], b["dimension"]["width"], b["dimension"]["height"]])
                yaw = b["orientation"]["rotationYaw"]
                q = Pv - c
                cy, sy = math.cos(-yaw), math.sin(-yaw)
                q = np.stack([cy * q[:, 0] - sy * q[:, 1], sy * q[:, 0] + cy * q[:, 1], q[:, 2]], 1)
                ins = np.all(np.abs(q) <= dm / 2 + 0.1, 1)
                inside_any |= ins
                inside_grid[v] |= ins
                rng = float(np.linalg.norm(c))
                obj_rows.append([sname, os.path.basename(f)[:-4], L["category"], round(rng, 2),
                                 round(float(np.hypot(c[0], c[1])), 2), round(c[2], 3), round(dm[0], 3),
                                 round(dm[1], 3), round(dm[2], 3), int(ins.sum())])
                if L["category"] == "buoy":
                    cents.append(c)
            # water plane through floating buoys (centre ~ at the waterline for small floats): z = a x + b y + c
            fit = None
            if len(cents) >= 4:
                C = np.array(cents)
                A = np.c_[C[:, 0], C[:, 1], np.ones(len(C))]
                coef, *_ = np.linalg.lstsq(A, C[:, 2], rcond=None)
                res = C[:, 2] - A @ coef
                if np.sqrt(np.mean(res ** 2)) < 0.3:
                    fit = coef
            tilt = h = float("nan")
            n_water = n_lt3 = -1
            if fit is not None:
                a_, b_, c_ = fit
                nrm = np.array([-a_, -b_, 1.0]) / math.sqrt(a_ * a_ + b_ * b_ + 1)  # plane normal (up)
                h = float(c_ * -nrm[2])                                             # sensor height above plane
                tilt = math.degrees(math.acos(min(1.0, nrm[2])))
                dist = Pv @ nrm - c_ * nrm[2]                                       # signed height above plane
                wat = (np.abs(dist) < 0.3) & ~inside_any
                dh = np.linalg.norm(Pv[wat] - np.outer(Pv[wat] @ nrm, nrm), axis=1)
                n_water, n_lt3 = int(wat.sum()), int(np.sum(dh < 3.0))
                # beam-level return probability vs incidence on the fitted plane
                if h > 0.2:
                    Dd = np.where(v[..., None], P / np.maximum(r, 1e-9)[..., None], np.nan)
                    # directions of empty cells: use the frame-median per column/row grid from valid cells
                    el = np.nanmedian(np.arctan2(Dd[..., 2], np.hypot(Dd[..., 0], Dd[..., 1])), axis=1)
                    az = np.arctan2(Dd[..., 1], Dd[..., 0])
                    azc = np.nanmedian(az, axis=0)
                    cols = P.shape[1]
                    azc = np.where(np.isfinite(azc), azc, -(np.arange(cols) / cols) * 2 * math.pi)
                    E = np.broadcast_to(el[:, None], v.shape)
                    Az = np.broadcast_to(azc[None, :], v.shape)
                    Dg = np.stack([np.cos(E) * np.cos(Az), np.cos(E) * np.sin(Az), np.sin(E)], -1)
                    dn = -(Dg @ nrm)                                                 # cos of incidence (down)
                    with np.errstate(all="ignore"):
                        sl = np.where(dn > 1e-3, h / dn, np.inf)
                    distg = (P @ nrm) - c_ * nrm[2]
                    watg = v & (np.abs(distg) < 0.3) & ~inside_grid
                    blocked = (v & ~watg & (r < sl - 1.0)) | inside_grid
                    use = np.isfinite(E) & np.isfinite(sl) & (sl > 1.0) & (sl < 60.0) & ~blocked
                    th = np.degrees(np.arccos(np.clip(dn, -1, 1)))
                    bb = np.clip(np.digitize(th, th_edges) - 1, 0, len(th_edges) - 2)
                    for kk in np.unique(bb[use]):
                        sel = use & (bb == kk)
                        acc[sname][0, kk] += sel.sum()
                        acc[sname][1, kk] += (sel & watg).sum()
            frame_rows.append([sname, os.path.basename(f)[:-4], int(v.sum()), len(labs), round(h, 3),
                               round(tilt, 2), n_water, n_lt3])
        print(sname, len(fs), "frames")
    _w(os.path.join(out, "lidar_seepersea_objects.csv"), obj_rows,
       ["seq", "frame", "category", "range_m", "range_h_m", "z_m", "len_m", "wid_m", "hgt_m", "n_pts"])
    _w(os.path.join(out, "lidar_seepersea_frames.csv"), frame_rows,
       ["seq", "frame", "n_valid", "n_labels", "h_fit_m", "tilt_fit_deg", "n_water_pts", "n_water_lt3m"])
    rows = []
    for sname, a in sorted(acc.items()):
        for kk in range(len(th_edges) - 1):
            if a[0, kk] > 0:
                rows.append([sname, th_edges[kk], th_edges[kk + 1], int(a[0, kk]), int(a[1, kk]), a[1, kk] / a[0, kk]])
    _w(os.path.join(out, "lidar_seepersea_water_returns.csv"), rows,
       ["seq", "theta_lo_deg", "theta_hi_deg", "n_beams", "n_returns", "p_return"])


# =================================================================================================== model
def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def stage_model(out=OUT):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import ndtri

    from lumen.core.types import ClutterCtx, Lights, SensorPose, TargetPhys
    from lumen.phys import lidar as LJ
    from lumen.phys.medium import vis_koschmieder_from_mor
    from lumen.sense.medium_jax import air

    D2R = math.pi / 180.0
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    medK = lambda V: air(f32(1.0 / V), 0, f32(0.0))                 # lumen (Koschmieder) visibility
    # the CEREMA chamber papers (Jokela 2019, Bijelic 2018) quote MOR visibility (c = 3.0 / V): convert
    # (CHECK_lidar_fog_stf.md §6); clear air (V >= 20 km) is the same either way
    med = lambda V: medK(vis_koschmieder_from_mor(V))
    LIGHTS = Lights(jnp.zeros((1, 3)), jnp.array([[1.0, 0, 0]]), jnp.zeros(1), jnp.zeros(1), jnp.ones(1),
                    jnp.zeros(1, jnp.int32), jnp.zeros(1))
    I3 = jnp.eye(3, dtype=jnp.float32)

    def os1_gen1(ch=64, cols=2048, **kw):   # Ouster OS1 gen1: 33.2 deg VFOV, 40 m @ 10 % (>90 %) (Jokela 2019 Tab. 1)
        return LJ._spec(np.linspace(-16.6, 16.6, ch) * D2R, 2 * math.pi / cols, 10.0, 0.18 * D2R, 0.18 * D2R,
                        9.5e-3, 9.5e-3, 40.0, 0.10, 0.90, 0.025, 0.03, 0.0, 16.0, 0.5, 120.0, 1e-4, **kw)

    def os1_gen2(range_cal=90.0, **kw):     # OS1-64 gen2 (SeePerSea): 45 deg VFOV, 1024 cols; range spec bracketed
        return LJ._spec(np.linspace(-22.5, 22.5, 64) * D2R, 2 * math.pi / 1024, 10.0, 0.18 * D2R, 0.18 * D2R,
                        9.5e-3, 9.5e-3, range_cal, 0.10, 0.90, 0.025, 0.03, 0.0, 16.0, 0.5, 120.0, 1e-4, **kw)

    def hdl64(**kw):                         # HDL-64E S3: +2..-24.9 deg, 10 % at 50 m (Bijelic Tab. I); p_cal 0.5 ASSUMED
        return LJ._spec(np.linspace(-24.9, 2.0, 64) * D2R, 0.1728 * D2R, 10.0, 2e-3, 2e-3, 5e-3, 5e-3, 50.0, 0.10,
                        0.5, 0.02, 0.02, 0.0, 60.0, 0.9, 120.0, 1e-4, **kw)

    margin = jax.jit(LJ.ln_margin)

    def r_at(spec, rho, V, a=0.5, p0=0.5):
        """largest range where P_point >= p0 on a square a x a target (grid 0.05 m)."""
        m = med(V)
        a_eff = LJ.eff_ext(spec, m.c_nir)                  # spec.eta_ext (W9 P4; 1.0 reproduces W7's runs)
        mc = LJ.medium_ctx(spec, a_eff, m.beta_pi_nir)
        rg = jnp.arange(0.3, 130.0, 0.05, dtype=jnp.float32)
        fill = LJ.fill_square(spec, rg, a)
        mm = margin(spec, rg, f32(math.log(rho)), a_eff, m.beta_pi_nir, fill, mc)
        ok = np.asarray(mm >= float(spec.sigma_ln) * float(ndtri(p0)))
        return float(rg[np.max(np.where(ok)[0])]) if ok.any() else 0.0

    rows = []
    # ---------------------------------------------------------------- 1. Jokela VLP-16 fog detection
    jrows, summary = [], []
    grid = []
    for mode in (1, 0):
        for rc in (0.1, 0.3, 0.8):
            for rfo in ((3.0, 10.0) if mode == 1 else (0.0, 1.0, 3.0, 5.0, 10.0)):
                for pulse in ((3.0, 6.0, 10.0) if mode == 1 else (6.0,)):
                    grid.append((mode, rc, rfo, pulse))
    for mode, rc, rfo, pulse in grid:
        spec = LJ.vlp16(rho_cal=rc, return_mode=mode, r_full_ovl=rfo, pulse_ns=pulse)
        hits = 0
        for rho, rng, vd in JOKELA_VLP16:
            vs = [V for V in JOKELA_V if not (rng > 20 and V < 20)]
            first = None
            for V in vs:
                if r_at(spec, rho, V) >= rng:
                    first = V
                    break
            ok = first == vd
            hits += ok
            jrows.append(["Last" if mode else "Strongest", rc, rfo, pulse, rho, rng, vd, first, int(ok)])
        clear5 = r_at(spec, 0.05, 20000.0)
        summary.append(["Last" if mode else "Strongest", rc, rfo, pulse, hits, len(JOKELA_VLP16), round(clear5, 1)])
    _w(os.path.join(out, "lidar_model_jokela.csv"), jrows,
       ["mode", "rho_cal", "r_full_ovl", "pulse_ns", "target_rho", "target_range_m", "measured_first_V",
        "model_first_V", "match"])
    _w(os.path.join(out, "lidar_model_jokela_summary.csv"), summary,
       ["mode", "rho_cal", "r_full_ovl", "pulse_ns", "matches", "of", "clear_r50_5pct_0.5m"])

    # 1b. effective-extinction factor eta (forward multiple scattering keeps part of the scattered light in the
    # receiver FOV; Beer-Lambert c -> eta c for the two-way path; backscatter unchanged). Proposed SWEPT parameter.
    def r_at_eta(spec, rho, V, eta, a=0.5):
        m = med(V)
        mc = LJ.medium_ctx(spec, eta * m.c_nir, m.beta_pi_nir)
        rg = jnp.arange(0.3, 130.0, 0.05, dtype=jnp.float32)
        mm = margin(spec, rg, f32(math.log(rho)), eta * m.c_nir, m.beta_pi_nir, LJ.fill_square(spec, rg, a), mc)
        ok = np.asarray(mm >= 0.0)
        return float(rg[np.max(np.where(ok)[0])]) if ok.any() else 0.0

    erows = []
    for rc in (0.1, 0.3, 0.8):
        for eta in (1.0, 0.9, 0.8, 0.7, 0.6):
            spec = LJ.vlp16(rho_cal=rc)
            hits90 = hits5 = 0
            firsts = []
            for rho, rng, vd in JOKELA_VLP16:
                vs = [V for V in JOKELA_V if not (rng > 20 and V < 20)]
                first = next((V for V in vs if r_at_eta(spec, rho, V, eta) >= rng), None)
                firsts.append(first)
                if first == vd:
                    hits90 += rho > 0.5
                    hits5 += rho < 0.5
            b = [round(r_at_eta(hdl64(return_mode=1), 0.9, V, eta), 1) for V, _ in BIJELIC_FIG7["HDL64-S3D last"]]
            erows.append([rc, eta, hits90, hits5, " ".join(str(x) for x in firsts), " ".join(str(x) for x in b)])
    _w(os.path.join(out, "lidar_model_jokela_eta.csv"), erows,
       ["rho_cal", "eta", "matches_90pct_of3", "matches_5pct_of3", "model_first_V_per_case", "hdl64_r50_at_fig7_V"])

    # ---------------------------------------------------------------- 2. Bijelic Fig 7 (HDL-64 S3D, 90 % target)
    brows = []
    for label, spec in (("HDL64 Last rc0.1@50m", hdl64(return_mode=1)),
                        ("HDL64 Strongest rfo3", hdl64(return_mode=0, r_full_ovl=3.0)),
                        ("HDL64 Strongest rfo10", hdl64(return_mode=0)),
                        ("VLP16 Last rc0.1", LJ.vlp16(rho_cal=0.1)), ("VLP16 Last rc0.8", LJ.vlp16(rho_cal=0.8))):
        for V, dmeas in BIJELIC_FIG7["HDL64-S3D last"]:
            brows.append([label, V, dmeas, round(r_at(spec, 0.9, V), 2), round(r_at(spec, 0.9, V, p0=0.05), 2)])
    _w(os.path.join(out, "lidar_model_bijelic_fig7.csv"), brows,
       ["model", "V_m", "measured_dmax_m", "model_r50_m", "model_r05_m"])

    # ---------------------------------------------------------------- 3. fog halo (Bijelic Fig 8, model sea-state 0)
    ctx0 = ClutterCtx(f32(0.0), f32(0.0), f32(jnp.inf), f32(-27.0), f32(0.0))
    pose_car = SensorPose(jnp.array([0.0, 0.0, 2.0], jnp.float32), I3)
    rgrid = jnp.linspace(0.3, 40.0, 3970, dtype=jnp.float32)
    hrows = []
    for label, spec in (("HDL64 Last", hdl64(return_mode=1)), ("HDL64 Strongest", hdl64(return_mode=0)),
                        ("VLP16 Last", LJ.vlp16(rho_cal=0.1)), ("VLP16 Strongest", LJ.vlp16(rho_cal=0.1, return_mode=0)),
                        ("VLP16 Last rc0.8", LJ.vlp16(rho_cal=0.8))):
        nsh = float(LJ._shots_per_frame(spec))
        for V in (20000.0, 15.0, 35.0, 44.0):
            lam = np.asarray(LJ.point_clutter(spec, pose_car, med(V), ctx0, rgrid)[0])
            dr = float(rgrid[1] - rgrid[0])
            n = lam * 2 * math.pi * np.asarray(rgrid) * dr
            tot = n.sum()
            cum = np.cumsum(n)
            r_lo = float(rgrid[np.argmax(n > 0)]) if tot > 0 else float("nan")
            r_hi = float(rgrid[np.max(np.where(n > 0)[0])]) if tot > 0 else float("nan")
            r90 = float(rgrid[np.searchsorted(cum, 0.9 * tot)]) if tot > 0 else float("nan")
            hrows.append([label, V, round(tot, 1), round(tot / nsh, 4), round(r_lo, 2), round(r_hi, 2), round(r90, 2)])
    # near-range overlap sweep: does any r_full_ovl make the clear-air halo vanish but keep a ~2-3 m fog halo?
    for rfo in (0.5, 1.0, 2.0, 3.0, 5.0):
        for mode in (1, 0):
            spec = LJ.vlp16(rho_cal=0.8, return_mode=mode, r_full_ovl=rfo)
            nsh = float(LJ._shots_per_frame(spec))
            for V in (20000.0, 1000.0, 200.0, 44.0, 15.0):
                lam = np.asarray(LJ.point_clutter(spec, pose_car, med(V), ctx0, rgrid)[0])
                n = lam * 2 * math.pi * np.asarray(rgrid) * float(rgrid[1] - rgrid[0])
                tot = n.sum()
                cum = np.cumsum(n)
                ok = tot > 1e-6
                hrows.append([f"VLP16 rc0.8 {'Last' if mode else 'Strongest'} rfo{rfo}", V, round(tot, 1),
                              round(tot / nsh, 4), round(float(rgrid[np.argmax(n > 0)]), 2) if ok else "nan",
                              round(float(rgrid[np.max(np.where(n > 0)[0])]), 2) if ok else "nan",
                              round(float(rgrid[np.searchsorted(cum, 0.9 * tot)]), 2) if ok else "nan"])
    _w(os.path.join(out, "lidar_model_fog_halo.csv"), hrows,
       ["model", "V_m", "fog_pts_per_frame", "frac_of_shots", "r_min_m", "r_max_m", "r90_m"])
    # measured halo from Fig 8 (blue curve, V ~ 15 m): excess over clear in 1.5-3.0 m bins, and far retention
    x = np.array(BIJELIC_FIG8_X)
    cl = np.array(BIJELIC_FIG8[("clear", "last")], float)
    meas = []
    for key in (("V15", "last"), ("V15", "strongest"), ("V35?", "last"), ("V35?", "strongest")):
        y = np.array(BIJELIC_FIG8[key], float)
        near = np.clip(y - cl, 0, None)[x < 3.0].sum()
        meas.append([key[0], key[1], round(near), int(y[x >= 4.0].sum()), int(cl[x >= 4.0].sum())])
    _w(os.path.join(out, "lidar_bijelic_fig8_halo.csv"), meas,
       ["fog", "echo", "excess_pts_1.5to3m", "pts_4to6m", "clear_pts_4to6m"])

    # ---------------------------------------------------------------- 4. LIBRE clear-air points on A0 targets
    cap = jax.jit(LJ.capability)

    def tphys(w, h, rho):
        return TargetPhys(f32(w), f32(h), jnp.full(3, 0.5), f32(rho), f32(0.0), f32(-15.0), f32(0.0),
                          jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    lrows = []
    clear = medK(20000.0)
    pose_l = SensorPose(jnp.array([0.0, 0.0, 2.0], jnp.float32), I3)
    boards = ((-0.841, 0.10), (0.0, 0.80), (0.841, 50.0))   # velvet, white (0.8 ASSUMED), retro (effective rho >> 1)
    for label, spec in (("VLP16 rc0.1", LJ.vlp16(rho_cal=0.1, k_min=1)), ("VLP16 rc0.3", LJ.vlp16(rho_cal=0.3, k_min=1)),
                        ("VLP16 rc0.8", LJ.vlp16(rho_cal=0.8, k_min=1)), ("OS1-64 gen1", os1_gen1(64, 1024, k_min=1))):
        for R in LIBRE_R:
            per = []
            for y, rho in boards:
                c = cap(spec, pose_l, LIGHTS, jnp.zeros(1), jnp.array([R, y, 1.2], jnp.float32), tphys(0.841, 1.189, rho),
                        clear)
                per.append(float(c.n_px))
            lrows.append([label, R] + [round(p, 2) for p in per] + [round(sum(per), 2)])
    _w(os.path.join(out, "lidar_model_libre.csv"), lrows,
       ["model", "range_m", "pts_velvet10", "pts_white80", "pts_retro", "pts_total"])

    # ---------------------------------------------------------------- 5. water-surface return probability per beam
    def p_sea(spec, slant, theta, U):
        g, W = LJ.sea_surface_backscatter(theta, U)
        mc = LJ.medium_ctx(spec, f32(0.0), f32(0.0))
        ps = LJ.p_point(spec, slant, jnp.log(jnp.maximum(math.pi * g, 1e-30)), 0.0, 0.0, 1.0, mc)
        pf = LJ.p_point(spec, slant, jnp.log(LJ.RHO_FOAM_NIR * jnp.cos(theta)), 0.0, 0.0, 1.0, mc)
        return (1 - W) * ps + W * pf

    p_sea_j = jax.jit(p_sea)
    srows = []
    meta_p = os.path.join(out, "lidar_pohang_meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {"h_front": 1.0, "h_port": 1.8}
    hsp = _seepersea_height(out)
    for label, spec, h in (("pohang front OS1-64g1", os1_gen1(64), meta["h_front"]),
                           ("pohang port OS1-32g1", os1_gen1(32), meta["h_port"] or 1.8),
                           ("seepersea OS1-64g2", os1_gen2(), hsp), ("VLP16 rc0.1 h1.0", LJ.vlp16(rho_cal=0.1), 1.0)):
        for ss in (0, 1, 2, 3, 4):
            U = float(LJ.wind_from_sea_state(f32(ss)))
            for th in np.arange(2.5, 90.0, 5.0):
                t = th * D2R
                sl = h / math.cos(t)
                srows.append([label, round(h, 3), ss, round(U, 2), th, round(sl, 2),
                              float(p_sea_j(spec, f32(sl), f32(t), f32(U)))])
    _w(os.path.join(out, "lidar_model_water_returns.csv"), srows,
       ["model", "h_m", "sea_state", "U_ms", "theta_deg", "slant_m", "p_return"])
    # near-hull sea points per look for the same geometries (point_clutter, sea + spray, clear air)
    crows = []
    rg = jnp.linspace(0.3, 60.0, 1195, dtype=jnp.float32)
    dr = float(rg[1] - rg[0])
    for label, spec, h in (("pohang front OS1-64g1", os1_gen1(64), meta["h_front"]),
                           ("seepersea OS1-64g2", os1_gen2(), hsp), ("VLP16 rc0.1 h1.0", LJ.vlp16(rho_cal=0.1), 1.0),
                           ("VLP16 rc0.8 h1.0", LJ.vlp16(rho_cal=0.8), 1.0)):
        p = SensorPose(jnp.array([0.0, 0.0, h], jnp.float32), I3)
        for ss in (0, 1, 2, 3, 4):
            ctx = ClutterCtx(f32(ss), f32(0.0), f32(jnp.inf), f32(-27.0), f32(0.0))
            vol, sea, spray, intr = LJ.point_clutter(spec, p, clear, ctx, rg)
            n = (np.asarray(sea) + np.asarray(spray)) * 2 * math.pi * np.asarray(rg) * dr
            nv = np.asarray(vol) * 2 * math.pi * np.asarray(rg) * dr
            nall = nv + n + np.asarray(intr) * 2 * math.pi * np.asarray(rg) * dr
            tot = n.sum()
            cum = np.cumsum(n)
            r90 = float(rg[np.searchsorted(cum, 0.9 * tot)]) if tot > 1e-9 else float("nan")
            fl3 = float(n[np.asarray(rg) < 3.0].sum() / tot) if tot > 1e-9 else float("nan")
            cd = np.asarray(LJ.clutter_density(spec, p, clear, ctx, rg)) * 2 * math.pi * np.asarray(rg) * dr
            cc = np.cumsum(cd)
            r90c = float(rg[np.searchsorted(cc, 0.9 * cc[-1])]) if cc[-1] > 1e-12 else float("nan")
            r_sea_min = float(rg[np.argmax(n > 0)]) if tot > 1e-9 else float("nan")
            crows.append([label, round(h, 3), ss, round(tot, 2), round(r90, 2), round(fl3, 3), round(r_sea_min, 2),
                          round(float(nv.sum()), 2), round(float(nall.sum()), 2), round(float(cd.sum()), 4),
                          round(r90c, 2)])
    _w(os.path.join(out, "lidar_model_sea_points.csv"), crows,
       ["model", "h_m", "sea_state", "sea_spray_pts_per_look", "sea_r90_m", "sea_frac_within_3m", "sea_r_min_m",
        "haze_vol_pts_per_look_V20km", "all_pts_per_look", "false_clusters_per_look_kmin10", "false_cluster_r90_m"])

    # ---------------------------------------------------------------- 6. points on small floats vs range
    tilts = _seepersea_tilts(out)
    rng_ = np.random.default_rng(0)
    tilt_s = rng_.choice(tilts, 48) if len(tilts) else np.zeros(48)
    az_s = rng_.uniform(0, 2 * math.pi, 48)

    def Rtilt(t_deg, az):
        # tilt the sensor z axis by t_deg toward azimuth az (relative to the target bearing +x)
        t = t_deg * D2R
        ax = np.array([-math.sin(az), math.cos(az), 0.0])
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K

    Rs = jnp.asarray(np.stack([Rtilt(t, a) for t, a in zip(tilt_s, az_s)]), jnp.float32)
    capv = jax.jit(jax.vmap(LJ.capability, in_axes=(None, 0, None, None, None, None, None)))
    frows = []
    for label, mk, h in (("OS1-64g2 rc90", lambda k: os1_gen2(k_min=k), hsp),
                         ("OS1-64g2 rc40", lambda k: os1_gen2(40.0, k_min=k), hsp),
                         ("VLP16 rc0.1", lambda k: LJ.vlp16(rho_cal=0.1, k_min=k), 1.0),
                         ("VLP16 rc0.8", lambda k: LJ.vlp16(rho_cal=0.8, k_min=k), 1.0)):
        for (w, ht) in ((0.25, 0.25), (0.3, 0.5), (0.5, 0.5), (0.5, 1.0)):
            tg = tphys(w, ht, 0.3)
            for R in (5, 7.5, 10, 12.5, 15, 20, 25, 30, 40, 50, 60):
                row = [label, h, w, ht, R]
                pos = jnp.array([R, 0.0, 0.5 * ht], jnp.float32)
                for k in (1, 3, 10):
                    poses = SensorPose(jnp.broadcast_to(jnp.array([0.0, 0.0, h], jnp.float32), (Rs.shape[0], 3)), Rs)
                    c = capv(mk(k), poses, LIGHTS, jnp.zeros(1), pos, tg, clear)
                    if k == 1:
                        row += [round(float(np.mean(c.n_px)), 2), round(float(np.median(c.n_px)), 2)]
                    row.append(round(float(np.mean(c.p_det)), 3))
                c0 = cap(mk(10), SensorPose(jnp.array([0.0, 0.0, h], jnp.float32), I3), LIGHTS, jnp.zeros(1), pos, tg,
                         clear)
                row.append(round(float(c0.n_px), 2))
                frows.append(row)
    _w(os.path.join(out, "lidar_model_floats.csv"), frows,
       ["model", "h_m", "width_m", "height_m", "range_m", "mean_pts_tilted", "median_pts_tilted", "p_ge1", "p_ge3",
        "p_ge10", "pts_level"])
    _w9_after(out)
    _plots(out)


def _w9_after(out):
    """W9 (after W7 P1-P6): false clusters per look vs visibility with the 3 m crop, 0.5 m buoy range vs k_min and the
    water-plane filter, hull wash vs speed. VLP-16 level at h = 1.0 m, the ASV default spec (lidar.vlp16())."""
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import gammaincc

    from lumen.core.types import ClutterCtx, Lights, SensorPose, TargetPhys
    from lumen.phys import lidar as LJ
    from lumen.sense.measure import NF, NR_GRID
    from lumen.sense.medium_jax import air

    f32 = lambda x: jnp.asarray(x, jnp.float32)
    med = lambda V: air(f32(1.0 / V), 0, f32(0.0))
    I3 = jnp.eye(3, dtype=jnp.float32)
    p1 = SensorPose(jnp.array([0.0, 0.0, 1.0], jnp.float32), I3)
    ctx = lambda ss=0.0, v=0.0: ClutterCtx(f32(ss), f32(0.0), f32(jnp.inf), f32(-27.0), f32(0.0), f32(v))
    rg = jnp.linspace(0.3, 131.0, 13071, dtype=jnp.float32)
    rgn = np.asarray(rg)
    ring = 2 * math.pi * rgn * float(rg[1] - rg[0])
    crop = 3.0
    cd = jax.jit(LJ.clutter_density)
    rows = []
    for label, spec in (("default", LJ.vlp16()), ("k_min 10", LJ.vlp16(k_min=10)), ("rfo 2", LJ.vlp16(r_full_ovl=2.0)),
                        ("rfo 5", LJ.vlp16(r_full_ovl=5.0)), ("eta 1.0", LJ.vlp16(eta_ext=1.0)),
                        ("eta 0.6", LJ.vlp16(eta_ext=0.6)), ("Strongest", LJ.vlp16(return_mode=0))):
        for V in (15.0, 30.0, 44.0, 100.0, 200.0, 1000.0, 20000.0):
            vol = np.asarray(LJ.point_clutter(spec, p1, med(V), ctx(), rg)[0]) * ring
            tot = vol.sum()
            cum = np.cumsum(vol)
            q = lambda f: round(float(rgn[np.searchsorted(cum, f * tot)]), 2) if tot > 1e-6 else float("nan")
            fc = np.asarray(cd(spec, p1, med(V), ctx(), rg)) * ring
            r = jnp.linspace(max(float(spec.r_blank), crop), float(spec.r_max), NR_GRID + 1)      # measure.false_alarms
            rc, d = 0.5 * (r[1:] + r[:-1]), r[1:] - r[:-1]
            lam = float(jnp.sum(cd(spec, p1, med(V), ctx(), rc) * 2 * math.pi * rc * d))
            p_cap = 1.0 - float(gammaincc(NF + 1.0, lam)) if lam > 0 else 0.0
            rows.append([label, V, round(float(tot)), round(float(tot) / float(LJ._shots_per_frame(spec)), 3), q(0.5),
                         q(0.9), round(float(fc.sum()), 2), round(float(fc[rgn >= crop].sum()), 2),
                         round(float(fc[rgn >= 4.0].sum()), 2), round(lam, 2), round(p_cap, 3)])
    _w(os.path.join(out, "lidar_model_w9_fog_false_clusters.csv"), rows,
       ["vlp16", "V_m", "fog_pts_per_look", "p_any_per_shot", "halo_r50_m", "halo_r90_m", "fc_per_look_all",
        "fc_per_look_beyond_3m", "fc_per_look_beyond_4m", "sim_24bin_fc_per_look_crop3", "p_nf8_cap_binds"])

    LIGHTS = Lights(jnp.zeros((1, 3)), jnp.array([[1.0, 0, 0]]), jnp.zeros(1), jnp.zeros(1), jnp.ones(1),
                    jnp.zeros(1, jnp.int32), jnp.zeros(1))
    tg = TargetPhys(f32(0.5), f32(0.5), jnp.full(3, 0.5), f32(0.3), f32(0.0), f32(-15.0), f32(0.0),
                    jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))
    D2R = math.pi / 180.0
    Rs = jnp.asarray(np.stack([[[math.cos(p * D2R), 0, math.sin(p * D2R)], [0, 1, 0],
                                [-math.sin(p * D2R), 0, math.cos(p * D2R)]] for p in np.linspace(-2, 2, 21)]), jnp.float32)
    capv = jax.jit(jax.vmap(lambda R, spec, x, m: LJ.capability(spec, SensorPose(jnp.array([0, 0, 1.0], jnp.float32), R),
                                                                LIGHTS, jnp.zeros(1), x, tg, m), in_axes=(0, None, None, None)))
    rr = np.arange(3.0, 60.01, 0.5)
    brows = []
    for zf in (0.0, 0.35):
        for k in (1, 3, 10, 30):
            spec = LJ.vlp16(k_min=k, z_filt=zf)
            for V in (20000.0, 44.0):
                pd = np.array([float(jnp.mean(capv(Rs, spec, jnp.array([r, 0, 0.25], jnp.float32), med(V)).p_det))
                               for r in rr])
                last = lambda p0: float(rr[np.max(np.where(pd >= p0)[0])]) if (pd >= p0).any() else 0.0
                fcs = [round(float(np.sum(np.asarray(cd(spec, p1, med(V), ctx(ss), rg)) * ring * (rgn >= crop))), 4)
                       for ss in (0.0, 2.0, 3.0, 4.0)]
                brows.append([k, zf, V, last(0.9), last(0.5), last(0.25)] + fcs)
    _w(os.path.join(out, "lidar_model_w9_buoy_kmin.csv"), brows,
       ["k_min", "z_filt_m", "V_m", "buoy_r_p90_m", "buoy_r_p50_m", "buoy_r_p25_m", "fc_beyond3m_ss0", "fc_beyond3m_ss2",
        "fc_beyond3m_ss3", "fc_beyond3m_ss4"])

    wrows = []
    for zf in (0.0, 0.35):
        for kw in (1.0, 1.5, 2.0):
            for v in (0.0, 1.0, 2.0, LJ.WASH_V0):
                spec = LJ.vlp16(z_filt=zf, wash_k=kw)
                sea = np.asarray(LJ.point_clutter(spec, p1, med(20000.0), ctx(2.0, v), rg)[1]) * ring
                fc = np.asarray(cd(spec, p1, med(20000.0), ctx(2.0, v), rg)) * ring
                wrows.append([zf, kw, round(v, 3), round(float(sea.sum()), 1), round(float(fc[rgn >= crop].sum()), 3)])
    _w(os.path.join(out, "lidar_model_w9_wash.csv"), wrows,
       ["z_filt_m", "wash_k", "speed_mps", "sea_wash_pts_per_look_ss2", "fc_per_look_beyond_3m"])


def _seepersea_height(out):
    p = os.path.join(out, "lidar_seepersea_frames.csv")
    if not os.path.exists(p):
        return 1.0
    h = np.array([float(r["h_fit_m"]) for r in _read(p) if r["h_fit_m"] not in ("nan", "")])
    h = h[np.isfinite(h) & (h > 0.2) & (h < 5)]
    return float(np.median(h)) if h.size else 1.0


def _seepersea_tilts(out):
    p = os.path.join(out, "lidar_seepersea_frames.csv")
    if not os.path.exists(p):
        return np.zeros(0)
    t = np.array([float(r["tilt_fit_deg"]) for r in _read(p) if r["tilt_fit_deg"] not in ("nan", "")])
    return t[np.isfinite(t)]


# =================================================================================================== plots
def _plots(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # (a) water-surface return probability vs incidence: measured vs model
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    mw = _read(os.path.join(out, "lidar_model_water_returns.csv"))
    for i, (mlabel, dsets) in enumerate((("pohang port OS1-32g1", [("lidar_pohang_water_returns.csv", "sensor", "port"),
                                                                    ("lidar_pohang_water_returns.csv", "sensor", "starboard"),
                                                                    ("lidar_pohang_water_returns.csv", "sensor", "front")]),
                                         ("seepersea OS1-64g2", [("lidar_seepersea_water_returns.csv", "seq", None)]))):
        a = ax[i]
        for fn, key, val in dsets:
            p = os.path.join(out, fn)
            if not os.path.exists(p):
                continue
            rr = _read(p)
            groups = sorted(set((r[key], r.get("regime", "")) for r in rr if val is None or r[key] == val))
            for g in groups:
                sel = [r for r in rr if (r[key], r.get("regime", "")) == g and int(r["n_beams"]) >= 200]
                if not sel:
                    continue
                th = [0.5 * (float(r["theta_lo_deg"]) + float(r["theta_hi_deg"])) for r in sel]
                pr = [max(float(r["p_return"]), 1e-5) for r in sel]
                a.semilogy(th, pr, "o-", ms=3, label=f"measured {g[0]} {g[1]}".strip())
        for ss in (0, 2, 4):
            sel = [r for r in mw if r["model"] == mlabel and int(r["sea_state"]) == ss]
            a.semilogy([float(r["theta_deg"]) for r in sel], [max(float(r["p_return"]), 1e-5) for r in sel], "--",
                       label=f"model SS{ss}")
        a.set_xlabel("incidence from nadir (deg)")
        a.set_ylabel("P(return | beam reaches water)")
        a.set_ylim(1e-5, 1.5)
        a.set_title(mlabel)
        a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "lidar_water_return_vs_incidence.png"), dpi=130)
    plt.close(fig)

    # (b) points per buoy vs range: SeePerSea vs model
    p = os.path.join(out, "lidar_seepersea_objects.csv")
    if os.path.exists(p):
        ob = [r for r in _read(p) if r["category"] == "buoy"]
        fig, ax = plt.subplots(figsize=(6, 4.2))
        rr = np.array([float(r["range_h_m"]) for r in ob])
        nn = np.array([int(r["n_pts"]) for r in ob])
        ax.scatter(rr, np.maximum(nn, 0.5), s=3, alpha=0.3, label="SeePerSea labelled buoys")
        edges = np.arange(0, 61, 5)
        c = 0.5 * (edges[1:] + edges[:-1])
        md = [np.median(nn[(rr >= a) & (rr < b)]) if np.sum((rr >= a) & (rr < b)) >= 5 else np.nan
              for a, b in zip(edges[:-1], edges[1:])]
        ax.plot(c, md, "k-o", label="measured median")
        mf = _read(os.path.join(out, "lidar_model_floats.csv"))
        for lab, w, h in (("OS1-64g2 rc90", 0.25, 0.25), ("OS1-64g2 rc90", 0.5, 0.5)):
            sel = [r for r in mf if r["model"] == lab and float(r["width_m"]) == w and float(r["height_m"]) == h]
            ax.plot([float(r["range_m"]) for r in sel], [max(float(r["mean_pts_tilted"]), 0.5) for r in sel], "--",
                    label=f"model {lab} {w}x{h} m (tilt-avg mean)")
        ax.axhline(10, color="r", lw=0.8, ls=":", label="k_min = 10")
        ax.set_yscale("log")
        ax.set_xlabel("horizontal range (m)")
        ax.set_ylabel("points per frame")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "lidar_buoy_points_vs_range.png"), dpi=130)
        plt.close(fig)

    # (c) fog: Jokela / Bijelic dmax vs model
    fig, ax = plt.subplots(figsize=(6, 4.2))
    b7 = _read(os.path.join(out, "lidar_model_bijelic_fig7.csv"))
    V = [v for v, _ in BIJELIC_FIG7["HDL64-S3D last"]]
    ax.plot(V, [d for _, d in BIJELIC_FIG7["HDL64-S3D last"]], "ko-", label="Bijelic HDL64-S3D last (90 %)")
    for lab in sorted(set(r["model"] for r in b7)):
        sel = [r for r in b7 if r["model"] == lab]
        ax.plot([float(r["V_m"]) for r in sel], [float(r["model_r50_m"]) for r in sel], "--", label="model r50 " + lab)
    for rho, rng, vd in JOKELA_VLP16:
        if vd:
            ax.plot(vd, rng, "s", color="C3" if rho > 0.5 else "C4", ms=6)
    ax.plot([], [], "s", color="C3", label="Jokela VLP-16 first detect 90 %")
    ax.plot([], [], "s", color="C4", label="Jokela VLP-16 first detect 5 %")
    ax.set_xlabel("meteorological visibility V (m)")
    ax.set_ylabel("range (m)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "lidar_fog_range_vs_visibility.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pohang", "seepersea", "model", "plots"])
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    if a.stage == "pohang":
        stage_pohang(a.data, a.out)
    elif a.stage == "seepersea":
        stage_seepersea(a.data, a.out, a.stride)
    elif a.stage == "model":
        stage_model(a.out)
    else:
        _plots(a.out)


if __name__ == "__main__":
    main()
