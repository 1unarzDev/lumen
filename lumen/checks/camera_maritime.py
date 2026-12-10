"""Real-data check of lumen/phys/camera.py and lumen/phys/thermal.py: detection vs pixels on target, range and light.

Data (see docs/knowledge/CHECK_camera_maritime.md):
  * Pohang Canal dataset (Chung et al., IJRR 2023), AWS Open Data bucket s3://pohang-canal-dataset (anonymous read):
    stereo left (2048 x 1080, 8-bit RGB PNG, f = 1814 px), infrared (640 x 512, 16-bit PNG, t = 0.04 p - 273.15,
    f = 787 px) and lidar_front (OS1-64 gen1) frames, read by HTTP range on the zip members; calibration.
    pohang00 (2021-07-01 16:26-17:03 KST, day), pohang01 (19:56-20:41 KST, sunset + 10 min to nautical twilight),
    pohang02 (2021-07-02 15:09-15:47 KST, day).
  * PoLaRIS labels (Choi, Cho et al., ICRA 2025, arXiv 2412.06192; via Google Form): YOLO txt `class cx cy w h`
    normalised to the image, class 0 = ship, 1 = buoy, file name = Pohang image index. all.zip = pohang00,
    all_1.zip = pohang01, all_2.zip = pohang02 (all/left, all/right, all/tir).
  * SeePerSea (Jeong et al., IEEE T-FR 2025), aggregated KITTI export: 2-D box + 3-D box per object
    (Car = ship, Pedestrian = buoy, Cyclist = other), undistorted 640 x 512-class images, P2 intrinsics.

Stages (data stages are numpy/PIL only and read untrusted files: run with python -I, paths as arguments):
  pohang     --data /data/lumen/pohang --labels /data/lumen/polaris   -> results/real/camera_pohang_*.csv
             per labelled object: box px, lidar range (median of the nearest lidar surface in the box), stereo
             disparity (local rectification + ZNCC), target-scale contrast stats (8-bit luma, sRGB-decoded linear
             luminance, best-band DN), solar elevation; TIR objects with radiometric dT (K) and background std (K)
  seepersea  --data /data/lumen/seepersea/agg                         -> results/real/camera_seepersea_*.csv
  tir8       16-bit TIR -> 8-bit PNG (percentile stretch) for the TIR detector (writes next to the frames)
  detect     (detector venv, ultralytics)  --data '<glob>' --weights <pt> --tag <name> [--imgsz] [--sensor]
             -> results/real/camera_det_<tag>.csv  (raw detections, conf >= 0.05)
  train      (detector venv) fine-tune a COCO YOLO11s on PoLaRIS: pohang02 + pohang01 even 2-min blocks
  score      matches detections to labels -> results/real/camera_recall_<tag>.csv, camera_fa_<tag>.csv
  model      reads only the CSVs; fits detection constants (Bernoulli MLE, 1-min block bootstrap / profile
             likelihood) and calls lumen.phys.camera with matched geometry -> results/real/camera_model_*.csv, PNGs

Usage (exact commands of this check):
  .venv/bin/python -I lumen/checks/camera_maritime.py pohang --data /data/lumen/pohang --labels /data/lumen/polaris
  .venv/bin/python -I lumen/checks/camera_maritime.py seepersea --data /data/lumen/seepersea/agg
  .venv/bin/python -I lumen/checks/camera_maritime.py tir8 --data /data/lumen/pohang
  D=/data/lumen/venv-det/bin/python
  $D -I lumen/checks/camera_maritime.py detect --data '/data/lumen/pohang/frames/pohang0?/left/*.png' \
      --weights yolo11x.pt --tag coco11x                                  (COCO, imgsz 2048)
  $D -I lumen/checks/camera_maritime.py train --data /data/lumen/pohang --labels /data/lumen/polaris \
      --weights yolo11s.pt --tag pol11s --imgsz 1536 --batch 2 --epochs 30
  $D -I lumen/checks/camera_maritime.py detect ... --weights /data/lumen/det/train_pol11s/weights/best.pt \
      --tag pol11s --imgsz 1536
  (TIR: train --sensor tir --imgsz 640 --batch 8 --epochs 40 --tag pol11s_tir; detect on infrared8/ at 640;
   SeePerSea: detect on agg/image at imgsz 1280 --sensor cam, tags coco11x_sps / pol11s_sps)
  .venv/bin/python -I lumen/checks/camera_maritime.py score --tag pol11s   (--objects camera_seepersea_objects.csv
      for *_sps, camera_pohang_tir_objects.csv for pol11s_tir)
  JAX_PLATFORMS=cpu .venv/bin/python -m lumen.checks.camera_maritime model   (ends with phys)
  JAX_PLATFORMS=cpu .venv/bin/python -m lumen.checks.camera_maritime phys    (before/after vs git f410027, CHECK §10)
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

OUT = "results/real"
SEQS = {"pohang00": ("all", "all/left", "all/tir/00_inf_labels"),
        "pohang01": ("all_1", "all_1/left/01", "all_1/tir/01_inf_labels"),
        "pohang02": ("all_2", "all_2/all/left", "all_2/all/tir")}
CLS = {0: "ship", 1: "buoy"}
POHANG_LATLON = (36.03, 129.37)     # Pohang canal (Chung et al. 2023 Fig. 1)
KST = _dt.timezone(_dt.timedelta(hours=9))
PH_DT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<f4"), ("t", "<u4"), ("refl", "<u2"),
                  ("amb", "<u2"), ("rng", "<u4")])


def _w(path, rows, header):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", path, len(rows), "rows", flush=True)


def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# ============================================================================================== geometry helpers
def _rot_q(q):
    x, y, z, w = q  # Pohang stores [x, y, z, w], sensor -> body
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _project(P_cam, K):
    """OpenCV pinhole + (k1, k2, p1, p2, k3) distortion. P_cam [N, 3] in the camera frame (z forward)."""
    z = P_cam[:, 2]
    x, y = P_cam[:, 0] / z, P_cam[:, 1] / z
    k1, k2, p1, p2, k3 = K["distortion_coefficients"]
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return K["focal_length"] * xd + K["cc_x"], K["focal_length"] * yd + K["cc_y"]


def sun_elevation(t_unix, lat, lon):
    """Solar elevation (deg), NOAA general solar position equations (Spencer 1971 Fourier series), +-0.5 deg."""
    d = _dt.datetime.fromtimestamp(t_unix, _dt.timezone.utc)
    doy = d.timetuple().tm_yday
    hr = d.hour + d.minute / 60 + d.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                    - 0.040849 * math.sin(2 * g))
    dec = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
           + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    tst = hr * 60 + eqt + 4 * lon
    ha = math.radians(tst / 4 - 180)
    la = math.radians(lat)
    cz = math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)
    return math.degrees(math.asin(max(-1.0, min(1.0, cz))))


def _patch_stats(img, x0, y0, x1, y1):
    """Target-scale contrast measures of box [x0, x1) x [y0, y1) on a 2-D float image.
    Returns (box mean, box p90, box p10, mean of the 4 same-size neighbours at +-1 and +-2 box widths along the row
    (horizon direction), std of those 4 neighbour means, std of the 8-neighbourhood means, pixel std of the
    neighbours, number of valid neighbours)."""
    H, W = img.shape
    w, h = x1 - x0, y1 - y0
    box = img[y0:y1, x0:x1]
    if box.size == 0:
        return None
    lr, n8 = [], []
    pix = []
    for dx, dy, kind in ((-1, 0, 2), (1, 0, 2), (-2, 0, 1), (2, 0, 1), (-1, -1, 0), (0, -1, 0), (1, -1, 0),
                         (-1, 1, 0), (0, 1, 0), (1, 1, 0)):
        a0, b0 = x0 + dx * w, y0 + dy * h
        if a0 < 0 or b0 < 0 or a0 + w > W or b0 + h > H:
            continue
        p = img[b0:b0 + h, a0:a0 + w]
        m = float(p.mean())
        if kind >= 1:
            lr.append(m)
            pix.append(p.ravel())
        if kind != 1:
            n8.append(m)
    if len(lr) < 2:
        return None
    pix = np.concatenate(pix)
    return (float(box.mean()), float(np.percentile(box, 90)), float(np.percentile(box, 10)), float(np.mean(lr)),
            float(np.std(lr, ddof=1)), float(np.std(n8, ddof=1)) if len(n8) >= 3 else float("nan"),
            float(pix.std()), len(lr))


def _srgb_lin(x):
    """IEC 61966-2-1 sRGB decoding of 8-bit code values -> linear [0, 1] (ASSUMED transfer of the 8-bit PNGs)."""
    x = np.asarray(x, np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _labels(path):
    try:
        a = np.loadtxt(path, ndmin=2)
    except (OSError, ValueError):
        return np.zeros((0, 5))
    return a.reshape(-1, 5) if a.size else np.zeros((0, 5))


def _box_px(lab, W, H):
    c, cx, cy, w, h = lab
    x0, x1 = (cx - w / 2) * W, (cx + w / 2) * W
    y0, y1 = (cy - h / 2) * H, (cy + h / 2) * H
    return int(c), x0, y0, x1, y1


class Stereo:
    """Local stereo rectification (Bouguet-style common frame, x along the baseline) of the raw distorted Pohang
    pair and ZNCC block matching of one left box along the rectified row. Gives disparity (px) for objects beyond
    lidar reach; range = f b / (d - d0) with d0 calibrated against lidar ranges in the model stage."""

    def __init__(self, KL, KR, RL, tL, RR, tR):
        self.KL, self.KR = KL, KR
        b = RL.T @ (tR - tL)                       # right camera centre in the left frame
        self.base = float(np.linalg.norm(b))
        e1 = b / self.base
        e2 = np.array([-e1[1], e1[0], 0.0])
        e2 /= np.linalg.norm(e2)
        e3 = np.cross(e1, e2)
        self.E = np.stack([e1, e2, e3], 1)         # columns: rectified axes in the left frame
        self.RLR = RR.T @ RL                       # left-frame direction -> right frame
        self.f = KL["focal_length"]
        self.c = (KL["cc_x"], KL["cc_y"])

    def _undist(self, u, v, K, it=8):
        x = (u - K["cc_x"]) / K["focal_length"]
        y = (v - K["cc_y"]) / K["focal_length"]
        x0, y0 = x, y
        k1, k2, p1, p2, k3 = K["distortion_coefficients"]
        for _ in range(it):
            r2 = x * x + y * y
            rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
            dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            x, y = (x0 - dx) / rad, (y0 - dy) / rad
        return x, y

    def _sample(self, img, u, v):
        H, W = img.shape
        u = np.clip(u, 0, W - 1.001)
        v = np.clip(v, 0, H - 1.001)
        i, j = v.astype(int), u.astype(int)
        a, b = v - i, u - j
        return ((1 - a) * (1 - b) * img[i, j] + (1 - a) * b * img[i, j + 1] + a * (1 - b) * img[i + 1, j]
                + a * b * img[i + 1, j + 1])

    def _rect_patch(self, img, K, R, uu, vv):
        """Sample `img` (camera with intrinsics K, rotation R from left frame) at rectified pixel grid uu, vv."""
        d = np.stack([(uu - self.c[0]) / self.f, (vv - self.c[1]) / self.f, np.ones_like(uu)], -1)
        d = d @ self.E.T @ R.T
        u, v = _project(d.reshape(-1, 3), K)
        ok = (u >= 0) & (u < img.shape[1] - 1) & (v >= 0) & (v < img.shape[0] - 1)
        return self._sample(img, u, v).reshape(uu.shape), ok.reshape(uu.shape)

    def disparity(self, YL, YR, x0, y0, x1, y1, dmin=-14, dmax=80):
        xc, yc = self._undist(np.array([0.5 * (x0 + x1)]), np.array([0.5 * (y0 + y1)]), self.KL)
        dr = self.E.T @ np.array([xc[0], yc[0], 1.0])
        uc, vc = self.f * dr[0] / dr[2] + self.c[0], self.f * dr[1] / dr[2] + self.c[1]
        w, h = max(x1 - x0, 8.0), max(y1 - y0, 8.0)
        w, h = min(w, 96.0), min(h, 64.0)         # big objects: match their central part only
        uu, vv = np.meshgrid(np.arange(-w / 2, w / 2) + uc, np.arange(-h / 2, h / 2) + vc)
        T, okT = self._rect_patch(YL, self.KL, np.eye(3), uu, vv)
        if okT.mean() < 0.9 or T.std() < 1e-3:
            return float("nan"), 0.0, 0.0
        ext = np.arange(-dmax, -dmin + 1)          # right-image u offset = -disparity
        U2, V2 = np.meshgrid(np.arange(-w / 2 + ext[0], w / 2 + ext[-1]) + uc, np.arange(-h / 2, h / 2) + vc)
        S, okS = self._rect_patch(YR, self.KR, self.RLR, U2, V2)
        nw = uu.shape[1]
        Tz = (T - T.mean()) / (T.std() + 1e-9)
        sc = np.full(len(ext), -1.0)
        for k in range(len(ext)):
            P = S[:, k:k + nw]
            if P.shape[1] < nw or okS[:, k:k + nw].mean() < 0.9:
                continue
            sd = P.std()
            if sd > 1e-6:
                sc[k] = float(np.mean(Tz * (P - P.mean()) / sd))
        k = int(np.argmax(sc))
        if sc[k] < 0.0:
            return float("nan"), float(sc[k]), 0.0
        off = 0.0
        if 0 < k < len(ext) - 1:
            den = sc[k - 1] - 2 * sc[k] + sc[k + 1]
            off = 0.5 * (sc[k - 1] - sc[k + 1]) / den if den < 0 else 0.0
        # second-best peak outside +-2 px (uniqueness)
        mask = np.abs(np.arange(len(ext)) - k) > 2
        second = float(sc[mask].max()) if mask.any() else -1.0
        return float(-(ext[k] + off)), float(sc[k]), float(sc[k] - second)


def _range_in_box(u, v, r, x0, y0, x1, y1, shrink=0.15):
    """Range of the nearest lidar surface inside the (shrunk) box: median of points within max(3 m, 8 %) of the
    10th-percentile range (rejects background points seen past the object's edges)."""
    dw, dh = shrink * (x1 - x0), shrink * (y1 - y0)
    m = (u >= x0 + dw) & (u < x1 - dw) & (v >= y0 + dh) & (v < y1 - dh)
    if m.sum() < 1:
        m = (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    rr = r[m]
    if rr.size == 0:
        return float("nan"), 0
    r10 = np.percentile(rr, 10)
    near = rr[rr <= r10 + max(3.0, 0.08 * r10)]
    return float(np.median(near)), int(rr.size)


# ================================================================================================= Pohang stage
def stage_pohang(data, labels, out=OUT, max_frames=None, seqs=None):
    obj_rows, frame_rows, tir_rows = [], [], []
    from PIL import Image
    for seq, (_, ldir, tdir) in SEQS.items():
        if seqs and seq not in seqs:
            continue
        fdir = os.path.join(data, "frames", seq)
        if not os.path.isdir(fdir):
            continue
        cal = os.path.join(data, "meta", seq, "calib", "calibration")
        intr = json.load(open(os.path.join(cal, "intrinsics.json")))
        ext = json.load(open(os.path.join(cal, "extrinsics.json")))
        KL, KI = intr["stereo_left"], intr["infrared"]
        T = {}
        for k in ("stereo_left", "stereo_right", "infrared", "lidar_front"):
            T[k] = (_rot_q(ext[k]["quaternion"]), np.array(ext[k]["translation"]))
        ts = {}
        for line in open(os.path.join(data, "meta", seq, "stereo_timestamp.txt")):
            a = line.split()
            if len(a) == 2:
                ts[int(a[1])] = float(a[0])
        lmatch = {}
        lm = os.path.join(fdir, "lidar_match.txt")
        if os.path.exists(lm):
            for line in open(lm):
                a = line.split()
                lmatch[int(a[0])] = (a[1], float(a[2]))
        frames = [int(s) for s in open(os.path.join(fdir, "frames.txt")).read().split()][:max_frames]
        Rl, tl = T["lidar_front"]
        stereo = Stereo(KL, intr["stereo_right"], *T["stereo_left"], *T["stereo_right"])
        print(seq, len(frames), "frames; stereo baseline %.3f m" % stereo.base, flush=True)
        for n_f, fi in enumerate(frames):
            lp = os.path.join(fdir, "left", "%06d.png" % fi)
            if not os.path.exists(lp):
                continue
            rgb = np.asarray(Image.open(lp).convert("RGB"), dtype=np.float32)
            H, W = rgb.shape[:2]
            Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]      # BT.601 luma of the 8-bit data
            lin = _srgb_lin(rgb)
            Ylin = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]  # linear luminance (Rec.709)
            del lin
            rp = os.path.join(fdir, "right", "%06d.png" % fi)
            YR = None
            if os.path.exists(rp):
                q = np.asarray(Image.open(rp).convert("RGB"), dtype=np.float32)
                YR = 0.299 * q[..., 0] + 0.587 * q[..., 1] + 0.114 * q[..., 2]
            t = ts.get(fi, float("nan"))
            sun = sun_elevation(t, *POHANG_LATLON)
            # lidar -> body -> camera
            P = None
            if fi in lmatch and os.path.exists(os.path.join(fdir, "lidar_front", lmatch[fi][0])):
                a = np.fromfile(os.path.join(fdir, "lidar_front", lmatch[fi][0]), PH_DT)
                P = np.stack([a["x"], a["y"], a["z"]], -1).astype(np.float64)
                P = P[np.linalg.norm(P, axis=1) > 1.0]
                P = P @ Rl.T + tl                                                   # body frame
            proj = {}
            for cam, K in (("stereo_left", KL), ("infrared", KI)):
                if P is None:
                    continue
                Rc, tc = T[cam]
                Pc = (P - tc) @ Rc                                                   # = Rc^T (P - tc)
                ok = Pc[:, 2] > 0.5
                Pc = Pc[ok]
                u, v = _project(Pc, K)
                proj[cam] = (u, v, np.linalg.norm(Pc, axis=1))
            lab = _labels(os.path.join(labels, ldir, "%06d.txt" % fi))
            n_lab = len(lab)
            frame_rows.append([seq, fi, "%.3f" % t, "%.2f" % sun, "%.2f" % Y.mean(), "%.2f" % np.median(Y),
                               "%.2f" % np.percentile(Y, 99), n_lab, int(P is not None),
                               "%.3f" % lmatch.get(fi, (0, float("nan")))[1]])
            for k, L in enumerate(lab):
                c, x0, y0, x1, y1 = _box_px(L, W, H)
                xi0, yi0 = max(0, int(round(x0))), max(0, int(round(y0)))
                xi1, yi1 = min(W, int(round(x1))), min(H, int(round(y1)))
                if xi1 - xi0 < 1 or yi1 - yi0 < 1:
                    continue
                st = _patch_stats(Y, xi0, yi0, xi1, yi1)
                # best-band DN difference (box mean vs horizontal neighbours), as camera.py's c_min_dn gate uses
                dn_b = []
                for b in range(3):
                    sb = _patch_stats(rgb[..., b], xi0, yi0, xi1, yi1)
                    dn_b.append(abs(sb[0] - sb[3]) if sb else float("nan"))
                sl = _patch_stats(Ylin, xi0, yi0, xi1, yi1)
                disp = (float("nan"), 0.0, 0.0)
                rng, npts = (float("nan"), 0)
                if "stereo_left" in proj:
                    rng, npts = _range_in_box(*proj["stereo_left"], x0, y0, x1, y1)
                # stereo for objects without a solid lidar range, plus every 4th one as lidar cross-check (speed)
                if YR is not None and (npts < 5 or (fi // 15 + k) % 4 == 0):
                    disp = stereo.disparity(Y, YR, x0, y0, x1, y1)
                trunc = int(x0 < 1 or y0 < 1 or x1 > W - 1 or y1 > H - 1)
                row = [seq, fi, "left", k, CLS.get(c, str(c)), "%.1f" % x0, "%.1f" % y0, "%.1f" % x1, "%.1f" % y1,
                       "%.2f" % (x1 - x0), "%.2f" % (y1 - y0), trunc, "%.2f" % rng, npts, "%.2f" % sun]
                if st:
                    row += ["%.3f" % st[0], "%.3f" % st[1], "%.3f" % st[2], "%.3f" % st[3], "%.4f" % st[4],
                            "%.4f" % st[5], "%.4f" % st[6], st[7], "%.3f" % max(dn_b)]
                else:
                    row += [""] * 9
                row += ["%.3f" % disp[0], "%.3f" % disp[1], "%.3f" % disp[2]]
                row += ["%.6f" % sl[0], "%.6f" % sl[3], "%.6f" % sl[4]] if sl else ["", "", ""]
                obj_rows.append(row)
            # thermal labels (16-bit radiometric: t = 0.04 p - 273.15)
            tp = os.path.join(fdir, "infrared", "%06d.png" % fi)
            tlab = _labels(os.path.join(labels, tdir, "%06d.txt" % fi))
            if os.path.exists(tp) and len(tlab):
                ir = np.asarray(Image.open(tp), dtype=np.float64) * 0.04 - 273.15
                Hi, Wi = ir.shape
                for k, L in enumerate(tlab):
                    c, x0, y0, x1, y1 = _box_px(L, Wi, Hi)
                    inside = int(x0 >= 0 and y0 >= 0 and x1 <= Wi and y1 <= Hi)
                    xi0, yi0 = max(0, int(round(x0))), max(0, int(round(y0)))
                    xi1, yi1 = min(Wi, int(round(x1))), min(Hi, int(round(y1)))
                    if xi1 - xi0 < 1 or yi1 - yi0 < 1:
                        continue
                    st = _patch_stats(ir, xi0, yi0, xi1, yi1)
                    rng, npts = (float("nan"), 0)
                    if "infrared" in proj:
                        rng, npts = _range_in_box(*proj["infrared"], x0, y0, x1, y1)
                    row = [seq, fi, "tir", k, CLS.get(c, str(c)), "%.1f" % x0, "%.1f" % y0, "%.1f" % x1,
                           "%.1f" % y1, "%.2f" % (x1 - x0), "%.2f" % (y1 - y0), 1 - inside, "%.2f" % rng, npts,
                           "%.2f" % sun]
                    row += (["%.3f" % s for s in st[:4]] + ["%.4f" % s for s in st[4:7]] + [st[7], ""]) if st \
                        else [""] * 9
                    tir_rows.append(row + ["", "", "", "", "", ""])
            if n_f % 100 == 0:
                print(" ", seq, n_f, fi, "sun %.1f" % sun, "Y %.1f" % Y.mean(), len(obj_rows), len(tir_rows),
                      flush=True)
    hdr = ["seq", "frame", "sensor", "k", "cls", "x0", "y0", "x1", "y1", "w_px", "h_px", "truncated", "range_m",
           "n_lidar", "sun_el_deg", "box_mean", "box_p90", "box_p10", "nbr_mean", "nbr_std_lr", "nbr_std_8",
           "nbr_pix_std", "n_nbr", "dn_best_band", "disp_px", "disp_zncc", "disp_uniq",
           "lin_box_mean", "lin_nbr_mean", "lin_nbr_std_lr"]
    _w(os.path.join(out, "camera_pohang_objects.csv"), obj_rows, hdr)
    _w(os.path.join(out, "camera_pohang_tir_objects.csv"), tir_rows, hdr)
    _w(os.path.join(out, "camera_pohang_frames.csv"), frame_rows,
       ["seq", "frame", "t_unix", "sun_el_deg", "luma_mean", "luma_median", "luma_p99", "n_labels", "has_lidar",
        "lidar_dt_s"])


# ============================================================================================== SeePerSea stage
SPS_SITES = {"barbados": (13.10, -59.62), "busan": (35.10, 129.04), "mascoma": (43.65, -72.32),
             "sunapee": (43.40, -72.05)}
SPS_CLS = {"Car": "ship", "Pedestrian": "buoy", "Cyclist": "other"}      # SeePerSea README KITTI mapping


def stage_seepersea(data, out=OUT, ts_dir=None):
    """SeePerSea aggregated KITTI export: per labelled object 2-D box (px), 3-D centre range (camera frame), 3-D size,
    luma contrast stats; per frame mean luma and solar elevation (site + sequence timestamp)."""
    from PIL import Image
    seqs = []
    for r in _read(os.path.join(data, "sequence_file_counts.csv")):
        seqs.append((int(r["Start Count"]), int(r["End Count"]), r["Sequence"].replace("_", "-")))
    ts_dir = ts_dir or os.path.join(os.path.dirname(os.path.normpath(data)), "ts")
    tsd = {}
    for _, _, s in seqs:
        p = os.path.join(ts_dir, s + ".txt")
        if os.path.exists(p):
            a = np.loadtxt(p, delimiter=",", ndmin=2)
            ok = a[:, 1] > 0
            tsd[s] = (a[ok, 0], a[ok, 1])
    obj_rows, frame_rows = [], []
    for lp in sorted(glob.glob(os.path.join(data, "label", "*.txt"))):
        fi = int(os.path.basename(lp)[:-4])
        ip = os.path.join(data, "image", "%06d.png" % fi)
        if not os.path.exists(ip) or os.path.getsize(lp) == 0:
            continue
        seq = next((s for a, b, s in seqs if a <= fi <= b), "?")
        start = next((a for a, b, s in seqs if a <= fi <= b), 0)
        t = float("nan")
        if seq in tsd:
            t = float(np.interp(fi - start, *tsd[seq]))
        site = seq.split("-")[0]
        sun = sun_elevation(t, *SPS_SITES[site]) if t == t else float("nan")
        rgb = np.asarray(Image.open(ip).convert("RGB"), dtype=np.float32)
        H, W = rgb.shape[:2]
        Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        lin = _srgb_lin(rgb)
        Ylin = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
        rows = []
        for k, line in enumerate(open(lp).read().splitlines()):
            a = line.split()
            if len(a) < 15 or a[0] not in SPS_CLS:
                continue
            v = np.array(a[1:15], float)
            x0, y0, x1, y1 = v[3:7]
            hh, ww, ll = v[7:10]
            X, Yc, Z = v[10:13]
            rng = float(np.sqrt(X * X + Yc * Yc + Z * Z))
            xi0, yi0, xi1, yi1 = max(0, int(round(x0))), max(0, int(round(y0))), min(W, int(round(x1))), \
                min(H, int(round(y1)))
            if xi1 - xi0 < 1 or yi1 - yi0 < 1:
                continue
            st = _patch_stats(Y, xi0, yi0, xi1, yi1)
            dn_b = []
            for b in range(3):
                sb = _patch_stats(rgb[..., b], xi0, yi0, xi1, yi1)
                dn_b.append(abs(sb[0] - sb[3]) if sb else float("nan"))
            trunc = int(x0 < 1 or y0 < 1 or x1 > W - 1 or y1 > H - 1)
            row = [seq, fi, "cam", k, SPS_CLS[a[0]], "%.1f" % x0, "%.1f" % y0, "%.1f" % x1, "%.1f" % y1,
                   "%.2f" % (x1 - x0), "%.2f" % (y1 - y0), trunc, "%.2f" % rng, "%.3f" % hh, "%.3f" % ww,
                   "%.3f" % ll, "%.2f" % sun]
            row += (["%.3f" % s for s in st[:4]] + ["%.4f" % s for s in st[4:7]] + [st[7], "%.3f" % max(dn_b)]) \
                if st else [""] * 9
            sl = _patch_stats(Ylin, xi0, yi0, xi1, yi1)
            row += ["%.6f" % sl[0], "%.6f" % sl[3], "%.6f" % sl[4]] if sl else ["", "", ""]
            rows.append(row)
        obj_rows += rows
        frame_rows.append([seq, fi, "%.3f" % t, "%.2f" % sun, "%.2f" % Y.mean(), W, H, len(rows)])
    _w(os.path.join(out, "camera_seepersea_objects.csv"), obj_rows,
       ["seq", "frame", "sensor", "k", "cls", "x0", "y0", "x1", "y1", "w_px", "h_px", "truncated", "range_m",
        "h3d_m", "w3d_m", "l3d_m", "sun_el_deg", "box_mean", "box_p90", "box_p10", "nbr_mean", "nbr_std_lr",
        "nbr_std_8", "nbr_pix_std", "n_nbr", "dn_best_band", "lin_box_mean", "lin_nbr_mean", "lin_nbr_std_lr"])
    _w(os.path.join(out, "camera_seepersea_frames.csv"), frame_rows,
       ["seq", "frame", "t_unix", "sun_el_deg", "luma_mean", "W", "H", "n_labels"])


# ============================================================================================== detector stages
def _image_id(path):
    """(source, frame) from .../<seq>/<sensor>/<frame>.png (Pohang) or .../agg/image/<frame>.png (SeePerSea)."""
    p = os.path.normpath(path).split(os.sep)
    src = p[-3] if p[-2] in ("left", "right", "infrared", "infrared8") else "seepersea"
    return src, int(os.path.splitext(p[-1])[0])


def stage_detect(pattern, weights, tag, out=OUT, imgsz=2048, conf=0.05, sensor="left"):
    """Run an ultralytics YOLO over images matching `pattern` (glob); write every detection with conf >= conf.
    Runs in the separate detector venv (python 3.12 + torch); half precision, batch 1 (VRAM < 4 GB)."""
    from ultralytics import YOLO      # detector venv only
    files = sorted(glob.glob(pattern))
    print(len(files), "images", flush=True)
    model = YOLO(weights)
    names = model.names
    rows = []
    for k, f in enumerate(files):
        src, fi = _image_id(f)
        r = model.predict(f, imgsz=imgsz, conf=conf, iou=0.6, half=True, max_det=300, verbose=False)[0]
        b = r.boxes
        xyxy = b.xyxy.cpu().numpy()
        for j in range(len(b)):
            c = int(b.cls[j])
            rows.append([src, sensor, fi, c, names[c], "%.4f" % float(b.conf[j])] + ["%.1f" % v for v in xyxy[j]])
        if k % 200 == 0:
            print(k, f, len(rows), flush=True)
    _w(os.path.join(out, "camera_det_%s.csv" % tag), rows,
       ["src", "sensor", "frame", "cls_id", "cls_name", "conf", "x0", "y0", "x1", "y1"])


def night_block_train(frame):
    """pohang01 split for the in-domain detector: even 2-min blocks (1200 frames at 10 Hz) train, odd blocks test,
    so the sunset-to-night light gradient is in both halves."""
    return (frame // 1200) % 2 == 0


def stage_train(data, labels, weights, tag, sensor="left", imgsz=2048, epochs=40, batch=2):
    """Fine-tune a COCO-pretrained YOLO on PoLaRIS labels: train = pohang02 (day) + pohang01 even 2-min blocks;
    pohang00 and pohang01 odd blocks are never seen. Labels are re-written through numpy (sanitised) into a fresh
    dataset dir; images are symlinked. Runs in the detector venv."""
    from ultralytics import YOLO
    ds = os.path.join("/data/lumen/det", "ds_" + tag)
    imdir = {"left": "left", "tir": "infrared8"}[sensor]
    lab_i = {"left": 1, "tir": 2}[sensor]
    items = []
    for seq in ("pohang02", "pohang01"):
        fdir = os.path.join(data, "frames", seq)
        for s in open(os.path.join(fdir, "frames.txt")).read().split():
            fi = int(s)
            if seq == "pohang01" and not night_block_train(fi):
                continue
            img = os.path.join(fdir, imdir, "%06d.png" % fi)
            if os.path.exists(img):
                items.append((seq, fi, img))
    rng = np.random.default_rng(0)
    val = set(rng.choice(len(items), size=max(20, len(items) // 10), replace=False).tolist())
    for split in ("train", "val"):
        os.makedirs(os.path.join(ds, "images", split), exist_ok=True)
        os.makedirs(os.path.join(ds, "labels", split), exist_ok=True)
    for i, (seq, fi, img) in enumerate(items):
        split = "val" if i in val else "train"
        name = "%s_%06d" % (seq, fi)
        dst = os.path.join(ds, "images", split, name + ".png")
        if not os.path.lexists(dst):
            os.symlink(img, dst)
        L = _labels(os.path.join(labels, SEQS[seq][lab_i], "%06d.txt" % fi))
        rows = []
        for c, cx, cy, w, h in L:
            x0, x1 = np.clip([cx - w / 2, cx + w / 2], 0, 1)
            y0, y1 = np.clip([cy - h / 2, cy + h / 2], 0, 1)
            if int(c) in CLS and x1 - x0 > 1e-4 and y1 - y0 > 1e-4:
                rows.append("%d %.6f %.6f %.6f %.6f" % (int(c), (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
        open(os.path.join(ds, "labels", split, name + ".txt"), "w").write("\n".join(rows) + ("\n" if rows else ""))
    yml = os.path.join(ds, "data.yaml")
    open(yml, "w").write("path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: ship\n  1: buoy\n" % ds)
    print(len(items), "images,", len(val), "val", flush=True)
    model = YOLO(weights)
    model.train(data=yml, imgsz=imgsz, epochs=epochs, batch=batch, workers=2, cache=False, project="/data/lumen/det",
                name="train_" + tag, exist_ok=True, rect=False, mosaic=1.0, close_mosaic=5, amp=True, plots=False,
                seed=0, deterministic=False, patience=15)


def stage_tir8(data):
    """16-bit radiometric TIR -> 8-bit PNG per frame (1st-99.5th percentile stretch) for the TIR detector."""
    from PIL import Image
    for seq in SEQS:
        src = os.path.join(data, "frames", seq, "infrared")
        dst = os.path.join(data, "frames", seq, "infrared8")
        if not os.path.isdir(src):
            continue
        os.makedirs(dst, exist_ok=True)
        for f in sorted(glob.glob(os.path.join(src, "*.png"))):
            o = os.path.join(dst, os.path.basename(f))
            if os.path.exists(o):
                continue
            a = np.asarray(Image.open(f), dtype=np.float64)
            lo, hi = np.percentile(a, [1, 99.5])
            Image.fromarray((np.clip((a - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)).save(o)
        print(seq, "tir8 done", flush=True)


def _iou(a, B):
    ix = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)


def _match(L, D, conf, iou_min=0.3):
    """Greedy (by confidence) one-to-one matching of detections D [M, 4] to labels L [N, 4]: IoU >= iou_min or the
    detection centre inside the label box (best-IoU label first). Returns (matched label mask, confidences of the
    unmatched detections, conf of the matched detection per label)."""
    hit = np.zeros(len(L), bool)
    cm = np.zeros(len(L))
    fa = []
    for j in np.argsort(-conf):
        d = D[j]
        if len(L) == 0:
            fa.append(conf[j])
            continue
        iou = _iou(d, L)
        cx, cy = 0.5 * (d[0] + d[2]), 0.5 * (d[1] + d[3])
        inb = (cx >= L[:, 0]) & (cx <= L[:, 2]) & (cy >= L[:, 1]) & (cy <= L[:, 3])
        ok = ((iou >= iou_min) | inb) & ~hit
        if not ok.any():
            fa.append(conf[j])
            continue
        k = np.argmax(np.where(ok, iou + inb * 1e-3, -1))
        hit[k] = True
        cm[k] = conf[j]
    return hit, fa, cm


SCORE_CLASSES = {"boat": {"boat"}, "ship": {"ship"}, "buoy": {"buoy"}, "any": None}


def stage_score(tag, out=OUT, objects="camera_pohang_objects.csv", thresholds=(0.1, 0.25, 0.5)):
    """Match `camera_det_<tag>.csv` detections to the labelled objects. Class sets: COCO 'boat' vs ship labels,
    any COCO class vs any label (class-agnostic), and for in-domain models 'ship'/'buoy' vs their labels."""
    obj = _read(os.path.join(out, objects))
    det = _read(os.path.join(out, "camera_det_%s.csv" % tag))
    byimg = defaultdict(list)
    sps = "seepersea" in objects         # SeePerSea aggregated frames are unique across sequences
    for o in obj:
        byimg[("seepersea" if sps else o["seq"], int(o["frame"]))].append(o)
    dets = defaultdict(list)
    for d in det:
        dets[(d["src"], int(d["frame"]))].append(d)
    names = {d["cls_name"] for d in det}
    rec_rows, fa_rows = [], []
    for key, objs in byimg.items():
        L = np.array([[float(o[c]) for c in ("x0", "y0", "x1", "y1")] for o in objs])
        lcls = np.array([o["cls"] for o in objs])
        dd = dets.get(key, [])
        D = np.array([[float(d[c]) for c in ("x0", "y0", "x1", "y1")] for d in dd]).reshape(-1, 4)
        C = np.array([float(d["conf"]) for d in dd])
        dn = np.array([d["cls_name"] for d in dd])
        res = {}
        fa = {}
        for setname, dset in SCORE_CLASSES.items():
            if dset is not None and not (dset & names):
                continue
            dm = np.ones(len(dd), bool) if dset is None else np.isin(dn, list(dset))
            if dset is None:
                lm = np.ones(len(L), bool)
            elif setname == "boat":
                lm = lcls == "ship"     # COCO boat <-> PoLaRIS/SeePerSea ship (buoys are not COCO boats)
            else:
                lm = np.isin(lcls, list(dset))
            for thr in thresholds:
                s = dm & (C >= thr)
                hit, nfa, cm = _match(L[lm], D[s], C[s])
                full = np.zeros(len(L))
                full[np.where(lm)[0]] = np.where(hit, cm, 0.0)
                full[~lm] = np.nan
                res[(setname, thr)] = full
                fa[(setname, thr)] = len(nfa)
                if thr == min(thresholds):
                    fa[(setname, 0.0)] = ";".join("%.3f" % c for c in nfa)
        for i, o in enumerate(objs):
            rec_rows.append([o["seq"], key[1], o["k"], o["cls"]] +
                            ["" if np.isnan(res[k][i]) else "%.3f" % res[k][i] for k in sorted(res)])
        fa_rows.append([objs[0]["seq"], key[1], len(objs)] + [fa[k] for k in sorted(fa)])
    cols = ["%s@%.2f" % k for k in sorted(res)]
    _w(os.path.join(out, "camera_recall_%s.csv" % tag), rec_rows, ["seq", "frame", "k", "cls"] + cols)
    _w(os.path.join(out, "camera_fa_%s.csv" % tag), fa_rows, ["seq", "frame", "n_labels"] +
       [("fa_confs_%s" % k[0]) if k[1] == 0.0 else "fa_%s@%.2f" % k for k in sorted(fa)])


# ================================================================================================== model stage
F_LEFT = 1814.5          # Pohang stereo_left focal length (px), calibration/intrinsics.json
BASE_LR = 0.844          # Pohang stereo baseline (m), extrinsics.json
IFOV_TIR = 1.0 / 786.6   # Pohang infrared focal length 786.6 px (rad per px)
F_SPS = 618.7            # SeePerSea P2 fx (px)
CONDS = (("day", 10.0, 90.0), ("twilight", -6.0, 10.0), ("night", -90.0, -6.0))   # solar elevation (deg)
BLOCK = 600              # bootstrap block: 600 frames = 1 min at 10 Hz


def _cond(sun):
    for name, lo, hi in CONDS:
        if lo < sun <= hi:
            return name
    return "?"


def lux_from_sun(sun):
    """Ambient illuminance vs solar elevation: day 3e4 lux (ASSUMED, partly cloudy summer afternoon; only matters
    through photon noise, which is negligible in daylight); below the horizon log-linear between Schlyter's values
    (medium.AMBIENT_LUX: 759 lx at 0 deg, 3.41 lx at -6 deg) and 0.008 lx at -12 deg (nautical twilight end, same
    source), plus the moonless floor 2e-3 lx. Urban/port lighting is NOT included (the canal was lit)."""
    if sun >= 10:
        return 3e4
    if sun >= 0:
        return float(np.exp(np.interp(sun, [0, 10], [np.log(759.0), np.log(3e4)])))
    return float(np.exp(np.interp(-sun, [0, 6, 12], [np.log(759.0), np.log(3.41), np.log(0.008)]))) + 2e-3


def _f(o, k, default=float("nan")):
    try:
        v = o[k]
        return float(v) if v not in ("", None) else default
    except (KeyError, ValueError):
        return default


def _wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _ttpf_np(n, n50):
    q = np.clip(np.asarray(n, float) / max(n50, 1e-9), 1e-12, 30.0)
    e = (2.7 + 0.7 * q) * np.log(q)
    return np.where(q >= 30.0, 1.0, 1.0 / (1.0 + np.exp(-e)))


def _psnr_np(snr, z):
    from scipy.special import ndtr
    z0 = ndtr(-z)
    return np.maximum((ndtr(snr - z) - z0) / (1 - z0), 0.0)


def _z_fa(n_px, n_pix=2048 * 1080, fa_frame=0.01):
    from scipy.special import ndtri
    n_cells = n_pix / np.maximum(n_px, 1.0)
    return ndtri(1.0 - np.clip(fa_frame / n_cells, 1e-12, 0.5))


def _fit(form, d, y, x0):
    """Bernoulli MLE of p = A * TTPF(c / N50) * extra(form). Parameters are unconstrained (logit A, log N50, ...)."""
    from scipy.optimize import minimize

    def unpack(th):
        A = 1 / (1 + np.exp(-th[0]))
        n50 = np.exp(th[1])
        p = A * _ttpf_np(d["c"], n50)
        if form == "kstruct":           # model form: SNR = C / k_struct (structure-limited), z from fa_frame
            p = p * _psnr_np(d["C"] / np.exp(th[2]), d["z"])
        elif form == "zfit":            # measured clutter: SNR = |dL| / sigma_bg(target scale); z fitted
            p = p * _psnr_np(d["cnr"], np.exp(th[2]))
        elif form == "dn":              # camera.py c_min_dn soft gate on the 8-bit DN difference
            c = np.exp(th[2])
            from scipy.special import ndtr
            p = p * ndtr((d["dn"] - c) / (0.3 * c))
        return np.clip(p, 1e-9, 1 - 1e-9)

    def nll(th):
        p = unpack(th)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    r = minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-4, fatol=1e-4))
    th = r.x
    par = [1 / (1 + np.exp(-th[0])), np.exp(th[1])] + [float(np.exp(t)) for t in th[2:]]
    return par, float(r.fun), th


def _fit_fixed(form, d, y, th0, g_log):
    """Fit A, N50 with the gate parameter fixed (log value g_log)."""
    from scipy.optimize import minimize
    from scipy.special import ndtr

    def nll(th):
        A = 1 / (1 + np.exp(-th[0]))
        p = A * _ttpf_np(d["c"], np.exp(th[1]))
        g = np.exp(g_log)
        if form == "kstruct":
            p = p * _psnr_np(d["C"] / g, d["z"])
        elif form == "zfit":
            p = p * _psnr_np(d["cnr"], g if g > 1e-5 else 0.0)
        elif form == "dn":
            p = p * ndtr((d["dn"] - g) / (0.3 * g))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    r = minimize(nll, th0, method="Nelder-Mead", options=dict(maxiter=2000, xatol=1e-4, fatol=1e-4))
    return [1 / (1 + np.exp(-r.x[0])), float(np.exp(r.x[1]))], float(r.fun), r.x


def _fit_boot(form, d, y, blocks, x0, nboot=150, seed=0):
    par, nll, th = _fit(form, d, y, x0)
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    idx_by = {b: np.where(blocks == b)[0] for b in ub}
    bs = []
    for _ in range(nboot):
        pick = rng.choice(ub, size=len(ub), replace=True)
        ii = np.concatenate([idx_by[b] for b in pick])
        dd = {k: v[ii] for k, v in d.items()}
        bs.append(_fit(form, dd, y[ii], th)[0])
    bs = np.array(bs)
    return par, nll, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)


def _load_pohang(out):
    obj = _read(os.path.join(out, "camera_pohang_objects.csv"))
    return obj


def _ranges(obj):
    """Best range per object: lidar (>= 3 points) else stereo (ZNCC >= 0.8, uniqueness >= 0.05) with the disparity
    offset d0 calibrated per sequence against lidar ranges of 20-80 m objects. Returns dict key -> (r, src) and d0s."""
    d0 = {}
    for seq in sorted({o["seq"] for o in obj}):
        res = []
        for o in obj:
            if o["seq"] != seq:
                continue
            r, n, dp, zc, uq = _f(o, "range_m"), _f(o, "n_lidar", 0), _f(o, "disp_px"), _f(o, "disp_zncc"), \
                _f(o, "disp_uniq")
            if n >= 5 and 20 <= r <= 80 and zc >= 0.8 and uq >= 0.05 and abs(dp) < 79:
                res.append(dp - F_LEFT * BASE_LR / r)
        d0[seq] = (float(np.median(res)) if res else 0.0, len(res),
                   float(np.median(np.abs(np.array(res) - np.median(res)))) if res else float("nan"))
    rng = {}
    for o in obj:
        key = (o["seq"], o["frame"], o["k"])
        r, n = _f(o, "range_m"), _f(o, "n_lidar", 0)
        if n >= 3 and r == r:
            rng[key] = (r, "lidar")
            continue
        dp, zc, uq = _f(o, "disp_px"), _f(o, "disp_zncc"), _f(o, "disp_uniq")
        dd = dp - d0[o["seq"]][0]
        if zc >= 0.8 and uq >= 0.05 and dd > 1.0 and abs(dp) < 79:
            rng[key] = (F_LEFT * BASE_LR / dd, "stereo")
    return rng, d0


def _test_split(tag, o):
    if not tag.startswith("pol"):
        return True
    return o["seq"] == "pohang00" or (o["seq"] == "pohang01" and not night_block_train(int(o["frame"])))


def _camera_spec_pohang(cammod=None, **kw):
    """Pohang stereo camera as a lumen CameraSpec: 2048 x 1080 at f = 1814.5 px. f_px matches an IMX265 (3.45 um)
    behind a 6.26 mm lens, i.e. the FLIR Blackfly S class lumen already models (ASV_BFS31S4C radiometry, ASSUMED:
    the dataset does not name the camera). 8-bit PNG output, sRGB-like transfer (ASSUMED), f/1.4 (ASSUMED), 10 fps.
    cammod: a camera module (default lumen.phys.camera; the pre-change one for before/after)."""
    if cammod is None:
        from lumen.phys import camera as cammod
    base = dict(pixel_um=3.45, n_h=2048, n_v=1080, focal_mm=F_LEFT * 3.45e-3, f_number=1.4, qe=cammod.QE_IMX265,
                fw_e=10970.0, out_bits=8, read_e=2.32, fps=10.0, t_min=13e-6, t_max=0.1, g_max=15.8, power_w=3.0,
                r_max=5000.0, oetf=2.0)
    base.update(kw)
    return cammod.make_spec(**base)


_CAP_FN = {}


def _model_pdet_camera(rows, spec, cammod=None):
    """camera.capability per object with matched geometry: target of the measured physical size (box px x range / f)
    on the boresight at the measured range, grey reflectance giving the measured linear Weber contrast against the
    model background (rho = rho_bg (1 + C)), ambient lux from the solar elevation, clear air, no lamps."""
    import jax
    import jax.numpy as jnp
    from lumen.core.types import Lights, SensorPose, TargetPhys
    from lumen.phys.medium import clear_air
    if cammod is None:
        from lumen.phys import camera as cammod
    if not rows:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    f32 = jnp.float32
    r = jnp.asarray([x["r"] for x in rows], f32)
    W = jnp.asarray([x["W"] for x in rows], f32)
    H = jnp.asarray([x["H"] for x in rows], f32)
    rho = jnp.asarray([max(1e-3, float(spec.rho_bg) * (1 + x["C"])) for x in rows], f32)
    lux = jnp.asarray([x["lux"] for x in rows], f32)
    key = id(cammod)
    if key not in _CAP_FN:
        L = Lights(jnp.zeros((1, 3)), jnp.array([[1.0, 0, 0]]), jnp.full(1, 0.5), jnp.zeros(1), jnp.ones(1),
                   jnp.zeros(1, jnp.int32), jnp.zeros(1))
        pose = SensorPose(jnp.zeros(3, f32), jnp.eye(3, dtype=f32))

        def one(spec_, r_, W_, H_, rho_, lux_):
            tgt = TargetPhys(W_, H_, jnp.full(3, rho_), f32(0.3), f32(0.0), f32(0.0), f32(0.0),
                             jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))
            med = clear_air(0.0)._replace(ambient_lux=lux_)
            c = cammod.capability(spec_, pose, L, jnp.zeros(1), jnp.array([r_, 0.0, 0.0]), tgt, med)
            return c.p_det, c.n_px, c.p_attr[0]
        _CAP_FN[key] = jax.jit(jax.vmap(one, in_axes=(None, 0, 0, 0, 0, 0)))
    p, npx, psh = _CAP_FN[key](spec, r, W, H, rho, lux)
    return np.asarray(p), np.asarray(npx), np.asarray(psh)


def stage_model(out=OUT, tags=("coco11x", "pol11s"), plots=True):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    obj = _load_pohang(out)
    frames = {(f["seq"], f["frame"]): f for f in _read(os.path.join(out, "camera_pohang_frames.csv"))}
    rng, d0 = _ranges(obj)
    okey = lambda o: (o["seq"], o["frame"], o["k"])
    summary = []

    # ---------------------------------------------------------------- 0. data inventory + annotator floor
    inv = []
    for cond, _, _ in CONDS:
        for cls in ("ship", "buoy"):
            S = [o for o in obj if _cond(_f(o, "sun_el_deg")) == cond and o["cls"] == cls]
            if not S:
                continue
            h = np.array([_f(o, "h_px") for o in S])
            w = np.array([_f(o, "w_px") for o in S])
            nr = sum(1 for o in S if okey(o) in rng)
            nl = sum(1 for o in S if okey(o) in rng and rng[okey(o)][1] == "lidar")
            rr = np.array([rng[okey(o)][0] for o in S if okey(o) in rng])
            luma = np.array([_f(frames[(o["seq"], o["frame"])], "luma_mean") for o in S])
            inv.append([cond, cls, len(S), len({(o["seq"], o["frame"]) for o in S}), nl, nr - nl,
                        "%.1f" % np.percentile(h, 1), "%.1f" % np.percentile(h, 5), "%.1f" % np.median(h),
                        "%.1f" % np.percentile(w, 1), "%.1f" % np.percentile(w, 5), "%.1f" % np.median(w),
                        "%.0f" % (np.median(rr) if len(rr) else float("nan")),
                        "%.0f" % (np.percentile(rr, 90) if len(rr) else float("nan")), "%.1f" % np.median(luma)])
    _w(os.path.join(out, "camera_model_inventory.csv"), inv,
       ["cond", "cls", "n_obj", "n_frames", "n_range_lidar", "n_range_stereo", "h_px_p1", "h_px_p5", "h_px_med",
        "w_px_p1", "w_px_p5", "w_px_med", "range_med_m", "range_p90_m", "frame_luma_med"])
    _w(os.path.join(out, "camera_model_stereo_offset.csv"),
       [[s, "%.3f" % v[0], v[1], "%.3f" % v[2]] for s, v in d0.items()], ["seq", "d0_px", "n_calib", "mad_px"])
    # stereo vs lidar agreement (all ranges)
    sl = []
    for o in obj:
        r, n = _f(o, "range_m"), _f(o, "n_lidar", 0)
        dp, zc, uq = _f(o, "disp_px"), _f(o, "disp_zncc"), _f(o, "disp_uniq")
        if n >= 5 and r == r and zc >= 0.8 and uq >= 0.05 and abs(dp) < 79 and dp - d0[o["seq"]][0] > 1:
            sl.append((r, F_LEFT * BASE_LR / (dp - d0[o["seq"]][0])))
    sl = np.array(sl).reshape(-1, 2)
    st_rows = []
    for lo, hi in ((10, 30), (30, 60), (60, 100), (100, 160)):
        m = (sl[:, 0] >= lo) & (sl[:, 0] < hi)
        if m.sum():
            q = sl[m, 1] / sl[m, 0]
            st_rows.append([lo, hi, int(m.sum()), "%.3f" % np.median(q), "%.3f" % np.percentile(q, 16),
                            "%.3f" % np.percentile(q, 84)])
    _w(os.path.join(out, "camera_model_stereo_vs_lidar.csv"), st_rows,
       ["r_lo", "r_hi", "n", "median_stereo_over_lidar", "p16", "p84"])

    # ---------------------------------------------------------------- 1. geometry
    geo = []
    for cls in ("ship", "buoy"):
        S = [o for o in obj if o["cls"] == cls and o["truncated"] == "0" and okey(o) in rng
             and rng[okey(o)][1] == "lidar" and _f(o, "n_lidar", 0) >= 5]
        if len(S) < 5:
            continue
        r = np.array([rng[okey(o)][0] for o in S])
        h = np.array([_f(o, "h_px") for o in S])
        w = np.array([_f(o, "w_px") for o in S])
        Hm, Wm = h * r / F_LEFT, w * r / F_LEFT
        sl_h = np.polyfit(np.log(r), np.log(h), 1)[0]
        sl_w = np.polyfit(np.log(r), np.log(w), 1)[0]
        geo.append([cls, len(S), "%.2f" % np.percentile(Hm, 10), "%.2f" % np.median(Hm), "%.2f" % np.percentile(Hm, 90),
                    "%.2f" % np.percentile(Wm, 10), "%.2f" % np.median(Wm), "%.2f" % np.percentile(Wm, 90),
                    "%.2f" % sl_h, "%.2f" % sl_w, "%.0f" % np.min(r), "%.0f" % np.max(r)])
    # model geometry identity: camera.capability n_px for a target of the measured size at the measured range
    S = [o for o in obj if o["truncated"] == "0" and okey(o) in rng and rng[okey(o)][1] == "lidar"][:400]
    rows = [dict(r=rng[okey(o)][0], W=_f(o, "w_px") * rng[okey(o)][0] / F_LEFT,
                 H=_f(o, "h_px") * rng[okey(o)][0] / F_LEFT, C=0.5, lux=3e4) for o in S]
    if rows:
        _, npx, _ = _model_pdet_camera(rows, _camera_spec_pohang())
        meas = np.array([_f(o, "w_px") * _f(o, "h_px") for o in S])
        q = npx / meas
        geo.append(["model n_px / measured w*h (identity)", len(S), "", "%.4f" % np.median(q), "", "", "", "",
                    "", "", "", ""])
    _w(os.path.join(out, "camera_model_geometry.csv"), geo,
       ["cls", "n", "H_m_p10", "H_m_med", "H_m_p90", "W_m_p10", "W_m_med", "W_m_p90", "slope_logh_logr",
        "slope_logw_logr", "r_min", "r_max"])

    # ---------------------------------------------------------------- 2. recall tables, fits
    recall_bins, fit_rows, fa_out, contrast_rows = [], [], [], []
    curves = {}
    fitted = {}
    for tag in tags:
        rp = os.path.join(out, "camera_recall_%s.csv" % tag)
        if not os.path.exists(rp):
            continue
        rec = {(r["seq"], r["frame"], r["k"]): r for r in _read(rp)}
        col = "boat@0.25" if tag.startswith("coco") else None
        for cond, _, _ in CONDS:
            for cls in ("ship", "buoy"):
                if tag.startswith("coco") and cls == "buoy":
                    ccol = "any@0.25"
                else:
                    ccol = col or ("%s@0.25" % cls)
                S = [o for o in obj if _cond(_f(o, "sun_el_deg")) == cond and o["cls"] == cls and o["truncated"] == "0"
                     and okey(o) in rec and rec[okey(o)].get(ccol, "") != "" and _test_split(tag, o)]
                if len(S) < 30:
                    continue
                y = np.array([float(rec[okey(o)][ccol]) > 0 for o in S], float)
                w = np.array([_f(o, "w_px") for o in S])
                h = np.array([_f(o, "h_px") for o in S])
                lb, ln = np.array([_f(o, "lin_box_mean") for o in S]), np.array([_f(o, "lin_nbr_mean") for o in S])
                ls = np.array([_f(o, "lin_nbr_std_lr") for o in S])
                C = np.abs(lb - ln) / np.maximum(ln, 1e-6)
                cnr = np.abs(lb - ln) / np.maximum(ls, 1e-7)
                kmeas = ls / np.maximum(ln, 1e-6)
                dn = np.array([_f(o, "dn_best_band") for o in S])
                blocks = np.array(["%s:%d" % (o["seq"], int(o["frame"]) // BLOCK) for o in S])
                ok = np.isfinite(C) & np.isfinite(cnr) & np.isfinite(dn)
                contrast_rows.append([tag, cond, cls, int(ok.sum()), "%.3f" % np.nanmedian(C),
                                      "%.3f" % np.nanpercentile(C, 25), "%.3f" % np.nanpercentile(C, 75),
                                      "%.4f" % np.nanmedian(kmeas), "%.4f" % np.nanpercentile(kmeas, 25),
                                      "%.4f" % np.nanpercentile(kmeas, 75), "%.2f" % np.nanmedian(cnr),
                                      "%.1f" % np.nanmedian(dn)])
                # binned recall vs cycles (width/2) and vs h
                for var, x, edges in (("cycles_w", w / 2, [0, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 2000]),
                                      ("h_px", h, [0, 12, 16, 24, 32, 48, 64, 96, 128, 256, 2000])):
                    for lo, hi in zip(edges[:-1], edges[1:]):
                        m = (x >= lo) & (x < hi)
                        if m.sum() >= 10:
                            k = int(y[m].sum())
                            ci = _wilson(k, int(m.sum()))
                            recall_bins.append([tag, cond, cls, var, lo, hi, int(m.sum()), "%.3f" % (k / m.sum()),
                                                "%.3f" % ci[0], "%.3f" % ci[1]])
                            curves.setdefault((tag, cond, cls, var), []).append(
                                (float(np.median(x[m])), k / m.sum(), ci[0], ci[1], int(m.sum())))
                # range bins
                rr = np.array([rng[okey(o)][0] if okey(o) in rng else np.nan for o in S])
                for lo, hi in ((0, 30), (30, 60), (60, 100), (100, 150), (150, 250), (250, 400), (400, 800),
                               (800, 3000)):
                    m = (rr >= lo) & (rr < hi)
                    if m.sum() >= 10:
                        k = int(y[m].sum())
                        ci = _wilson(k, int(m.sum()))
                        recall_bins.append([tag, cond, cls, "range_m", lo, hi, int(m.sum()), "%.3f" % (k / m.sum()),
                                            "%.3f" % ci[0], "%.3f" % ci[1]])
                # recall vs measured contrast for objects above the size knee (h >= 32 px)
                big = (h >= 32) & ok
                for var, x, edges in (("C_lin", C, [0, 0.05, 0.1, 0.2, 0.4, 0.8, 100]),
                                      ("cnr", cnr, [0, 0.25, 0.5, 1, 2, 4, 1000]),
                                      ("dn_best_band", dn, [0, 1, 2, 4, 8, 16, 1000])):
                    for lo, hi in zip(edges[:-1], edges[1:]):
                        m = big & (x >= lo) & (x < hi)
                        if m.sum() >= 10:
                            k = int(y[m].sum())
                            ci = _wilson(k, int(m.sum()))
                            recall_bins.append([tag, cond, cls, var + "|h>=32", lo, hi, int(m.sum()),
                                                "%.3f" % (k / m.sum()), "%.3f" % ci[0], "%.3f" % ci[1]])
                if y.sum() < 5:
                    fit_rows.append([tag, cond, cls, "-", "-", len(y), "%.3f" % y.mean(), "too few detections",
                                     "", "", "", "", ""])
                    continue
                # fits
                for cdef, cval in (("w/2", w / 2), ("min_wh/2", np.minimum(w, h) / 2), ("sqrt_wh/2",
                                                                                          np.sqrt(w * h) / 2)):
                    d = dict(c=cval[ok], C=C[ok], cnr=cnr[ok], dn=dn[ok], z=_z_fa(w[ok] * h[ok]))
                    par, nll, lo, hi = _fit_boot("ttpf", d, y[ok], blocks[ok], np.array([1.5, np.log(4.0)]),
                                                 nboot=100)
                    span = np.log10(np.maximum(hi[1:], 1e-12) / np.maximum(lo[1:], 1e-12))
                    note = "not identifiable (CI > 2 decades)" if np.any(span > 2) else ""
                    fit_rows.append([tag, cond, cls, cdef, "A*TTPF", int(ok.sum()), "%.3f" % y[ok].mean(),
                                     "A=%.4g;N50=%.4g" % tuple(par), ";".join("%.4g" % v for v in lo),
                                     ";".join("%.4g" % v for v in hi), "%.1f" % nll, "%.1f" % (2 * nll + 4), note])
                    fitted[(tag, cond, cls, cdef, "ttpf")] = (par, lo, hi)
                    if cdef != "w/2":
                        continue
                    # contrast / SNR gates: profile likelihood over the gate parameter (A, N50 refitted per point);
                    # MLE and the 95 % range (delta nll <= 1.92). Grid ends mean "bounded on one side only".
                    th0 = np.array([1.5, np.log(par[1])])
                    for form, grid, pname in (("kstruct", np.logspace(-4, 0, 25), "k_struct"),
                                              ("zfit", np.linspace(0.0, 8.0, 33), "z_clutter"),
                                              ("dn", np.logspace(-1, 1.5, 21), "c_min_dn")):
                        prof = []
                        for g in grid:
                            gl = np.log(max(g, 1e-6))
                            pf, nl, _ = _fit_fixed(form, d, y[ok], th0, gl)
                            prof.append((g, nl, pf))
                        nls = np.array([q[1] for q in prof])
                        kbest = int(np.argmin(nls))
                        inside = grid[nls <= nls[kbest] + 1.92]
                        gain = nll - nls[kbest]
                        fit_rows.append([tag, cond, cls, cdef, "A*TTPF*gate(%s)" % pname, int(ok.sum()),
                                         "%.3f" % y[ok].mean(),
                                         "A=%.4g;N50=%.4g;%s=%.4g" % (prof[kbest][2][0], prof[kbest][2][1], pname,
                                                                      grid[kbest]),
                                         "%s>=%.4g" % (pname, inside.min()), "%s<=%.4g" % (pname, inside.max()),
                                         "%.1f" % nls[kbest], "%.1f" % (2 * nls[kbest] + 6),
                                         "delta_nll vs no gate %.1f; grid %.3g-%.3g" % (gain, grid[0], grid[-1])])
                        fitted[(tag, cond, cls, cdef, form)] = ([prof[kbest][2][0], prof[kbest][2][1], grid[kbest]],
                                                                [0, 0, inside.min()], [0, 0, inside.max()])
        # false alarms per frame
        fp = os.path.join(out, "camera_fa_%s.csv" % tag)
        if os.path.exists(fp):
            fa = _read(fp)
            setname = "boat" if tag.startswith("coco") else "ship"
            for cond, _, _ in CONDS:
                F = [r for r in fa if _cond(_f(frames.get((r["seq"], r["frame"]), {}), "sun_el_deg")) == cond
                     and _test_split(tag, r)]
                if not F:
                    continue
                for thr in (0.1, 0.25, 0.5):
                    for sn in ((setname, "any") if tag.startswith("coco") else ("ship", "buoy")):
                        k = "fa_confs_%s" % sn
                        if k not in F[0]:
                            continue
                        n = [sum(1 for c in r[k].split(";") if c and float(c) >= thr) for r in F]
                        fa_out.append([tag, cond, sn, thr, len(F), "%.3f" % np.mean(n)])
    _w(os.path.join(out, "camera_model_recall_bins.csv"), recall_bins,
       ["detector", "cond", "cls", "var", "lo", "hi", "n", "recall", "ci_lo", "ci_hi"])
    _w(os.path.join(out, "camera_model_fits.csv"), fit_rows,
       ["detector", "cond", "cls", "cycles_def", "form", "n", "recall_mean", "params", "ci95_lo", "ci95_hi", "nll",
        "aic", "note"])
    _w(os.path.join(out, "camera_model_fa.csv"), fa_out, ["detector", "cond", "class_set", "conf_thr", "n_frames",
                                                          "fa_per_frame_unlabelled"])
    _w(os.path.join(out, "camera_model_contrast.csv"), contrast_rows,
       ["detector", "cond", "cls", "n", "C_lin_med", "C_lin_p25", "C_lin_p75", "k_struct_meas_med",
        "k_struct_meas_p25", "k_struct_meas_p75", "cnr_med", "dn_best_band_med"])

    # ---------------------------------------------------------------- 3. model vs data with matched geometry
    mv = []
    from lumen.phys import camera as cammod
    for tag in tags:
        rp = os.path.join(out, "camera_recall_%s.csv" % tag)
        if not os.path.exists(rp):
            continue
        rec = {(r["seq"], r["frame"], r["k"]): r for r in _read(rp)}
        for cond, _, _ in CONDS:
            ccol = "boat@0.25" if tag.startswith("coco") else "ship@0.25"
            S = [o for o in obj if _cond(_f(o, "sun_el_deg")) == cond and o["cls"] == "ship" and o["truncated"] == "0"
                 and okey(o) in rec and rec[okey(o)].get(ccol, "") != "" and okey(o) in rng and _test_split(tag, o)
                 and np.isfinite(_f(o, "lin_box_mean"))]
            if len(S) < 30:
                continue
            rows = []
            for o in S:
                r = rng[okey(o)][0]
                lb, ln = _f(o, "lin_box_mean"), _f(o, "lin_nbr_mean")
                rows.append(dict(r=r, W=_f(o, "w_px") * r / F_LEFT, H=_f(o, "h_px") * r / F_LEFT,
                                 C=(lb - ln) / max(ln, 1e-6), lux=lux_from_sun(_f(o, "sun_el_deg"))))
            y = np.array([float(rec[okey(o)][ccol]) > 0 for o in S], float)
            # camera.py (since 2026-12-06) counts cycles across min(w, h), so the fitted variants use the min_wh/2 fits;
            # p_max = 1 unless stated (the current default carries the fitted light-dependent p_max and N50)
            variants = [("lumen default (current camera.py: N50 and p_max light law; k_struct %.3g; c_min_dn %g)"
                         % (float(cammod.K_STRUCT), float(_camera_spec_pohang().c_min_dn)), _camera_spec_pohang())]
            ft = fitted.get((tag, cond, "ship", "min_wh/2", "ttpf"))
            if ft:
                variants.append(("fitted %s %s TTPF only (N50 %.2f min-dim)" % (tag, cond, ft[0][1]),
                                 _camera_spec_pohang(n50_det=ft[0][1], p_max=1.0)))
            rr = np.array([x["r"] for x in rows])
            if ft:
                variants.append(("fitted %s %s N50 x p_max (N50 %.2f min-dim, p_max %.2f)" % (tag, cond, ft[0][1],
                                                                                             ft[0][0]),
                                 _camera_spec_pohang(n50_det=ft[0][1], p_max=ft[0][0])))
            for vname, spec in variants:
                p, npx, _ = _model_pdet_camera(rows, spec)
                for lo, hi in ((0, 30), (30, 60), (60, 100), (100, 150), (150, 250), (250, 400), (400, 3000)):
                    m = (rr >= lo) & (rr < hi)
                    if m.sum() >= 10:
                        mv.append([tag, cond, vname, lo, hi, int(m.sum()), "%.3f" % y[m].mean(),
                                   "%.3f" % p[m].mean(), "%.1f" % np.median(np.sqrt(npx[m]))])
                mv.append([tag, cond, vname, "all", "", len(y), "%.3f" % y.mean(), "%.3f" % p.mean(), ""])
            # night/twilight: the canal is lit (street, quay and ship lights) and the model's ambient comes from the
            # sun only; sweep the effective ambient illuminance with the fitted N50 to see which level the data need
            if cond != "day" and ft:
                for lux in (0.03, 0.3, 3.0, 30.0):
                    rows_l = [dict(x, lux=lux) for x in rows]
                    p, npx, _ = _model_pdet_camera(rows_l, _camera_spec_pohang(n50_det=ft[0][1], p_max=1.0))
                    pc = np.clip(p, 1e-6, 1 - 1e-6)
                    ll = float(np.sum(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
                    vname = "fitted N50 %.1f, ambient %.2g lx (sweep)" % (ft[0][1], lux)
                    for lo, hi in ((0, 30), (30, 60), (60, 100), (100, 150), (150, 250), (250, 400), (400, 3000)):
                        m = (rr >= lo) & (rr < hi)
                        if m.sum() >= 10:
                            mv.append([tag, cond, vname, lo, hi, int(m.sum()), "%.3f" % y[m].mean(),
                                       "%.3f" % p[m].mean(), "%.1f" % np.median(np.sqrt(npx[m]))])
                    mv.append([tag, cond, vname, "all", "loglik %.1f" % ll, len(y), "%.3f" % y.mean(),
                               "%.3f" % p.mean(), ""])
    _w(os.path.join(out, "camera_model_vs_data.csv"), mv,
       ["detector", "cond", "model", "r_lo", "r_hi", "n", "recall_meas", "p_det_model", "sqrt_npx_med"])

    # ---------------------------------------------------------------- 4. recognition (ship vs buoy) given detection
    rec_rows = []
    rp = os.path.join(out, "camera_recall_pol11s.csv")
    if os.path.exists(rp):
        rec = {(r["seq"], r["frame"], r["k"]): r for r in _read(rp)}
        for cond, _, _ in CONDS:
            S = [o for o in obj if _cond(_f(o, "sun_el_deg")) == cond and o["truncated"] == "0" and okey(o) in rec
                 and _test_split("pol11s", o)]
            # detected class-agnostically; correct if the same-class matcher also found it
            det = [o for o in S if float(rec[okey(o)].get("any@0.25") or 0) > 0]
            if len(det) < 30:
                continue
            for cls in ("ship", "buoy"):
                dc = [o for o in det if o["cls"] == cls]
                if len(dc) < 10:
                    continue
                corr = np.array([float(rec[okey(o)].get("%s@0.25" % cls) or 0) > 0 for o in dc], float)
                h = np.array([_f(o, "h_px") for o in dc])
                sm = h < 24
                rec_rows.append([cond, cls, len(dc), "%.3f" % corr.mean(), int(sm.sum()),
                                 "%.3f" % (corr[sm].mean() if sm.any() else float("nan"))])
    _w(os.path.join(out, "camera_model_recognition.csv"), rec_rows,
       ["cond", "cls", "n_detected_any_class", "frac_correct_class", "n_h_lt_24px", "frac_correct_h_lt_24px"])

    # ---------------------------------------------------------------- 5. consequence for lumen's ASV camera
    cons = []
    f_asv = float(cammod.ASV_BFS31S4C.f_px_air)
    for (tag, cond, cls, cdef, form), (par, lo, hi) in sorted(fitted.items()):
        if cdef != "min_wh/2" or form != "ttpf" or cls != "ship":
            continue
        for tname, Wt in (("0.45 m ball buoy", 0.45), ("1.8 m small boat (min dim)", 1.8)):
            # r50: A*TTPF = 0.5*A  <=>  cycles = N50  <=>  min(W, H) f / (2 r) = N50 (min_wh/2 convention)
            cons.append([tag, cond, tname, "%.2f" % par[1], "%.0f" % (Wt * f_asv / (2 * par[1])),
                         "%.0f" % (Wt * f_asv / (2 * hi[1])), "%.0f" % (Wt * f_asv / (2 * lo[1])),
                         "%.0f" % (Wt * f_asv / 2.0)])
    _w(os.path.join(out, "camera_model_asv_r50.csv"), cons,
       ["detector", "cond", "target", "N50_fit", "r_half_max_fit_m", "r_lo_m", "r_hi_m", "r_lumen_default_N50_1_m"])

    stage_model_thermal(out)
    stage_model_seepersea(out)
    if plots:
        _plots(out, curves, fitted)
    stage_phys(out)


def stage_model_thermal(out=OUT, tag="pol11s_tir"):
    """Thermal: measured apparent dT (box mean - same-size horizontal neighbours, K) and target-scale background
    std (K) vs the model's NETD; TIR-detector recall vs pixels across sqrt(w h) and fits of thermal.py's N50 and a
    clutter threshold; thermal.capability with matched geometry."""
    p = os.path.join(out, "camera_pohang_tir_objects.csv")
    if not os.path.exists(p):
        return
    obj = [o for o in _read(p) if o["truncated"] == "0" and np.isfinite(_f(o, "box_mean"))]
    rp = os.path.join(out, "camera_recall_%s.csv" % tag)
    rec = {(r["seq"], r["frame"], r["k"]): r for r in _read(rp)} if os.path.exists(rp) else {}
    okey = lambda o: (o["seq"], o["frame"], o["k"])
    rows, fits, mv = [], [], []
    for cond, _, _ in CONDS:
        for cls in ("ship", "buoy"):
            S = [o for o in obj if _cond(_f(o, "sun_el_deg")) == cond and o["cls"] == cls]
            if len(S) < 20:
                continue
            dT = np.array([_f(o, "box_mean") - _f(o, "nbr_mean") for o in S])
            dTp = np.array([_f(o, "box_p90") - _f(o, "nbr_mean") for o in S])
            sg = np.array([_f(o, "nbr_std_lr") for o in S])
            px = np.array([math.sqrt(_f(o, "w_px") * _f(o, "h_px")) for o in S])
            rows.append([cond, cls, len(S), "%.2f" % np.median(np.abs(dT)), "%.2f" % np.percentile(np.abs(dT), 25),
                         "%.2f" % np.percentile(np.abs(dT), 75), "%.2f" % np.median(dTp), "%.3f" % np.median(sg),
                         "%.3f" % np.percentile(sg, 75), "%.1f" % np.median(np.abs(dT) / 0.05),
                         "%.1f" % np.median(np.abs(dT) / np.maximum(sg, 1e-3)), "%.1f" % np.percentile(px, 5),
                         "%.1f" % np.median(px), "%.2f" % np.mean(dT > 0)])
            col = "%s@0.25" % cls
            T = [o for o in S if okey(o) in rec and rec[okey(o)].get(col, "") != "" and _test_split("pol", o)]
            if len(T) >= 30:
                y = np.array([float(rec[okey(o)][col]) > 0 for o in T], float)
                c = np.array([math.sqrt(_f(o, "w_px") * _f(o, "h_px")) for o in T])
                dt = np.array([abs(_f(o, "box_mean") - _f(o, "nbr_mean")) for o in T])
                s_ = np.array([_f(o, "nbr_std_lr") for o in T])
                blocks = np.array(["%s:%d" % (o["seq"], int(o["frame"]) // BLOCK) for o in T])
                if y.sum() >= 5:
                    for form, d, x0, names in (("ttpf", dict(c=c), [1.5, np.log(4.0)], ["A", "N50_px"]),
                                               ("zfit", dict(c=c, cnr=dt / np.maximum(s_, 1e-3)),
                                                [1.5, np.log(4.0), np.log(2.0)], ["A", "N50_px", "z_clutter"])):
                        par, nll, lo, hi = _fit_boot(form, d, y, blocks, np.array(x0, float), nboot=60)
                        fits.append([tag, cond, cls, form, len(y), "%.3f" % y.mean(),
                                     ";".join("%s=%.4g" % (a, b) for a, b in zip(names, par)),
                                     ";".join("%.4g" % v for v in lo), ";".join("%.4g" % v for v in hi)])
                for lo_, hi_ in ((0, 4), (4, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 64), (64, 1000)):
                    m = (c >= lo_) & (c < hi_)
                    if m.sum() >= 10:
                        k = int(y[m].sum())
                        ci = _wilson(k, int(m.sum()))
                        mv.append([tag, cond, cls, lo_, hi_, int(m.sum()), "%.3f" % (k / m.sum()), "%.3f" % ci[0],
                                   "%.3f" % ci[1], "%.3f" % np.mean(_ttpf_np(c[m], 1.5))])
    _w(os.path.join(out, "camera_model_thermal_contrast.csv"), rows,
       ["cond", "cls", "n", "absdT_med_K", "absdT_p25_K", "absdT_p75_K", "dT_p90_med_K", "sigma_bg_med_K",
        "sigma_bg_p75_K", "snr_model_med(absdT/NETD 0.05K)", "cnr_meas_med(absdT/sigma_bg)", "sqrt_wh_px_p5",
        "sqrt_wh_px_med", "frac_warmer"])
    _w(os.path.join(out, "camera_model_thermal_fits.csv"), fits,
       ["detector", "cond", "cls", "form", "n", "recall_mean", "params", "ci95_lo", "ci95_hi"])
    _w(os.path.join(out, "camera_model_thermal_recall.csv"), mv,
       ["detector", "cond", "cls", "sqrt_wh_lo", "sqrt_wh_hi", "n", "recall", "ci_lo", "ci_hi",
        "model_ttpf_N50_1.5_px"])


def stage_model_seepersea(out=OUT, tags=("coco11x_sps", "pol11s_sps")):
    p = os.path.join(out, "camera_seepersea_objects.csv")
    if not os.path.exists(p):
        return
    obj = [o for o in _read(p)]
    okey = lambda o: (o["seq"], o["frame"], o["k"])
    geo, recb, sps_fits = [], [], []
    for cls in ("buoy", "ship", "other"):
        S = [o for o in obj if o["cls"] == cls and o["truncated"] == "0" and _f(o, "range_m") > 1]
        if len(S) < 5:
            continue
        r = np.array([_f(o, "range_m") for o in S])
        h = np.array([_f(o, "h_px") for o in S])
        w = np.array([_f(o, "w_px") for o in S])
        H3, W3 = np.array([_f(o, "h3d_m") for o in S]), np.array([_f(o, "w3d_m") for o in S])
        hp = H3 * F_SPS / r          # pinhole prediction from the 3-D box
        lb = np.array([_f(o, "lin_box_mean") for o in S])
        ln = np.array([_f(o, "lin_nbr_mean") for o in S])
        ls = np.array([_f(o, "lin_nbr_std_lr") for o in S])
        geo.append([cls, len(S), "%.1f" % np.median(r), "%.1f" % np.percentile(r, 90), "%.2f" % np.median(H3),
                    "%.2f" % np.median(W3), "%.2f" % np.median(h / hp), "%.2f" % np.percentile(h / hp, 25),
                    "%.2f" % np.percentile(h / hp, 75), "%.1f" % np.percentile(h, 5), "%.1f" % np.median(h),
                    "%.2f" % np.polyfit(np.log(r), np.log(h), 1)[0],
                    "%.3f" % np.nanmedian(np.abs(lb - ln) / np.maximum(ln, 1e-6)),
                    "%.3f" % np.nanmedian(ls / np.maximum(ln, 1e-6)),
                    "%.3f" % np.nanpercentile(ls / np.maximum(ln, 1e-6), 25)])
    _w(os.path.join(out, "camera_model_seepersea_geometry.csv"), geo,
       ["cls", "n", "range_med_m", "range_p90_m", "h3d_med_m", "w3d_med_m", "h_px_over_pinhole_med", "p25", "p75",
        "h_px_p5", "h_px_med", "slope_logh_logr", "C_lin_med", "k_struct_meas_med", "k_struct_meas_p25"])
    for tag in tags:
        rp = os.path.join(out, "camera_recall_%s.csv" % tag)
        if not os.path.exists(rp):
            continue
        rec = {(r["seq"], r["frame"], r["k"]): r for r in _read(rp)}
        for cls in ("buoy", "ship"):
            for cond in ("dawn(sun<8)", "day"):
                col = ("boat@0.25" if cls == "ship" else "any@0.25") if tag.startswith("coco") else "%s@0.25" % cls
                S = [o for o in obj if o["cls"] == cls and o["truncated"] == "0" and okey(o) in rec
                     and rec[okey(o)].get(col, "") != "" and ((_f(o, "sun_el_deg") < 8) == (cond != "day"))]
                if len(S) < 10:
                    continue
                y = np.array([float(rec[okey(o)][col]) > 0 for o in S], float)
                h = np.array([_f(o, "h_px") for o in S])
                r = np.array([_f(o, "range_m") for o in S])
                w = np.array([_f(o, "w_px") for o in S])
                if y.sum() >= 10:
                    blocks = np.array(["%s:%d" % (o["seq"], int(o["frame"]) // 100) for o in S])
                    par, nll, lo_, hi_ = _fit_boot("ttpf", dict(c=np.minimum(w, h) / 2), y, blocks,
                                                   np.array([1.5, np.log(4.0)]), nboot=100)
                    sps_fits.append([tag, cond, cls, "min_wh/2", len(y), "%.3f" % y.mean(),
                                     "A=%.4g;N50=%.4g" % tuple(par), ";".join("%.4g" % v for v in lo_),
                                     ";".join("%.4g" % v for v in hi_)])
                for var, x, edges in (("h_px", h, [0, 6, 8, 12, 16, 24, 32, 64, 1000]),
                                      ("range_m", r, [0, 10, 20, 30, 50, 80, 150, 1000])):
                    for lo, hi in zip(edges[:-1], edges[1:]):
                        m = (x >= lo) & (x < hi)
                        if m.sum() >= 8:
                            k = int(y[m].sum())
                            ci = _wilson(k, int(m.sum()))
                            recb.append([tag, cond, cls, var, lo, hi, int(m.sum()), "%.3f" % (k / m.sum()),
                                         "%.3f" % ci[0], "%.3f" % ci[1]])
    _w(os.path.join(out, "camera_model_seepersea_fits.csv"), sps_fits,
       ["detector", "cond", "cls", "cycles_def", "n", "recall_mean", "params", "ci95_lo", "ci95_hi"])
    _w(os.path.join(out, "camera_model_seepersea_recall.csv"), recb,
       ["detector", "cond", "cls", "var", "lo", "hi", "n", "recall", "ci_lo", "ci_hi"])


def _plots(out, curves, fitted):
    """3 PNGs: recall vs cycles (with fitted TTPF and lumen's default), recall vs range (data vs model), thermal."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"day": "#257de0", "twilight": "#f47230", "night": "#00b894"}
    mk = {"day": "o", "twilight": "s", "night": "^"}
    ink, ink2 = "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False})
    tags = [t for t in ("coco11x", "pol11s") if any(k[0] == t for k in curves)]
    title = {"coco11x": "YOLO11x COCO 'boat' (off the shelf)", "pol11s": "YOLO11s fine-tuned on PoLaRIS (held out)"}
    fig, axs = plt.subplots(1, max(len(tags), 1), figsize=(5.2 * max(len(tags), 1), 3.8), squeeze=False)
    xs = np.logspace(np.log10(2), np.log10(1000), 200)
    for ax, tag in zip(axs[0], tags):
        for cond in ("day", "twilight", "night"):
            c = curves.get((tag, cond, "ship", "cycles_w"))
            if not c:
                continue
            a = np.array(c)
            ax.errorbar(a[:, 0], a[:, 1], yerr=[np.maximum(a[:, 1] - a[:, 2], 0), np.maximum(a[:, 3] - a[:, 1], 0)],
                        fmt=mk[cond], ms=5,
                        color=col[cond], lw=1, capsize=0, label=cond)
            f = fitted.get((tag, cond, "ship", "w/2", "ttpf"))
            if f:
                ax.plot(xs, f[0][0] * _ttpf_np(xs, f[0][1]), color=col[cond], lw=2)
                ax.text(xs[-1], f[0][0], " N50=%.0f" % f[0][1], color=ink, fontsize=8, va="center")
        ax.plot(xs, _ttpf_np(xs, 1.0), color=ink2, lw=1.5, ls="--", label="lumen default N50=1")
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("cycles across width (w_px / 2)")
        ax.set_ylabel("ship recall (conf 0.25)")
        ax.set_title(title.get(tag, tag), fontsize=9, color=ink)
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "camera_recall_vs_cycles.png"), dpi=130)
    plt.close(fig)
    # recall vs range: data and model (matched geometry)
    mv = _read(os.path.join(out, "camera_model_vs_data.csv")) if os.path.exists(
        os.path.join(out, "camera_model_vs_data.csv")) else []
    mv = [r for r in mv if r["detector"] == "pol11s" and r["r_lo"] != "all" and "sweep" not in r["model"]]
    if mv:
        conds = [c for c in ("day", "twilight", "night") if any(r["cond"] == c for r in mv)]
        fig, axs = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.6), squeeze=False, sharey=True)
        for ax, cond in zip(axs[0], conds):
            R = [r for r in mv if r["cond"] == cond]
            models = [m for m in dict.fromkeys(r["model"] for r in R) if "k_struct" not in m or "default" in m]
            for j, m in enumerate(models):
                S = [r for r in R if r["model"] == m]
                x = [0.5 * (float(r["r_lo"]) + min(float(r["r_hi"]), 600)) for r in S]
                if j == 0:
                    ax.plot(x, [float(r["recall_meas"]) for r in S], marker=mk[cond], color=col[cond], lw=2,
                            label="measured recall")
                ax.plot(x, [float(r["p_det_model"]) for r in S], color=[ink2, ink, "#6a4ce2"][j % 3], lw=1.5,
                        ls=["--", "-", ":"][j % 3], label=m.split(" (")[0])
            ax.set_title("%s (ships, held-out frames)" % cond, fontsize=9, color=ink)
            ax.set_xlabel("range (m)")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.25, lw=0.5)
            ax.legend(frameon=False, fontsize=7)
        axs[0][0].set_ylabel("P(detect)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "camera_recall_vs_range.png"), dpi=130)
        plt.close(fig)
    # thermal: measured dT vs background clutter vs NETD
    p = os.path.join(out, "camera_pohang_tir_objects.csv")
    if os.path.exists(p):
        T = [o for o in _read(p) if o["truncated"] == "0" and np.isfinite(_f(o, "box_mean"))]
        fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
        ax = axs[0]
        for cond in ("day", "twilight", "night"):
            S = [o for o in T if _cond(_f(o, "sun_el_deg")) == cond]
            if len(S) < 20:
                continue
            dT = np.sort(np.abs([_f(o, "box_mean") - _f(o, "nbr_mean") for o in S]))
            sg = np.sort([_f(o, "nbr_std_lr") for o in S])
            q = np.arange(1, len(dT) + 1) / len(dT)
            ax.plot(np.maximum(dT, 1e-3), q, color=col[cond], lw=2, label="|dT| target %s" % cond)
            ax.plot(np.maximum(sg, 1e-3), q, color=col[cond], lw=1.2, ls="--", label="background std %s" % cond)
        ax.axvline(0.05, color=ink, lw=1)
        ax.text(0.052, 0.05, "NETD 50 mK", fontsize=8, color=ink)
        ax.set_ylabel("cumulative fraction of labelled objects")
        ax.set_xscale("log")
        ax.set_xlabel("K")
        ax.set_title("TIR: target dT and target-scale background std", fontsize=9, color=ink)
        ax.legend(frameon=False, fontsize=7)
        ax = axs[1]
        tr = os.path.join(out, "camera_model_thermal_recall.csv")
        if os.path.exists(tr):
            R = [r for r in _read(tr) if r["cls"] == "ship"]
            for cond in ("day", "twilight", "night"):
                S = [r for r in R if r["cond"] == cond]
                if not S:
                    continue
                x = [np.sqrt(float(r["sqrt_wh_lo"]) * min(float(r["sqrt_wh_hi"]), 128) + 1) for r in S]
                y = [float(r["recall"]) for r in S]
                ax.errorbar(x, y, yerr=[[max(a - float(r["ci_lo"]), 0) for a, r in zip(y, S)],
                                        [max(float(r["ci_hi"]) - a, 0) for a, r in zip(y, S)]], fmt=mk[cond],
                            color=col[cond], label=cond, ms=5, lw=1)
            xs = np.logspace(0, 2.2, 100)
            ax.plot(xs, _ttpf_np(xs, 1.5), color=ink2, ls="--", label="thermal.py N50=1.5 px")
            ax.set_xscale("log")
            ax.set_xlabel("pixels across sqrt(w h)")
            ax.set_ylabel("ship recall, TIR detector")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.25, lw=0.5)
            ax.legend(frameon=False, fontsize=7)
            ax.set_title("TIR detector (fine-tuned) vs thermal.py", fontsize=9, color=ink)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "camera_thermal.png"), dpi=130)
        plt.close(fig)


# ======================================================================================== phys (before / after)
REV_BEFORE = "f410027"      # last commit before the 2026-12-06 camera/thermal change (N50 1, no p_max, NETD-only LWIR)
H_BINS = (12, 16, 24, 32, 48, 64, 96, 128, 256, 4000)
R_BINS = ((0, 30), (30, 60), (60, 100), (100, 150), (150, 250), (250, 400), (400, 3000))


def _module_at(rev, path, name):
    """Import a phys module as it was at git revision rev (for the before/after comparison)."""
    import importlib.util
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    src = subprocess.run(["git", "show", "%s:%s" % (rev, path)], capture_output=True, text=True, check=True,
                         cwd=root).stdout
    src = src.replace("from ..core.types", "from lumen.core.types")
    d = os.path.join(os.environ.get("TMPDIR") or os.path.join(root, ".tmp"), "camera_maritime_before")
    os.makedirs(d, exist_ok=True)
    fp = os.path.join(d, "%s_%s.py" % (name, rev))
    with open(fp, "w") as fh:
        fh.write(src)
    spec = importlib.util.spec_from_file_location("%s_%s" % (name, rev), fp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bin_compare(x, y, preds, edges, label_fmt="%g-%g"):
    """Per bin: n, measured recall, Wilson CI, and per model the mean prediction and whether it is inside the CI."""
    out = []
    pairs = edges if isinstance(edges[0], tuple) else list(zip(edges[:-1], edges[1:]))
    for lo, hi in pairs:
        m = (x >= lo) & (x < hi)
        if m.sum() < 10:
            continue
        k = int(y[m].sum())
        ci = _wilson(k, int(m.sum()))
        row = [label_fmt % (lo, hi), int(m.sum()), k / m.sum(), ci[0], ci[1]]
        for p in preds:
            pm = float(np.mean(p[m]))
            row += [pm, int(ci[0] <= pm <= ci[1])]
        out.append(row)
    return out


def _loglik(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def stage_phys(out=OUT):
    """Model vs data after the 2026-12-06 change of lumen/phys/camera.py and thermal.py, against the pre-change
    modules (git REV_BEFORE): (1) held-out ships, recall vs h_px and range per light condition, camera.capability with
    matched geometry; (2) day buoys: profile likelihood of k_struct (and c_min_dn) in camera.capability's own SNR
    form, then recall vs contrast; (3) LWIR: pooled N50 fit and thermal.capability vs data; (4) lumen's own
    scenarios (planner capability tables, plan/tables.py) for the ASV and ROV cameras, before vs after."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from scipy.optimize import minimize
    from lumen.phys import camera as cam_new
    cam_old = _module_at(REV_BEFORE, "lumen/phys/camera.py", "camera")
    obj = _load_pohang(out)
    rng, _ = _ranges(obj)
    okey = lambda o: (o["seq"], o["frame"], o["k"])
    rec = {(r["seq"], r["frame"], r["k"]): r for r in _read(os.path.join(out, "camera_recall_pol11s.csv"))}
    spec_old = _camera_spec_pohang(cam_old)
    spec_new = _camera_spec_pohang(cam_new)
    # ships are large structured targets: their measured gates are k_struct < 2e-4 and c_min_dn <= 0.3 DN (CHECK §3),
    # so the 'after' model uses the ship values; lumen's catalog targets (small, uniform) get the buoy-fitted defaults
    spec_new_ship = _camera_spec_pohang(cam_new, k_struct=1e-4, c_min_dn=0.1)

    H_NOM = {"ship": 4.4, "buoy": 6.3}      # median lidar-ranged heights (CHECK §1), for objects without a range

    def rows_for(cond, cls):
        """All held-out objects of the class (the population the N50 / p_max fits used). Objects without a lidar or
        stereo range get r from the pinhole with the class's median height: pixels (hence cycles) do not depend on
        it, the photon terms only weakly in clear air. Range bins use ranged objects only."""
        col = "%s@0.25" % cls
        S = [o for o in obj if _cond(_f(o, "sun_el_deg")) == cond and o["cls"] == cls and o["truncated"] == "0"
             and okey(o) in rec and rec[okey(o)].get(col, "") != "" and _test_split("pol11s", o)
             and np.isfinite(_f(o, "lin_box_mean"))]
        rows = []
        for o in S:
            ranged = okey(o) in rng
            r = rng[okey(o)][0] if ranged else H_NOM[cls] * F_LEFT / max(_f(o, "h_px"), 1.0)
            lb, ln = _f(o, "lin_box_mean"), _f(o, "lin_nbr_mean")
            rows.append(dict(r=r, W=_f(o, "w_px") * r / F_LEFT, H=_f(o, "h_px") * r / F_LEFT,
                             C=(lb - ln) / max(ln, 1e-6), lux=lux_from_sun(_f(o, "sun_el_deg")), h=_f(o, "h_px"),
                             w=_f(o, "w_px"), ranged=ranged))
        y = np.array([float(rec[okey(o)][col]) > 0 for o in S], float)
        return rows, y

    # ---------------------------------------------------------------- 1. ships: before vs after
    import jax.numpy as jnp
    vd, summ, lit_rows = [], [], []
    for cond, _, _ in CONDS:
        rows, y = rows_for(cond, "ship")
        if len(rows) < 30:
            continue
        p_old = _model_pdet_camera(rows, spec_old, cam_old)[0]
        p_new = _model_pdet_camera(rows, spec_new_ship, cam_new)[0]
        h = np.array([x["h"] for x in rows])
        rr = np.array([x["r"] if x["ranged"] else np.nan for x in rows])
        # reference: the A x TTPF(min(w, h) / 2) form fitted to these same objects (the best this form can do)
        par, _, _ = _fit("ttpf", dict(c=np.array([min(x["w"], x["h"]) / 2 for x in rows])), y,
                         np.array([1.5, np.log(9.0)]))
        p_ref = par[0] * _ttpf_np(np.array([min(x["w"], x["h"]) / 2 for x in rows]), par[1])
        n50, pmax = cam_new.detector_at(spec_new, np.median([x["lux"] for x in rows]))
        # the canal was lit (quay, street, ship lights) and lumen's world has no such light: add an effective local
        # illuminance L_c to the photon terms only, the detector regime staying the one the sky illuminance selects
        # (spec flattened at the condition's median sky lux). L_c is a nuisance parameter of this dataset, swept.
        p_lit, lit_best = p_new, (0.0, _loglik(y, p_new))
        if cond != "day":
            flat = spec_new_ship._replace(n50_det=jnp.full(3, n50, jnp.float32), p_max=jnp.full(3, pmax, jnp.float32))
            for lc in (0.3, 1.0, 3.0, 10.0):
                pl = _model_pdet_camera([dict(x, lux=x["lux"] + lc) for x in rows], flat, cam_new)[0]
                lit_rows.append([cond, lc, "%.1f" % _loglik(y, pl), "%.3f" % pl.mean(), "%.3f" % y.mean()])
                if _loglik(y, pl) > lit_best[1]:
                    p_lit, lit_best = pl, (lc, _loglik(y, pl))
        P = (p_old, p_new, p_lit, p_ref)
        for var, x, edges in (("h_px", h, H_BINS), ("range_m", rr, R_BINS)):
            for b in _bin_compare(x, y, P, edges):
                vd.append([cond, "ship", var] + b)
        B = _bin_compare(h, y, P, H_BINS) + _bin_compare(rr, y, P, R_BINS)
        nin = lambda j: "%d/%d" % (sum(b[j] for b in B), len(B))
        summ.append([cond, "ship", len(y), "%.3f" % y.mean(), "%.3f" % p_old.mean(), "%.3f" % p_new.mean(),
                     "%.3f" % p_lit.mean(), "%.3f" % p_ref.mean(), "%.1f" % _loglik(y, p_old),
                     "%.1f" % _loglik(y, p_new), "%.1f" % lit_best[1], "%.1f" % _loglik(y, p_ref), nin(6), nin(8),
                     nin(10), nin(12), "%.2f" % float(n50), "%.3f" % float(pmax), "%g" % lit_best[0],
                     "A %.3f N50 %.2f" % tuple(par[:2])])

    # ---------------------------------------------------------------- 2. day buoys: k_struct / c_min_dn profile
    rows, y = rows_for("day", "buoy")
    gate = []
    if len(rows) >= 30:
        cyc = np.array([min(x["w"], x["h"]) / 2 for x in rows])

        def fit_given(pg):
            def nll(th):
                p = np.clip(1 / (1 + np.exp(-th[0])) * _ttpf_np(cyc, np.exp(th[1])) * pg, 1e-9, 1 - 1e-9)
                return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
            r = minimize(nll, [1.0, np.log(8.0)], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-5))
            return 1 / (1 + np.exp(-r.x[0])), float(np.exp(r.x[1])), float(r.fun)
        prof = []
        for dn in (2.0, 5.6, 10.0, 13.3):
            for k in np.logspace(-4, -0.5, 36):
                sp = _camera_spec_pohang(cam_new, n50_det=0.0, p_max=1.0, k_struct=float(k), c_min_dn=dn)
                pg = _model_pdet_camera(rows, sp, cam_new)[0]
                A, N, nl = fit_given(pg)
                prof.append((dn, float(k), A, N, nl))
        best = min(prof, key=lambda q: q[4])
        for dn in (2.0, 5.6, 10.0, 13.3):
            P = [q for q in prof if q[0] == dn]
            b = min(P, key=lambda q: q[4])
            ks = [q[1] for q in P if q[4] <= b[4] + 1.92]
            gate.append(["c_min_dn %g" % dn, len(y), "%.4g" % b[1], "%.4g" % min(ks), "%.4g" % max(ks), "%.3f" % b[2],
                         "%.2f" % b[3], "%.2f" % b[4], "%.2f" % (b[4] - best[4]),
                         "%.2f" % (P[0][4] - b[4])])
        # recall vs contrast (h >= 32 px, as section 2), before / after
        p_old = _model_pdet_camera(rows, spec_old, cam_old)[0]
        p_new = _model_pdet_camera(rows, spec_new, cam_new)[0]
        # reference: buoy-specific A x TTPF x camera.py gate (the profile optimum, c_min_dn 2) fitted to these objects
        b2 = min([q for q in prof if q[0] == 2.0], key=lambda q: q[4])
        pg = _model_pdet_camera(rows, _camera_spec_pohang(cam_new, n50_det=0.0, p_max=1.0, k_struct=b2[1]), cam_new)[0]
        p_ref = b2[2] * _ttpf_np(cyc, b2[3]) * pg
        C = np.abs(np.array([x["C"] for x in rows]))
        hh = np.array([x["h"] for x in rows])
        big = hh >= 32
        P = (p_old, p_new, p_new, p_ref)
        cb = (0, 0.05, 0.1, 0.2, 0.4, 0.8, 100)
        for b in _bin_compare(C[big], y[big], tuple(p[big] for p in P), cb):
            vd.append(["day", "buoy", "C_lin|h>=32"] + b)
        for b in _bin_compare(hh, y, P, H_BINS):
            vd.append(["day", "buoy", "h_px"] + b)
        B = _bin_compare(hh, y, P, H_BINS) + _bin_compare(C[big], y[big], tuple(p[big] for p in P), cb)
        n50, pmax = cam_new.detector_at(spec_new, 3e4)
        nin = lambda j: "%d/%d" % (sum(b[j] for b in B), len(B))
        summ.append(["day", "buoy", len(y), "%.3f" % y.mean(), "%.3f" % p_old.mean(), "%.3f" % p_new.mean(),
                     "%.3f" % p_new.mean(), "%.3f" % p_ref.mean(), "%.1f" % _loglik(y, p_old),
                     "%.1f" % _loglik(y, p_new), "%.1f" % _loglik(y, p_new), "%.1f" % _loglik(y, p_ref), nin(6),
                     nin(8), nin(10), nin(12), "%.2f" % float(n50), "%.3f" % float(pmax), "0",
                     "A %.3f N50 %.2f k %.3g (buoy-specific)" % (b2[2], b2[3], b2[1])])
    _w(os.path.join(out, "camera_phys_buoy_gate.csv"), gate,
       ["gate", "n", "k_struct_mle", "k_lo95", "k_hi95", "A", "N50_min_dim", "nll", "dnll_vs_best", "dnll_k_floor_vs_best_k"])
    _w(os.path.join(out, "camera_phys_vs_data.csv"), vd,
       ["cond", "cls", "var", "bin", "n", "recall", "ci_lo", "ci_hi", "p_before", "in_ci_before", "p_after", "in_ci_after",
        "p_after_lit", "in_ci_after_lit", "p_ref_fit", "in_ci_ref_fit"])
    _w(os.path.join(out, "camera_phys_canal_light.csv"), lit_rows, ["cond", "L_c_lx", "loglik", "p_mean", "recall"])
    _w(os.path.join(out, "camera_phys_summary.csv"), summ,
       ["cond", "cls", "n", "recall", "p_before", "p_after", "p_after_lit", "p_ref_fit", "loglik_before",
        "loglik_after", "loglik_after_lit", "loglik_ref_fit", "in_ci_before", "in_ci_after", "in_ci_after_lit",
        "in_ci_ref_fit", "N50_after", "p_max_after", "L_c_lx", "ref_fit"])
    stage_phys_thermal(out)
    stage_phys_scenarios(out, cam_old)


def stage_phys_thermal(out=OUT, tag="pol11s_tir"):
    import jax
    import jax.numpy as jnp
    from lumen.core.types import Lights, SensorPose, TargetPhys
    from lumen.phys import thermal as th_new
    from lumen.phys.medium import clear_air
    th_old = _module_at(REV_BEFORE, "lumen/phys/thermal.py", "thermal")
    obj = [o for o in _read(os.path.join(out, "camera_pohang_tir_objects.csv")) if o["truncated"] == "0"
           and np.isfinite(_f(o, "box_mean"))]
    rec = {(r["seq"], r["frame"], r["k"]): r for r in _read(os.path.join(out, "camera_recall_%s.csv" % tag))}
    okey = lambda o: (o["seq"], o["frame"], o["k"])
    f32 = jnp.float32
    L = Lights(jnp.zeros((1, 3)), jnp.array([[1.0, 0, 0]]), jnp.zeros(1), jnp.zeros(1), jnp.ones(1),
               jnp.zeros(1, jnp.int32), jnp.zeros(1))
    R0 = 100.0
    rows_fit, rows_cmp = [], []
    for conds, name in ((("twilight", "night"), "twilight+night"), (("night",), "night"), (("twilight",), "twilight")):
        T = [o for o in obj if _cond(_f(o, "sun_el_deg")) in conds and o["cls"] == "ship" and okey(o) in rec
             and rec[okey(o)].get("ship@0.25", "") != "" and _test_split("pol", o)]
        y = np.array([float(rec[okey(o)]["ship@0.25"]) > 0 for o in T], float)
        w = np.array([_f(o, "w_px") for o in T])
        h = np.array([_f(o, "h_px") for o in T])
        c = np.sqrt(w * h)
        dT = np.array([abs(_f(o, "box_mean") - _f(o, "nbr_mean")) for o in T])
        blocks = np.array(["%s:%d" % (o["seq"], int(o["frame"]) // BLOCK) for o in T])
        par, nll, lo, hi = _fit_boot("ttpf", dict(c=c), y, blocks, np.array([1.5, np.log(10.0)]), nboot=100)
        rows_fit.append([name, len(y), "%.3f" % y.mean(), "%.3f" % par[0], "%.3f" % lo[0], "%.3f" % hi[0],
                         "%.2f" % par[1], "%.2f" % lo[1], "%.2f" % hi[1], "%.1f" % nll])
        if name != "twilight+night":
            continue
        # thermal.capability with matched geometry: target at R0 with the measured pixel extent, level view
        ifov = IFOV_TIR
        W = jnp.asarray(w * R0 * ifov, f32)
        H = jnp.asarray(h * R0 * ifov, f32)

        def run(mod, spec, dT_):
            def one(W_, H_, d_):
                tg = TargetPhys(W_, H_, jnp.full(3, 0.5), f32(0.3), f32(0.0), f32(0.0), d_, jnp.int32(0),
                                jnp.int32(0), jnp.int32(0))
                pose = SensorPose(jnp.array([0.0, 0.0, 0.5 * H_ + 1.0]), jnp.eye(3, dtype=f32))
                return mod.capability(spec, pose, L, jnp.zeros(1), jnp.array([R0, 0.0, 0.5 * H_ + 1.0]), tg,
                                      clear_air(0.0)).p_det
            return np.asarray(jax.jit(jax.vmap(one))(W, H, jnp.asarray(dT_, f32)))
        sp_old = th_old.boson640()._replace(ifov=f32(ifov))
        sp_new = th_new.boson640()._replace(ifov=f32(ifov))
        variants = [("before (N50 1.5 px; NETD only; measured |dT|)", run(th_old, sp_old, dT)),
                    ("after default (N50 %.1f px; sigma_clutter %.2f K; p_max 1; measured |dT|)"
                     % (float(sp_new.n50_det), float(sp_new.sigma_clutter)), run(th_new, sp_new, dT)),
                    ("after TTPF part only (|dT| 8 K; p_max 1)", run(th_new, sp_new, np.full_like(dT, 8.0))),
                    ("after TTPF part only (|dT| 8 K; p_max %.2f = weak-detector A)" % par[0],
                     run(th_new, sp_new._replace(p_max=f32(par[0])), np.full_like(dT, 8.0)))]
        for vname, p in variants:
            B = _bin_compare(c, y, (p,), (0, 8, 12, 16, 24, 32, 64, 1000))
            for b in B:
                rows_cmp.append([name, vname] + b[:5] + ["%.3f" % b[5], b[6]])
            rows_cmp.append([name, vname, "all", len(y), y.mean(), "", "", "%.3f" % p.mean(),
                             "loglik %.1f; bins in CI %d/%d" % (_loglik(y, p), sum(b[6] for b in B), len(B))])
    _w(os.path.join(out, "camera_phys_thermal_fit.csv"), rows_fit,
       ["cond", "n", "recall", "A", "A_lo", "A_hi", "N50_px_sqrt_wh", "N50_lo", "N50_hi", "nll"])
    _w(os.path.join(out, "camera_phys_thermal_vs_data.csv"), rows_cmp,
       ["cond", "model", "sqrt_wh_bin", "n", "recall", "ci_lo", "ci_hi", "p_model", "in_ci"])


def _r_cross(r, p, level=0.5):
    """Largest range at which p >= level (linear interpolation on the grid); 0 if never."""
    r, p = np.asarray(r), np.asarray(p)
    ok = np.where(p >= level)[0]
    if not len(ok):
        return 0.0
    i = ok[-1]
    if i == len(r) - 1:
        return float(r[-1])
    return float(r[i] + (p[i] - level) / max(p[i] - p[i + 1], 1e-9) * (r[i + 1] - r[i]))


def stage_phys_scenarios(out=OUT, cam_old=None):
    """Range at P_d 0.5 and P_id 0.5 (P_id = P_d x P(shape) x P(colour), as viz/atlas.py) in lumen's planner
    capability tables (plan/tables.py, the robot's own model: nominal grey targets, lamp co-aimed, full lamp), clear
    night, before vs after the camera/thermal change. Tables are built on nested range grids so short ranges are
    resolved."""
    import jax
    import jax.numpy as jnp
    from lumen.belief.model import MediumEst
    from lumen.phys import camera as cam_new
    from lumen.phys import thermal as th_new
    from lumen.platform import robot as Rb
    from lumen.plan import tables as TB
    from lumen.run import suites
    from lumen.world import catalog as Cat
    cam_old = cam_old or _module_at(REV_BEFORE, "lumen/phys/camera.py", "camera")
    th_old = _module_at(REV_BEFORE, "lumen/phys/thermal.py", "thermal")
    conds = {"asv": [("clear night 1 mlx", 0.0, 1 / 20000, 0.001)],
             "rov": [("clear c=0.15", 0.151, 1e-5, 0.001), ("coastal c=0.4", 0.398, 1e-5, 0.001)]}
    shapes = (("0.45 m ball", Cat.BALL), ("person in water", Cat.PERSON), ("can", Cat.CAN))
    rows = []
    for domain in ("asv", "rov"):
        suite = suites.real_suite(domain, with_thermal=(domain == "asv"))
        robot = suites.real_robot(domain, thermal=True) if domain == "asv" else suites.real_robot(domain)
        is_asv = domain == "asv"
        rs = Rb.init_state(robot.hull, jnp.array([0.0, 0.0, 0.0 if is_asv else -6.0]))
        cam = [s for s in suite if s.name == "cam"][0]
        old_spec = cam_old.ASV_BFS31S4C if is_asv else cam_old.UW_LOWLIGHT_HD
        variants = [("before", cam._replace(module=cam_old, spec=old_spec)),
                    ("after", cam),
                    ("after; id_ratio 6.4 (Johnson identification)", cam._replace(spec=cam.spec._replace(
                        id_ratio=jnp.float32(6.4)))),
                    ("after; day (well-lit) detector regime N50 9.1 p_max 0.95", cam._replace(spec=cam.spec._replace(
                        n50_det=jnp.full(3, cam_new.N50_DET_LIGHT[2], jnp.float32),
                        p_max=jnp.full(3, cam_new.P_MAX_LIGHT[2], jnp.float32)))),
                    ("after; off-domain COCO detector", cam._replace(spec=cam.spec._replace(
                        n50_det=jnp.asarray(cam_new.DETECTOR_COCO["n50_det"], jnp.float32),
                        p_max=jnp.asarray(cam_new.DETECTOR_COCO["p_max"], jnp.float32))))]
        if is_asv:
            th = [s for s in suite if s.name == "thermal"][0]
            variants += [("thermal before", th._replace(module=th_old, spec=th_old.boson640())),
                         ("thermal after", th)]
        builders = {}
        for cname, c530, iv, amb in conds[domain]:
            med = MediumEst(jnp.asarray(c530), jnp.asarray(iv), jnp.asarray(amb))
            for vname, slot in variants:
                mk = (id(slot.module), slot.name)
                if mk not in builders:
                    builders[mk] = jax.jit(lambda spec, rs_, med_, rmax, slot=slot: TB.build(
                        slot._replace(spec=spec), robot, rs_, med_, 0.0 if is_asv else 1.0, is_asv, rmax,
                        jnp.pi / 4))
                res = {}
                for rmax in ((15.0, 60.0, 600.0) if is_asv else (8.0, 30.0, 60.0)):
                    tab = builders[mk](slot.spec, rs, med, jnp.float32(rmax))
                    r = np.asarray(tab.r_grid)
                    li = 3 if slot.name == "cam" else 0
                    for sname, si in shapes:
                        pd = np.asarray(tab.pd[si, :, 0, li])
                        pid = pd * np.asarray(tab.p_shape[si, :, 0, li]) * np.asarray(tab.p_colour[si, :, 0, li])
                        if slot.name == "thermal":
                            pid = pd * np.asarray(tab.p_warm[si, :, 0, li])
                        for q, pv in (("pd", pd), ("pid", pid)):
                            res.setdefault((sname, q), []).append((_r_cross(r, pv), float(pv.max()), rmax))

                def pick(lst):
                    # the finest grid that resolves the crossing (inside 90 % of its range), else the longest grid
                    ok = [x for x in lst if 0.0 < x[0] < 0.9 * x[2]]
                    return (ok[0][0] if ok else lst[-1][0]), max(x[1] for x in lst)
                for sname, _ in shapes:
                    rd, pdm = pick(res[(sname, "pd")])
                    ri, pim = pick(res[(sname, "pid")])
                    rows.append([domain, cname, vname, sname, "%.1f" % rd, "%.2f" % pdm, "%.1f" % ri, "%.2f" % pim])
    _w(os.path.join(out, "camera_phys_scenarios.csv"), rows,
       ["domain", "cond", "model", "target", "r_pd50_m", "pd_max", "r_pid50_m", "pid_max"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pohang", "seepersea", "detect", "train", "tir8", "score", "model", "phys"])
    ap.add_argument("--data", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=2048)
    ap.add_argument("--sensor", default="left")
    ap.add_argument("--objects", default="camera_pohang_objects.csv")
    ap.add_argument("--seqs", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=2)
    a = ap.parse_args()
    if a.stage == "pohang":
        stage_pohang(a.data, a.labels, a.out, a.max_frames, a.seqs.split(",") if a.seqs else None)
    elif a.stage == "seepersea":
        stage_seepersea(a.data, a.out)
    elif a.stage == "train":
        stage_train(a.data, a.labels, a.weights, a.tag, a.sensor, a.imgsz, a.epochs, a.batch)
    elif a.stage == "tir8":
        stage_tir8(a.data)
    elif a.stage == "score":
        stage_score(a.tag, a.out, a.objects)
    elif a.stage == "model":
        stage_model(a.out)
    elif a.stage == "phys":
        stage_phys(a.out)
    elif a.stage == "detect":
        stage_detect(a.data, a.weights, a.tag, a.out, a.imgsz, sensor=a.sensor)


if __name__ == "__main__":
    main()
