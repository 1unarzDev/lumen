"""One belief / λ / track renderer shared by Fig. 1b and Fig. 6 (group A), reading a capture npz (capture_episode.py).

    import topdown as TD
    d = TD.load("/data/lumen/paper_viz/capture/asv_s4_k1000_dev.npz")
    i = TD.pick_track(d)                 # the rule-chosen track (stated in the Fig. 6 caption)
    ev = TD.events(d, i)                 # {1: t_lidar_first, 2: t_turn, 3: t_identified, 4: t_moves_on}
    TD.draw_map(ax, d, t, extent=(x0, x1, y0, y1), focus=i)

Glyph language (FIGURES.md §0): hollow sky ring = located, class unknown; filled ink dot = identified; golden wedge =
camera + lamp aim (alpha by lamp level); grey density = λ; black = occupied map cells; ink line = lumen's path;
dotted ink ring = truth (Fig. 6 only; the planner never sees it).
Identified = a reported track whose best shape and colour are both believed (max p_shape * max p_colour >= Q_ID),
the same quantity (pr_q) the trace records; located = a reported track below that.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style as S  # noqa: E402
import glyphs as G  # noqa: E402

Q_ID = 0.5          # class believed: max p_shape * max p_colour (pr_q in the trace)
D0 = {"asv": 3.0, "rov": 1.5}     # HOTA similarity scale (lumen.run.batch.D0): a track "is" a target within d0
GAZE_ON_DEG = 12.0  # camera + lamp aimed at the target (off-axis below this)
AWAY_DEG = 60.0     # ... and turned away (above this)


class Cap(dict):
    __getattr__ = dict.__getitem__


def load(path):
    z = np.load(path, allow_pickle=False)
    d = Cap({k: z[k] for k in z.files})
    d["row"] = json.loads(str(d["row"]))
    d["config"] = json.loads(str(d["config"]))
    d["slots"] = [str(s) for s in d["slots"]]
    d["path"] = path
    return d


def k_of(d, t):
    return int(np.argmin(np.abs(d["t"] - t)))


def e_of(d, t):
    """Last decision epoch at or before t."""
    return int(max(0, np.searchsorted(d["ep_t"], t, side="right") - 1))


def kt_of(d, t):
    return int(np.argmin(np.abs(d["trace_t"] - t)))


def off_axis_deg(d, i):
    """[steps] angle between the camera gaze and the bearing to true target i (deg)."""
    p = d["pos"][:, :2]
    g = d["gaze"][:, :2] - p
    v = d["gt_pos"][:, i] - p
    a = np.arctan2(v[:, 1], v[:, 0]) - np.arctan2(g[:, 1], g[:, 0])
    return np.degrees(np.abs(np.angle(np.exp(1j * a))))


def ranges(d, i):
    return np.linalg.norm(d["gt_pos"][:, i] - d["pos"][:, :2], axis=1)


def identified_series(d, i, domain="asv"):
    """[trace steps] bool: a reported track within d0 of target i with the correct class (scoring's notion)."""
    tt = d["trace_t"]
    pp = d["trace_pr_pos"][..., :2]
    out = np.zeros(len(tt), bool)
    found = np.zeros(len(tt), bool)
    for k in range(len(tt)):
        near = np.linalg.norm(pp[k] - d["trace_gt_pos"][k, i, :2], axis=1) < D0[domain]
        m = near & d["trace_pr_rep"][k] & d["trace_gt_alive"][k, i]
        found[k] = m.any()
        out[k] = (m & np.all(d["trace_pr_cls"][k] == d["trace_gt_cls"][k, i], axis=1)).any()
    return out, found


def pick_track(d, domain="asv"):
    """Rule (caption): among true targets first detected by lidar (strictly before the camera) and later identified,
    the one lidar found first; ties broken by the longer lidar range at that first detection."""
    li, ci = d["slots"].index("lidar" if "lidar" in d["slots"] else "sonar"), d["slots"].index("cam")
    st = d["t"]
    best = None
    for i in range(d["gt_pos"].shape[1]):
        fl = np.where(d["det"][:, li, i])[0]
        if not len(fl):
            continue
        fc = np.where(d["det"][:, ci, i])[0]
        if len(fc) and fc[0] <= fl[0]:
            continue
        ident, _ = identified_series(d, i, domain)
        if not ident.any():
            continue
        key = (st[fl[0]], -ranges(d, i)[fl[0]])
        if best is None or key < best[0]:
            best = (key, i)
    return None if best is None else best[1]


def events(d, i, domain="asv"):
    """Numbered events for track i: 1 lidar first detects it; 2 camera + lamp turn to it (start of the aimed look
    that resolves it); 3 identified; 4 moves on (gaze turns away after identification)."""
    li = d["slots"].index("lidar" if "lidar" in d["slots"] else "sonar")
    st = d["t"]
    off = off_axis_deg(d, i)
    lam = d["lamp_level"].max(1)
    t1 = st[np.where(d["det"][:, li, i])[0][0]]
    ident, _ = identified_series(d, i, domain)
    t3 = d["trace_t"][np.where(ident)[0][0]]
    k3 = k_of(d, t3)
    aimed = (off < GAZE_ON_DEG) & (lam > 0)
    k2 = k3
    # walk back from identification to the start of the aimed look (allow 2-s gaps)
    gap = int(round(2.0 / float(d["dt"])))
    k = k3
    while k > 0:
        win = aimed[max(0, k - gap):k]
        if not win.any():
            break
        k -= 1
        if aimed[k]:
            k2 = k
    if not aimed[max(0, k3 - gap):k3 + 1].any():           # identified without an aimed look: first aim after t1
        cand = np.where(aimed & (st >= t1) & (st <= t3))[0]
        k2 = cand[0] if len(cand) else k3
    after = np.where((off > AWAY_DEG) & (st > t3))[0]
    t4 = st[after[0]] if len(after) else st[-1]
    return {1: float(t1), 2: float(st[k2]), 3: float(t3), 4: float(t4)}


def track_state(d, k, ident="belief", domain="asv"):
    """Reported tracks at env step k: list of (x, y, identified, r, slot index).
    ident="belief": identified = class believed (q >= Q_ID); ident="correct": the reported class also equals the class
    of the nearest live true target within d0 (the scorer's notion; used where the figure shows truth)."""
    r = d["tr_r"][k]
    q = d["tr_ps"][k].max(1) * d["tr_pc"][k].max(1)
    kt = kt_of(d, d["t"][k])
    rep = d["trace_pr_rep"][kt]
    out = []
    for j in np.where(rep & (r > 0.05))[0]:
        x, y = d["tr_x"][k, j]
        ide = bool(q[j] >= Q_ID)
        if ident == "correct":
            gp = d["trace_gt_pos"][kt, :, :2]
            dist = np.linalg.norm(gp - d["trace_pr_pos"][kt, j, :2], axis=1)
            dist[~d["trace_gt_alive"][kt]] = np.inf
            g = int(np.argmin(dist))
            ide = bool(d["trace_pr_q"][kt, j] >= Q_ID and dist[g] < D0[domain]
                       and np.all(d["trace_pr_cls"][kt, j] == d["trace_gt_cls"][kt, g]))
        out.append((float(x), float(y), ide, float(r[j]), int(j)))
    return out


def draw_map(ax, d, t, extent=None, focus=None, truth_focus=False, trail_s=None, ring_r=1.2, dot_r=0.9,
             wedge_r=12.0, wedge_half=18.0, robot_s=4.0, lam_vmax=None, show_occ=True, lidar_reach=None,
             occ_thresh=0.7, path_lw=1.0, focus_mark=None, ident="belief", gaze_always=False, ring_color=None,
             robot_icon=True, lam_alpha=0.95, occ_smooth=False):
    """Belief at time t in world metres on `ax` (equal aspect). extent=(x0, x1, y0, y1) clips the view."""
    h = float(d["h"])
    nx, ny = int(d["nx"]), int(d["ny"])
    lf = int(d["lam_f"])
    e = e_of(d, t)
    k = k_of(d, t)
    W, H = nx * h, ny * h
    # λ (expected undetected targets per cell): warm-grey density
    lam = d["lam"][e]
    vmax = lam_vmax if lam_vmax is not None else max(float(np.percentile(d["lam"][0], 99)), 1e-6)
    z = np.clip(lam / vmax, 0, 1)
    rgba = S.LAMBDA_CMAP(z)
    rgba[..., 3] = np.clip(z, 0, 1) ** 0.8 * lam_alpha
    ax.imshow(rgba, extent=(0, W, 0, H), origin="lower", interpolation="bilinear", zorder=1)
    if show_occ:
        occ = d["occ"][e].astype(float) / 255.0
        m = np.zeros((ny, nx, 4))
        m[occ >= occ_thresh] = (0.04, 0.04, 0.04, 1.0)
        if occ_smooth:      # soft-edged obstacle mask (print): upsample the thresholded map 4x, then blur lightly
            from scipy.ndimage import gaussian_filter, zoom
            a_ = gaussian_filter(zoom((occ >= occ_thresh).astype(float), 4, order=1), 1.6)
            m = np.zeros(a_.shape + (4,))
            m[..., :3] = 0.04
            m[..., 3] = np.clip((a_ - 0.25) * 3.0, 0, 1)
            ax.imshow(m, extent=(0, W, 0, H), origin="lower", interpolation="bilinear", zorder=2)
        else:
            ax.imshow(m, extent=(0, W, 0, H), origin="lower", interpolation="nearest", zorder=2)
    # path so far
    p = d["pos"][: k + 1, :2]
    if trail_s is not None:
        p = p[max(0, k + 1 - int(trail_s / float(d["dt"]))):]
    ax.plot(p[:, 0], p[:, 1], color=S.INK, lw=path_lw, zorder=4, solid_capstyle="round", solid_joinstyle="round")
    # tracks
    for (x, y, ide, r, j) in track_state(d, k, ident=ident):
        if ide:
            G.dot(ax, x, y, dot_r, z=7)
        else:
            G.ring(ax, x, y, ring_r, lw=1.0, z=7, **({"color": ring_color} if ring_color else {}))
    # camera + lamp aim
    pos = d["pos"][k, :2]
    g = d["gaze"][k, :2] - pos
    hd = np.degrees(np.arctan2(g[1], g[0]))
    lv = float(d["lamp_level"][k].max())
    if lv > 0:
        G.wedge(ax, pos[0], pos[1], wedge_r, hd, wedge_half, alpha=0.30 + 0.45 * lv, z=5)
    else:      # camera aim with the lamp off: light gold fill (gaze_always) or outline only
        G.wedge(ax, pos[0], pos[1], wedge_r, hd, wedge_half, alpha=0.38 if gaze_always else 0.0, z=5)
    if lidar_reach:
        G.reach_ring(ax, pos[0], pos[1], lidar_reach, z=3)
    if focus is not None and truth_focus:
        gp = d["gt_pos"][k, focus]
        ax.add_patch(__import__("matplotlib").patches.Circle(gp, ring_r * 2.0, fc="none", ec=S.INK, lw=0.8,
                                                             ls=(0, (1, 1.3)), zorder=8))
    yaw = float(d["yaw"][k])
    if robot_icon:
        _robot(ax, pos[0], pos[1], yaw, robot_s)
    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    return k, e


def _robot(ax, x, y, yaw, s):
    """paperkit catamaran rotated to yaw (drawn into a temporary transform)."""
    import matplotlib.transforms as mt
    n0 = len(ax.patches)
    G.icons.catamaran(ax, 0.0, 0.0, s, z=9)
    tr = mt.Affine2D().rotate(yaw).translate(x, y) + ax.transData
    for p in ax.patches[n0:]:
        p.set_transform(tr)


def rotate_content(ax, deg):
    """Rotate everything drawn in data coordinates on `ax` by `deg` about the origin (for a wide layout of a map whose
    motion runs north-south). Call after drawing and set limits in the rotated frame afterwards."""
    import matplotlib.transforms as mt
    R = mt.Affine2D().rotate_deg(deg)
    for art in list(ax.patches) + list(ax.lines) + list(ax.images) + list(ax.texts) + list(ax.collections):
        t = art.get_data_transform() if hasattr(art, "get_data_transform") else art.get_transform()
        try:
            art.set_transform((t - ax.transData) + R + ax.transData)
        except Exception:
            pass
    return R
