"""Fig. 6 -- one track's life (group A): film strip of four belief windows + aligned time lanes.

    ~/lumen/.venv/bin/python viz/fig_tracklife.py [--cap /data/lumen/paper_viz/capture/asv_s5055_k2000.npz]

Episode: the illustrative ASV episode (analysis.json -> illustrative.asv.stack: seed 5055, stream 2000), re-simulated
by capture_episode.py at the final tag with the tuned knobs. Track rule (caption): the first true target whose first
detection came from lidar and that lumen later identified (topdown.pick_track).
Events (computed, not picked):
  1  lidar's first return from the target;
  2  start of the camera look (gaze within GAZE_ON of the target, 2-s gaps allowed) that ends in identification;
  3  identification: from here to the end of the window the reported class is correct and believed (q >= 0.5);
  4  moves on: the gaze stays more than AWAY degrees off the target for at least 3 s.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style as S  # noqa: E402
import glyphs as G  # noqa: E402
import topdown as TD  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

CAP = "/data/lumen/paper_viz/capture/asv_s5055_k2000.npz"
GAZE_ON, AWAY, AWAY_HOLD = 12.0, 60.0, 3.0


def track_class(d, i):
    """[trace steps] (found, correct, q) for the reported track nearest true target i (within d0)."""
    tt = d["trace_t"]
    out = np.zeros((len(tt), 3))
    for k in range(len(tt)):
        pp = d["trace_pr_pos"][k, :, :2]
        dist = np.linalg.norm(pp - d["trace_gt_pos"][k, i, :2], axis=1)
        m = d["trace_pr_rep"][k] & (dist < TD.D0["asv"])
        if not m.any():
            continue
        j = np.where(m)[0][np.argmin(dist[m])]
        out[k] = (1.0, float(np.all(d["trace_pr_cls"][k, j] == d["trace_gt_cls"][k, i])), d["trace_pr_q"][k, j])
    return out


def events(d, i, t_end=40.0):
    li = d["slots"].index("lidar")
    st = d["t"]
    off = TD.off_axis_deg(d, i)
    t1 = float(st[np.where(d["det"][:, li, i])[0][0]])
    tc = track_class(d, i)
    tt = d["trace_t"]
    ok = (tc[:, 1] > 0) & (tc[:, 2] >= TD.Q_ID)
    win = tt <= t_end
    k3t = None
    for k in range(len(tt)):
        if win[k] and ok[k:np.searchsorted(tt, t_end)].all():
            k3t = k
            break
    t3 = float(tt[k3t])
    k3 = TD.k_of(d, t3)
    aimed = off < GAZE_ON
    gap = int(round(2.0 / float(d["dt"])))
    k, k2 = k3, k3
    while k > 0:
        if not aimed[max(0, k - gap):k].any():
            break
        k -= 1
        if aimed[k]:
            k2 = k
    hold = int(round(AWAY_HOLD / float(d["dt"])))
    t4 = float(st[-1])
    for k in range(k3, len(st) - hold):
        if (off[k:k + hold] > AWAY).all():
            t4 = float(st[k])
            break
    return {1: t1, 2: float(st[k2]), 3: t3, 4: t4}, tc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", default=CAP)
    ap.add_argument("--out", default="tracklife")
    a = ap.parse_args()
    S.apply()
    d = TD.load(a.cap)
    i = TD.pick_track(d)
    ev, tc = events(d, i)
    rng = TD.ranges(d, i)
    off = TD.off_axis_deg(d, i)
    st = d["t"]
    print("track", i, "events", ev, "ranges", {n: round(float(rng[TD.k_of(d, t)]), 1) for n, t in ev.items()})

    W, H = S.FULL_W, 2.42
    fig = S.figure(W, H)
    # ---------------------------------------------------------------- film strip (same window in every panel)
    # the map is turned 90° clockwise so the robot's run (south to north in the world) reads left to right
    ext = (21.0, 47.5, -113.0, -93.0)          # rotated frame: x' = y, y' = -x (m)
    ml, mr, gap, MW = 0.004, 0.004, 0.006, 0.772
    pw = (MW - ml - 3 * gap) / 4
    ph_in = pw * W * (ext[3] - ext[2]) / (ext[1] - ext[0])
    top = 1 - 0.01
    pb = top - ph_in / H
    titles = {1: "lidar locates it", 2: "camera turns to it", 3: "identified", 4: "moves on, keeps it"}
    lam_vmax = max(float(np.percentile(d["lam"][0], 99)), 1e-6)
    for n in (1, 2, 3, 4):
        ax = fig.add_axes([ml + (n - 1) * (pw + gap), pb, pw, ph_in / H])
        t = ev[n]
        k, e = TD.draw_map(ax, d, t, extent=None, focus=i, truth_focus=True, ring_r=0.75, dot_r=0.6,
                           wedge_r=9.0, wedge_half=16.0, robot_s=3.2, lam_vmax=lam_vmax, ident="correct",
                           gaze_always=True, path_lw=0.9, lam_alpha=0.32)
        TD.rotate_content(ax, -90)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(S.GREY_L)
            sp.set_linewidth(0.5)
        ax.annotate(str(n), xy=(0.0, 1.0), xycoords="axes fraction", xytext=(7, -7), textcoords="offset points",
                    ha="center", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=30,
                    bbox=dict(boxstyle="circle,pad=0.2", fc=S.INK, ec="white", lw=0.5))
        ax.annotate(titles[n], xy=(0.0, 1.0), xycoords="axes fraction", xytext=(14, -7), textcoords="offset points",
                    ha="left", va="center", fontsize=S.FS_SMALL, color=S.INK, zorder=30,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
        ax.annotate(f"{t:.1f} s · {rng[k]:.0f} m away", xy=(0.0, 0.0), xycoords="axes fraction", xytext=(3, 3),
                    textcoords="offset points", ha="left", va="bottom", fontsize=S.FS_SMALL, color=S.INK2, zorder=30,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5))
        if n == 1:          # scale bar
            x0, y0 = ext[1] - 6.0, ext[3] - 2.2
            ax.plot([x0, x0 + 5], [y0, y0], color=S.INK, lw=1.0, solid_capstyle="butt", zorder=20)
            ax.text(x0 + 2.5, y0 - 0.5, "5 m", ha="center", va="top", fontsize=S.FS_SMALL, color=S.INK, zorder=20)

    # ---------------------------------------------------------------- lanes (aligned in time)
    t0, t1 = 0.0, 24.0
    lane_l, lane_r = 0.040, MW
    lanes_top = pb - 0.075
    lanes_bot = 0.115
    hs = [1.3, 1.0, 1.0]
    tot = lanes_top - lanes_bot
    ys, y = [], lanes_top
    for hh in hs:
        h = tot * hh / sum(hs)
        ys.append((y - h, h))
        y -= h
    axs = [fig.add_axes([lane_l, y0 + 0.012, lane_r - lane_l, h - 0.024]) for (y0, h) in ys]
    m = st <= t1
    li, ci = d["slots"].index("lidar"), d["slots"].index("cam")
    # lane 1: range to the target, with what the sensors returned from it on top
    ax = axs[0]
    ax.plot(st[m], rng[m], color=S.INK, lw=1.0)
    ax.vlines(st[m][d["det"][m, li, i]], 23.0, 26.0, color=S.SKY, lw=1.2)
    ax.vlines(st[m][d["det"][m, ci, i]], 16.5, 19.5, color=S.GOLD, lw=1.2)
    ax.set_ylim(0, 26)
    ax.set_yticks([10])
    gap_t = st[m][(rng[m] < 3.1) & (st[m] > ev[3] - 0.6)]
    if len(gap_t):
        ax.text((gap_t[0] + gap_t[-1]) / 2, 24.5, "too close\nfor lidar", fontsize=S.FS_SMALL, color=S.SKY_TXT,
                ha="center", va="center", linespacing=0.85)
    ax.text(t1 + 0.3, 24.5, "lidar returns", fontsize=S.FS_SMALL, va="center", ha="left", color=S.SKY_TXT)
    ax.text(t1 + 0.3, 18.0, "camera detections", fontsize=S.FS_SMALL, va="center", ha="left", color=S.GOLD_TXT)
    ax.text(t1 + 0.3, 6.0, "range to the target (m)", fontsize=S.FS_SMALL, va="center", ha="left", color=S.INK)
    # lane 2: camera aim off the target
    ax = axs[1]
    ax.fill_between(st[m], 0, 180, where=(off[m] < GAZE_ON), color=S.GOLD, alpha=0.35, lw=0, step="mid")
    ax.plot(st[m], off[m], color=S.GOLD_TXT, lw=0.9)
    ax.axhline(GAZE_ON, color=S.GOLD_TXT, lw=0.5, ls=(0, (2, 1.5)))
    ax.set_ylim(0, 180)
    ax.set_yticks([0, 180])
    ax.text(t1 + 0.3, 90, "camera aim off the\ntarget (°); band: < 12°", fontsize=S.FS_SMALL, va="center", ha="left",
            color=S.GOLD_TXT, linespacing=0.95)
    # lane 3: class belief of the reported track (q), wrong vs correct class
    ax = axs[2]
    tt = d["trace_t"]
    mt = tt <= t1
    q = np.where(tc[:, 0] > 0, tc[:, 2], np.nan)
    corr = tc[:, 1] > 0
    for k in np.where(mt)[0][:-1]:
        if np.isnan(q[k]):
            continue
        ax.plot([tt[k], tt[k + 1]], [q[k], q[k]], color=S.INK if corr[k] else S.GREY, lw=1.5 if corr[k] else 1.0,
                solid_capstyle="butt", ls="-" if corr[k] else (0, (2, 1)))
        if k + 1 < len(q) and not np.isnan(q[k + 1]):
            ax.plot([tt[k + 1]] * 2, [q[k], q[k + 1]], color=S.GREY_L, lw=0.5)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "1"])
    ax.text(t1 + 0.3, 0.95, "class belief q:", color=S.INK, fontsize=S.FS_SMALL, va="center", ha="left")
    ax.text(t1 + 0.3, 0.55, "— correct class", color=S.INK, fontsize=S.FS_SMALL, va="center", ha="left")
    ax.text(t1 + 0.3, 0.17, "- - wrong shape", color=S.GREY, fontsize=S.FS_SMALL, va="center", ha="left")
    for j, ax in enumerate(axs):
        ax.set_xlim(t0, t1)
        ax.tick_params(labelsize=S.FS_SMALL, length=2, pad=1)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if j < len(axs) - 1:
            ax.set_xticklabels([])
            ax.tick_params(axis="x", length=0)
            ax.spines["bottom"].set_visible(False)
        for n, t in ev.items():
            ax.axvline(t, color=S.INK, lw=0.5, ls=(0, (1, 1.2)), zorder=0)
    axs[-1].set_xlabel("time (s)", fontsize=S.FS_SMALL, labelpad=1)
    for n, t in ev.items():
        axs[0].annotate(str(n), xy=(t, 26.0), xycoords="data", xytext=(0, 5), textcoords="offset points",
                        ha="center", va="center", fontsize=6.0, color="white", fontweight="bold",
                        annotation_clip=False, bbox=dict(boxstyle="circle,pad=0.18", fc=S.INK, ec="white", lw=0.5))
    # legend for the map glyphs (right column)
    lx = MW + 0.02
    items = [("ring", "located, class not\nyet correct"), ("dot", "identified"),
             ("truth", "true position\n(planner never sees)"), ("wedge", "camera aim\n(lamp off)"),
             ("lam", "λ: not yet ruled out"), ("path", "lumen's path")]
    lg = fig.add_axes([lx, pb - 0.01, 1 - lx - mr, top - pb + 0.01])
    lg.set_xlim(0, 10)
    lg.set_ylim(0, len(items))
    lg.axis("off")
    for j, (kind, lab) in enumerate(items):
        y = len(items) - j - 0.5
        if kind == "ring":
            lg.add_patch(matplotlib.patches.Ellipse((0.8, y), 0.9, 0.42, fc="none", ec=S.SKY, lw=1.0))
        elif kind == "dot":
            lg.add_patch(matplotlib.patches.Ellipse((0.8, y), 0.75, 0.35, fc=S.INK, ec="white", lw=0.4))
        elif kind == "truth":
            lg.add_patch(matplotlib.patches.Ellipse((0.8, y), 1.0, 0.47, fc="none", ec=S.INK, lw=0.8,
                                                    ls=(0, (1, 1.3))))
        elif kind == "wedge":
            lg.add_patch(matplotlib.patches.Polygon([(0.1, y), (1.5, y + 0.25), (1.5, y - 0.25)], fc=S.GOLD,
                                                    alpha=0.45, ec=G.GOLD_D, lw=0.4))
        elif kind == "lam":
            lg.add_patch(matplotlib.patches.Rectangle((0.2, y - 0.2), 1.2, 0.4, fc=S.LAMBDA_CMAP(1.0), ec="none",
                                                      alpha=0.55))
        elif kind == "path":
            lg.plot([0.1, 1.5], [y, y], color=S.INK, lw=0.9)
        lg.text(2.0, y, lab, fontsize=S.FS_SMALL, va="center", ha="left", color=S.INK, linespacing=0.95)
    pdf = S.save(fig, a.out)
    print("wrote", pdf)


if __name__ == "__main__":
    main()
