"""Fig. 3 (system): one model of each sensor drives both belief and action.  -> figs/system.pdf (7.16 x 1.7 in)

    ~/lumen/.venv/bin/python papers/lumen_v1/viz/system.py [--tables /data/lumen/paper_viz/tables/tables_<tag>.csv]

Vector flow with icon cards; every box is labelled with what it decides. The only accent is lumen blue on the "same
tables" fork. Sparklines and the table thumbnail are the planner's own capability tables at the method tag
(viz/tables_dump.py: TB.build on the exported tag; ASV moonless night, ROV c = 0.8 m^-1), not hand-drawn curves.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style as S  # noqa: E402  (group B)
import glyphs as G  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle  # noqa: E402

TABLES = "/data/lumen/paper_viz/tables/tables_paper-method-v1-code.csv"
W, H = 7.16, 1.70
FS, FSS, FST = 7.5, 7.0, 8.0
GOLD_SEQ = LinearSegmentedColormap.from_list("gold_seq", ["#ffffff", "#f6e7a6", S.GOLD, "#8a6d00"])


def load_tables(path):
    t = defaultdict(list)
    for r in csv.DictReader(open(path)):
        t[(r["domain"], r["cond"], r["sensor"], r["shape"], float(r["lamp"]))].append(
            (float(r["r"]), float(r["pd"]), float(r["pid"]), float(r.get("pd_beam", r["pd"]))))
    return {k: np.array(sorted(v)) for k, v in t.items()}


def rbox(ax, x0, y0, w, h, fc="white", ec=S.GREY_L, lw=0.6, r=0.04, z=1, ls="-"):
    p = FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z,
                       ls=ls)
    ax.add_patch(p)
    return p


def arrow(ax, p0, p1, color=S.INK2, lw=0.8, style="-|>", hl=0.22, hw=0.12, z=3, ls="-", cs="arc3", shrink=0):
    a = FancyArrowPatch(p0, p1, arrowstyle=f"{style},head_length={hl},head_width={hw}" if style != "-" else "-",
                        color=color, lw=lw, zorder=z, linestyle=ls, connectionstyle=cs, shrinkA=shrink,
                        shrinkB=shrink, mutation_scale=10, joinstyle="miter", capstyle="butt")
    ax.add_patch(a)
    return a


def spark(fig, ax_main, x0, y0, w, h, curves, xlim=(0.5, 150.0)):
    """Tiny log-range axes at data coords of ax_main (inches); curves: list of (r, p, color, lw, ls)."""
    fx, fy = x0 / W, y0 / H
    a = fig.add_axes([fx, fy, w / W, h / H])
    a.set_xscale("log")
    a.set_xlim(*xlim)
    a.set_ylim(-0.04, 1.08)
    for r, p, c, lw, ls in curves:
        a.plot(r, p, color=c, lw=lw, ls=ls, solid_capstyle="round", clip_on=False)
    a.axhline(0, color=S.GREY_L, lw=0.4, zorder=0)
    a.axhline(1, color=S.GRID, lw=0.35, zorder=0)
    for xv in (1, 10, 100):
        a.axvline(xv, color=S.GRID, lw=0.35, zorder=0)
    a.axis("off")
    return a


def gauss_img(ax, x0, x1, y0, y1, blobs, z=3, n=120):
    """λ as a smooth warm-grey density (LAMBDA_CMAP) drawn on the main axes; blobs: (cx, cy, sigma, amp) inches."""
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, int(n * (y1 - y0) / (x1 - x0)))
    X, Y = np.meshgrid(xs, ys)
    Z = sum(a * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * s ** 2)) for cx, cy, s, a in blobs)
    rgba = S.LAMBDA_CMAP(np.clip(Z, 0, 1))
    rgba[..., 3] = np.clip(Z * 1.6, 0, 1) * 0.9
    ax.imshow(rgba, extent=(x0, x1, y0, y1), origin="lower", zorder=z, interpolation="bilinear")


SKY_SEQ = LinearSegmentedColormap.from_list("sky_seq", ["#ffffff", "#cfe8f7", S.SKY, "#1f6f9e"])


def text_w(fig, s, fs, **kw):
    t = fig.text(0, 0, s, fontsize=fs, **kw)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=TABLES)
    ap.add_argument("--name", default="system")
    a = ap.parse_args()
    T = load_tables(a.tables)

    S.apply()
    fig = plt.figure(figsize=(W, H))
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # ------------------------------------------------------------------ column geometry (inches)
    yT, yB = 1.50, 0.36            # content top / bottom
    xA0, xA1 = 0.03, 1.80          # sensor cards
    xB0, xB1 = 1.99, 2.99          # capability tables
    xD0, xD1 = 3.40, 5.12          # lookahead (top) + belief (bottom)
    xE0, xE1 = 5.36, 6.20          # commands
    xF0, xF1 = 6.36, 7.13          # world

    # "inside the robot" region tint (tables, belief, lookahead, commands)
    rbox(ax, xB0 - 0.07, 0.205, xE1 - xB0 + 0.12, yT - 0.205 + 0.035, fc=S.TINT, ec="none", r=0.06, z=0)
    ax.text(xB0 - 0.01, 0.255, "inside the robot", fontsize=FS, color=S.INK2, ha="left", va="center",
            style="italic", zorder=1)

    # phase headers
    hy = 1.605
    for x, t in (((xA0 + xA1) / 2, "MODEL"), ((xB0 + xB1) / 2, "TABLES"), ((xD0 + xD1) / 2, "DECIDE FROM BELIEF"),
                 ((xE0 + xE1) / 2, "ACT, every 4 s"), ((xF0 + xF1) / 2, "WORLD")):
        ax.text(x, hy, t, ha="center", va="center", fontsize=FSS, color=S.INK2, fontweight="bold")

    # ------------------------------------------------------------------ A. sensor cards
    camf = T[("asv", "night_moonless", "cam", "tall", 1.0)]
    cam0 = T[("asv", "night_moonless", "cam", "tall", 0.0)]
    DET_L, ID_D = "#efcf55", "#8a6d00"
    cards = [
        ("lidar", "where it is, far", G.lidar,
         [(T[("asv", "night_moonless", "lidar", "tall", 0.0)], 1, S.SKY, 1.1, "-")], ("ASV", 5.5, "center", 0.62)),
        ("sonar", "where, in murk", G.sonar,
         [(T[("rov", "c0.8", "sonar", "tall", 0.0)], 3, S.SKY, 1.1, "-")], ("ROV", 140, "right")),
        ("camera", "what it is, near", lambda ax_, x, y, s: G.icons.camera(ax_, x, y, s * 0.78),
         [(cam0, 2, S.GREY, 1.0, (0, (1, 1.2))), (camf, 1, DET_L, 1.1, "-"), (camf, 2, ID_D, 1.5, "-")],
         ("ASV", 140, "right")),
        ("lamp", "lights the camera", G.lamp, [], None, "power · aim"),
        ("modem", "teammates' tracks", G.modem, [], None, "rate · loss"),
    ]
    n = len(cards)
    gap = 0.028
    ch = (yT - yB - gap * (n - 1)) / n
    xs0 = xA0 + 1.00                                  # sparkline left
    sw = xA1 - xs0 - 0.04
    for i, (name, role, glyph, curves, tag, *note) in enumerate(cards):
        y1 = yT - i * (ch + gap)
        y0 = y1 - ch
        rbox(ax, xA0, y0, xA1 - xA0, ch, fc="white", ec=S.GREY_L, r=0.03, z=2)
        glyph(ax, xA0 + 0.13, (y0 + y1) / 2, 0.17)
        ax.text(xA0 + 0.27, y0 + ch * 0.68, name, fontsize=FS, fontweight="bold", color=S.INK, va="center",
                ha="left", zorder=3)
        ax.text(xA0 + 0.27, y0 + ch * 0.28, role, fontsize=FSS, color=S.INK2, va="center", ha="left", zorder=3)
        if curves:
            sa = spark(fig, ax, xs0, y0 + 0.03, sw, ch - 0.06, [(c[0][:, 0], c[0][:, c[1]], c[2], c[3], c[4])
                                                              for c in curves])
            if tag:
                sa.text(tag[1], tag[3] if len(tag) > 3 else 0.93, tag[0], fontsize=FSS, color=S.INK2, ha=tag[2],
                        va="top")
        else:
            ax.text(xs0 + sw / 2, (y0 + y1) / 2, note[0], fontsize=FSS, color=S.INK2,
                    ha="center", va="center", zorder=3)
    # shared range axis under the sparklines
    ya = yB - 0.05
    lo, hi = np.log10(0.5), np.log10(150.0)
    ax.plot([xs0, xs0 + sw], [ya, ya], color=S.GREY, lw=0.5)
    for v, lab in ((1, "1"), (10, "10"), (100, "100 m")):
        xv = xs0 + sw * (np.log10(v) - lo) / (hi - lo)
        ax.plot([xv, xv], [ya, ya + 0.025], color=S.GREY, lw=0.5)
        ax.text(xv, ya - 0.015, lab, fontsize=FSS, color=S.INK2, ha="center", va="top")
    ax.text(xs0 - 0.04, ya - 0.01, "P (0–1) vs range", fontsize=FSS, color=S.INK2, ha="right", va="center")
    # one legend for the column (curve kinds)
    lx, lyy = xA0 + 0.02, 0.150
    for lab, cs, lw_, ls_ in (("detect", (S.SKY, DET_L), 1.1, "-"), ("identify", (ID_D,), 1.5, "-"),
                              ("lamp off", (S.GREY,), 1.0, (0, (1, 1.2)))):
        for c in cs:
            ax.plot([lx, lx + 0.09], [lyy, lyy], color=c, lw=lw_, ls=ls_, solid_capstyle="butt")
            lx += 0.10
        ax.text(lx + 0.015, lyy, lab, fontsize=FSS, color=S.INK2, ha="left", va="center")
        lx += 0.015 + text_w(fig, lab, FSS) + 0.08
    ax.text(xA0 + 0.02, 0.062, "ASV: moonless night;  ROV: turbid water", fontsize=FSS, color=S.INK2, ha="left",
            va="center")

    # ------------------------------------------------------------------ B. capability tables
    by0, by1 = 0.53, 1.42
    rbox(ax, xB0, by0, xB1 - xB0, by1 - by0, fc="white", ec=S.INK2, lw=0.7, r=0.05, z=2)
    bx_ = xB0 + 0.06
    ax.text(bx_, by1 - 0.08, "capability tables", fontsize=FST, fontweight="bold", color=S.INK, va="center", zorder=3)
    ax.text(bx_, by1 - 0.24, "What can a sensor\ntell me here?", fontsize=FS, color=S.INK, va="center",
            style="italic", zorder=3, linespacing=1.0)
    # thumbnail: lidar P(detect) over range in clear air and two fogs (the real tables): the believed medium matters
    conds = (("clear", "night_moonless"), ("fog 200 m", "fog_200m"), ("fog 50 m", "fog_50m"))
    lid = T[("asv", "night_moonless", "lidar", "tall", 0.0)]
    rr = lid[:, 0]
    keep = (rr >= 1.0) & (rr <= 131)
    Z = np.stack([T[("asv", c, "lidar", "tall", 0.0)][keep, 1] for _, c in conds])
    lw_lab = max(text_w(fig, c[0], FSS) for c in conds)
    tx0 = bx_ + lw_lab + 0.04
    tw, th, ty0 = xB1 - 0.06 - tx0, 0.24, by0 + 0.17
    ta = fig.add_axes([tx0 / W, ty0 / H, tw / W, th / H])
    ta.imshow(Z, cmap=SKY_SEQ, vmin=0, vmax=1.0, aspect="auto", interpolation="nearest")
    ta.set_xticks([])
    ta.set_yticks([])
    for sp in ta.spines.values():
        sp.set_visible(True)
        sp.set_color(S.GREY)
        sp.set_linewidth(0.4)
    for yy in (0.5, 1.5):
        ta.axhline(yy, color="white", lw=0.6)
    for k, (lab, _) in enumerate(conds):
        ax.text(tx0 - 0.03, ty0 + th * (1 - (k + 0.5) / 3), lab, fontsize=FSS, color=S.INK2, ha="right",
                va="center", zorder=3)
    ax.text(tx0, ty0 - 0.015, "near", fontsize=FSS, color=S.INK2, ha="left", va="top", zorder=3)
    ax.text(tx0 + tw, ty0 - 0.015, "far", fontsize=FSS, color=S.INK2, ha="right", va="top", zorder=3)
    ax.text(tx0 + tw / 2, ty0 + th + 0.015, "lidar: detect", fontsize=FSS, color=S.INK2, ha="center",
            va="bottom", zorder=3)
    # cards -> tables: a bracket and one arrow
    bx = xA1 + 0.05
    ax.plot([xA1 + 0.01, bx, bx, xA1 + 0.01], [yT - 0.06, yT - 0.06, yB + 0.06, yB + 0.06], color=S.GREY, lw=0.6)
    arrow(ax, (bx, (by0 + by1) / 2), (xB0 - 0.01, (by0 + by1) / 2), color=S.INK2, lw=0.8)

    # ------------------------------------------------------------------ D. lookahead (top) and belief (bottom)
    ly0, ly1 = 0.985, yT
    bly0, bly1 = yB, 0.875
    rbox(ax, xD0, ly0, xD1 - xD0, ly1 - ly0, fc="white", ec=S.INK2, lw=0.7, r=0.05, z=2)
    rbox(ax, xD0, bly0, xD1 - xD0, bly1 - bly0, fc="white", ec=S.INK2, lw=0.7, r=0.05, z=2)
    tx = xD0 + 0.06
    ax.text(tx, ly1 - 0.08, "lookahead", fontsize=FST, fontweight="bold", color=S.INK, va="center", zorder=3)
    ax.text(tx, ly1 - 0.225, "Where should I go, look\nand shine next?", fontsize=FS, style="italic", color=S.INK,
            va="center", zorder=3, linespacing=1.0)
    ax.text(tx, ly0 + 0.075, "scores: picture − energy", fontsize=FSS, color=S.INK2, va="center", zorder=3)
    ax.text(tx, bly1 - 0.08, "belief", fontsize=FST, fontweight="bold", color=S.INK, va="center", zorder=3)
    ax.text(tx, bly1 - 0.225, "What is out there, and\nwhat can't I rule out yet?", fontsize=FS, style="italic",
            color=S.INK, va="center", zorder=3, linespacing=1.0)
    ax.text(tx, bly0 + 0.075, "tracks, map and λ", fontsize=FSS, color=S.INK2, va="center", zorder=3)

    # mini map in the belief box (glyph language): λ density, a pier, rings, dots, robot + gold wedge
    vx0, vx1 = xD1 - 0.60, xD1 - 0.05
    vy0, vy1 = bly0 + 0.04, bly1 - 0.04
    mx, my = (vx0 + vx1) / 2, (vy0 + vy1) / 2
    gauss_img(ax, vx0, vx1, vy0, vy1, [(vx0 + 0.15, vy1 - 0.12, 0.055, 0.8), (vx1 - 0.12, vy1 - 0.11, 0.045, 0.55),
                                       (vx1 - 0.10, vy0 + 0.11, 0.04, 0.45)])
    ax.text(vx0 + 0.15, vy1 - 0.12, "λ", fontsize=FS, color="white", ha="center", va="center", zorder=4,
            style="italic", fontweight="bold")
    ax.plot([vx0 + 0.03, vx0 + 0.03, vx0 + 0.19], [vy0 + 0.01, vy0 + 0.16, vy0 + 0.16], color=S.INK, lw=1.3,
            solid_capstyle="butt", zorder=4)      # occupied cells (a pier)
    ax.text(vx0 + 0.06, vy0 + 0.10, "map", fontsize=FSS, color=S.INK2, ha="left", va="center", zorder=4)
    G.ring(ax, mx + 0.09, my + 0.12, 0.028, lw=0.9)
    G.ring(ax, mx + 0.20, my + 0.0, 0.028, lw=0.9)
    G.dot(ax, vx0 + 0.25, vy0 + 0.05, 0.022)
    G.dot(ax, mx + 0.06, vy0 + 0.03, 0.022)
    G.wedge(ax, mx - 0.03, my - 0.03, 0.18, 40, 17, z=3.5)
    G.icons.catamaran(ax, mx - 0.03, my - 0.03, 0.11, z=6)

    # mini plan tree in the lookahead box (two-step candidates; best in ink)
    sc_ = 0.88
    px, py = xD1 - 0.60, (ly0 + ly1) / 2 - 0.035
    firsts = [(0.19, 0.15), (0.21, 0.0), (0.17, -0.15)]
    best = (1, 0)
    for i, (dx, dy) in enumerate(firsts):
        dx, dy = dx * sc_, dy * sc_
        for j, (ex, ey) in enumerate(((0.18, 0.06), (0.18, -0.06))):
            ex, ey = ex * sc_, ey * sc_
            b = (i, j) == best
            p1 = (px + dx, py + dy)
            p2 = (p1[0] + ex, p1[1] + ey)
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=S.INK if b else S.GREY_L, lw=1.2 if b else 0.6,
                    zorder=4 if b else 3, solid_capstyle="round")
            ax.add_patch(Circle(p2, 0.013, fc=S.INK if b else "white", ec=S.INK if b else S.GREY, lw=0.5, zorder=5))
            if b:
                pb = p2
        b = i == best[0]
        ax.plot([px, px + dx], [py, py + dy], color=S.INK if b else S.GREY_L, lw=1.2 if b else 0.6,
                zorder=4 if b else 3, solid_capstyle="round")
        ax.add_patch(Circle((px + dx, py + dy), 0.015, fc=S.INK if b else "white", ec=S.INK if b else S.GREY,
                            lw=0.5, zorder=5))
    ax.add_patch(Circle((px, py), 0.022, fc=S.INK, ec="white", lw=0.4, zorder=6))
    G.wedge(ax, px + 0.21 * sc_, py, 0.14, 12, 16, z=3.5)
    ax.text(pb[0] - 0.02, pb[1] + 0.045, "best", fontsize=FSS, color=S.INK, ha="center", va="bottom",
            fontweight="bold", zorder=6)

    # belief -> lookahead
    xa = xD0 + 1.00
    arrow(ax, (xa, bly1), (xa, ly0), color=S.INK2, lw=0.8)
    ax.text(xa + 0.04, (bly1 + ly0) / 2, "plans from", fontsize=FSS, color=S.INK2, ha="left", va="center")

    # belief -> tables: the believed water and fog (tables rebuilt every epoch)
    yr = 0.44
    xr = xB0 + 0.62
    ax.plot([xD0, xr], [yr, yr], color=S.INK2, lw=0.8, zorder=3)
    arrow(ax, (xr, yr), (xr, by0 - 0.004), color=S.INK2, lw=0.8)
    ax.text(xD0 - 0.04, yr - 0.02, "believed water, fog", fontsize=FSS, color=S.INK2, ha="right", va="top", zorder=3)

    # the fork: same tables -> belief and lookahead (the only accent)
    fx0 = xB1
    fxm = xB1 + 0.055
    fym = (by0 + by1) / 2
    ax.plot([fx0, fxm], [fym, fym], color=S.OURS, lw=1.8, solid_capstyle="butt", zorder=4)
    arrow(ax, (fxm, fym), (xD0 - 0.005, (ly0 + ly1) / 2 + 0.03), color=S.OURS, lw=1.8, hl=0.32, hw=0.18,
          cs="angle,angleA=90,angleB=180,rad=0.05", z=4)
    arrow(ax, (fxm, fym), (xD0 - 0.005, (bly0 + bly1) / 2 + 0.06), color=S.OURS, lw=1.8, hl=0.32, hw=0.18,
          cs="angle,angleA=-90,angleB=180,rad=0.05", z=4)
    ax.text(fxm + 0.035, fym + 0.0, "same\ntables", fontsize=FS, color=S.OURS, fontweight="bold", ha="left",
            va="center", linespacing=0.95, zorder=5)

    # ------------------------------------------------------------------ E. commands (bracketed in and out)
    cmds = [("heading, speed", G.autopilot), ("gaze", lambda a_, x, y, s: G.icons.camera(a_, x, y, s * 0.78)),
            ("lamp level", G.lamp), ("altitude (ROV)", G.altitude), ("message", G.modem)]
    nE = len(cmds)
    eg = 0.028
    eh = (yT - yB - eg * (nE - 1)) / nE
    for i, (lab, gl) in enumerate(cmds):
        y1 = yT - i * (eh + eg)
        y0 = y1 - eh
        rbox(ax, xE0, y0, xE1 - xE0, eh, fc="white", ec=S.GREY_L, r=0.03, z=2)
        gl(ax, xE0 + 0.11, (y0 + y1) / 2, 0.15)
        ax.text(xE0 + 0.21, (y0 + y1) / 2, lab, fontsize=FSS, color=S.INK, va="center", ha="left", zorder=3)
    bl = xE0 - 0.05
    ax.plot([xE0 - 0.01, bl, bl, xE0 - 0.01], [yT - 0.06, yT - 0.06, yB + 0.06, yB + 0.06], color=S.GREY, lw=0.6)
    ax.plot([xD1, bl], [(ly0 + ly1) / 2] * 2, color=S.INK2, lw=0.8)
    ax.text((xD1 + bl) / 2, (ly0 + ly1) / 2 + 0.02, "best\nfirst\nstep", fontsize=FSS, color=S.INK2, ha="center",
            va="bottom", linespacing=0.95)
    br = xE1 + 0.05
    ax.plot([xE1 + 0.01, br, br, xE1 + 0.01], [yT - 0.06, yT - 0.06, yB + 0.06, yB + 0.06], color=S.GREY, lw=0.6)

    # ------------------------------------------------------------------ F. world
    wy0, wy1 = yB, yT
    cxF = (xF0 + xF1) / 2
    rbox(ax, xF0, wy0, xF1 - xF0, wy1 - wy0, fc="white", ec=S.INK2, lw=0.6, r=0.05, z=2, ls=(0, (2.5, 1.5)))
    G.icons.catamaran(ax, cxF, wy1 - 0.20, 0.34, z=6)
    ax.text(cxF, wy1 - 0.37, "surface vessel", fontsize=FSS, color=S.INK, ha="center", va="center")
    G.icons.rov(ax, cxF, wy1 - 0.58, 0.30, z=6)
    ax.text(cxF, wy1 - 0.76, "ROV", fontsize=FSS, color=S.INK, ha="center", va="center")
    ax.text(cxF, wy0 + 0.165, "true water,\nfog, moving\ntargets", fontsize=FSS, color=S.INK2, ha="center",
            va="center", linespacing=0.95, style="italic")
    arrow(ax, (br, (yT + yB) / 2), (xF0 - 0.005, (yT + yB) / 2), color=S.INK2, lw=0.8)

    # ------------------------------------------------------------------ feedback: measurements (dotted ink)
    fyl = 0.085
    xin = xD0 + 0.30
    ax.plot([cxF, cxF, xin], [wy0, fyl, fyl], color=S.INK, lw=0.8, ls=(0, (1, 1.6)), zorder=3)
    arrow(ax, (xin, fyl), (xin, bly0 - 0.005), color=S.INK, lw=0.8, ls=(0, (1, 1.6)))
    ax.text(xin + 0.07, fyl + 0.012, "measurements: range returns, lit camera frames, teammates' messages",
            fontsize=FSS, color=S.INK, ha="left", va="bottom", zorder=3)

    pdf = S.save(fig, a.name)
    print("wrote", pdf)


if __name__ == "__main__":
    main()
