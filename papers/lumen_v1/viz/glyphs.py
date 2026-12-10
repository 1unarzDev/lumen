"""lumen glyph language (FIGURES.md §0), drawn as matplotlib patches in the paperkit icon style (0.6 pt outlines).

Same conventions as ~/paperkit/icons/icons.py: each function draws into `ax` centred at (x, y) with overall size `s` in
DATA units; the axes must have equal aspect. Robots come from paperkit (icons.catamaran, icons.rov, icons.camera);
this module adds the sensor glyphs (lamp, lidar, sonar, modem) and the belief marks shared by Figs. 1, 3 and 6:

    hollow ring  = located by a range sensor, class unknown      ring(ax, x, y, r)
    filled dot   = identified (class known)                      dot(ax, x, y, r)
    golden wedge = camera + lamp aim                             wedge(ax, x, y, r, heading, half)
    sky fan/ring = lidar or sonar footprint                      fan(ax, ...), reach_ring(ax, ...)
    grey density = lambda (undetected-target intensity)          LAMBDA_CMAP (style.py)
    black disc   = numbered event                                event(ax, x, y, n, r)
"""
from __future__ import annotations

import os
import sys

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Wedge, Rectangle, Ellipse, Arc

sys.path.insert(0, os.path.expanduser("~/paperkit/icons"))
import icons  # noqa: E402,F401  (re-exported for callers: glyphs.icons.catamaran ...)

INK = "#0b0b0b"
INK2 = "#52514e"
GREY = "#8a8985"
GREY_L = "#c9c8c4"
GOLD = "#e6b800"
GOLD_D = "#8a6d00"
SKY = "#56b4e9"
SKY_D = "#1f6f9e"
LW = 0.6


# ---------------------------------------------------------------- sensor glyphs (side views, small)
def lamp(ax, x, y, s=0.14, color=INK2, beam=GOLD, lw=LW, z=6, rays=True):
    """Spotlight: rounded housing with a lens face to the right and a short golden beam."""
    w, h = s * 0.52, s * 0.42
    x0 = x - s * 0.42
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h * 0.25}",
                                fc="white", ec=color, lw=lw, zorder=z))
    # lens bezel
    ax.add_patch(Rectangle((x0 + w - s * 0.02, y - h * 0.62), s * 0.07, h * 1.24, fc=color, ec=color, lw=lw * 0.5,
                           zorder=z + 0.1))
    # yoke / mount
    ax.plot([x0 + w * 0.45, x0 + w * 0.45], [y - h / 2, y - h / 2 - s * 0.14], color=color, lw=lw, zorder=z - 0.1,
            solid_capstyle="round")
    ax.plot([x0 + w * 0.15, x0 + w * 0.75], [y - h / 2 - s * 0.14] * 2, color=color, lw=lw, zorder=z - 0.1,
            solid_capstyle="round")
    if rays:
        xb = x0 + w + s * 0.06
        L = s * 0.40
        ax.add_patch(Polygon([(xb, y + h * 0.5), (xb + L, y + h * 1.05), (xb + L, y - h * 1.05), (xb, y - h * 0.5)],
                             closed=True, fc=beam, ec="none", alpha=0.55, zorder=z - 0.2))


def lidar(ax, x, y, s=0.14, color=INK2, ring=SKY, lw=LW, z=6):
    """Spinning lidar puck (side view): short cylinder with a dark window band and sky scan arcs on both sides."""
    w, h = s * 0.46, s * 0.50
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={w * 0.12}",
                                fc="white", ec=color, lw=lw, zorder=z))
    ax.add_patch(Rectangle((x - w / 2, y - h * 0.10), w, h * 0.26, fc=color, ec=color, lw=0, zorder=z + 0.1))
    for k, rr in enumerate((0.36, 0.48)):
        for sgn in (-1, 1):
            th0, th1 = (-35, 35) if sgn > 0 else (145, 215)
            ax.add_patch(Arc((x, y + h * 0.03), 2 * rr * s, 2 * rr * s * 0.9, theta1=th0, theta2=th1, ec=ring,
                             lw=lw * 1.2, zorder=z - 0.1))


def sonar(ax, x, y, s=0.14, color=INK2, fan_c=SKY, lw=LW, z=6, heading=0.0):
    """Forward-looking imaging sonar: small head with a sky fan of range arcs (top view)."""
    hx = x - s * 0.36
    ax.add_patch(FancyBboxPatch((hx - s * 0.10, y - s * 0.12), s * 0.20, s * 0.24,
                                boxstyle=f"round,pad=0,rounding_size={s * 0.05}", fc="white", ec=color, lw=lw,
                                zorder=z))
    R = s * 0.80
    ax.add_patch(Wedge((hx + s * 0.10, y), R, heading - 28, heading + 28, fc=fan_c, ec="none", alpha=0.30,
                       zorder=z - 0.3))
    for f in (0.45, 0.72, 1.0):
        ax.add_patch(Arc((hx + s * 0.10, y), 2 * R * f, 2 * R * f, theta1=heading - 28, theta2=heading + 28, ec=fan_c,
                         lw=lw * 1.1, zorder=z - 0.2))


def modem(ax, x, y, s=0.14, color=INK2, wave=SKY, lw=LW, z=6, dashed=True):
    """Acoustic modem: transducer cylinder with dashed acoustic wavefronts to the right."""
    w, h = s * 0.22, s * 0.52
    cx = x - s * 0.25
    ax.add_patch(FancyBboxPatch((cx - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={w * 0.4}",
                                fc="white", ec=color, lw=lw, zorder=z))
    ax.add_patch(Rectangle((cx - w / 2, y - h * 0.08), w, h * 0.16, fc=color, ec=color, lw=0, zorder=z + 0.1))
    for rr in (0.22, 0.38, 0.54):
        ax.add_patch(Arc((cx + w / 2, y), 2 * rr * s, 2 * rr * s, theta1=-50, theta2=50, ec=wave, lw=lw * 1.1,
                         ls=(0, (2.0, 1.2)) if dashed else "-", zorder=z - 0.1))


def autopilot(ax, x, y, s=0.14, color=INK2, lw=LW, z=6):
    """Heading + speed: a curved path arrow."""
    t = np.linspace(-0.9, 0.55, 30)
    xs = x + t * s * 0.5
    ys = y - s * 0.22 + (t + 0.9) ** 2 * s * 0.22
    ax.plot(xs, ys, color=color, lw=lw * 1.4, solid_capstyle="round", zorder=z)
    ax.annotate("", xy=(xs[-1] + s * 0.12, ys[-1] + s * 0.11), xytext=(xs[-3], ys[-3]),
                arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.14", color=color, lw=lw * 1.4,
                                shrinkA=0, shrinkB=0), zorder=z)


def altitude(ax, x, y, s=0.14, color=INK2, lw=LW, z=6):
    """Altitude above the seabed: double vertical arrow over a seabed line."""
    ax.plot([x - s * 0.35, x + s * 0.35], [y - s * 0.34] * 2, color=color, lw=lw, zorder=z)
    for xx in np.linspace(x - s * 0.30, x + s * 0.30, 5):
        ax.plot([xx, xx - s * 0.08], [y - s * 0.34, y - s * 0.44], color=color, lw=lw * 0.6, zorder=z)
    ax.annotate("", xy=(x, y + s * 0.38), xytext=(x, y - s * 0.30),
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.22,head_width=0.12", color=color, lw=lw * 1.2,
                                shrinkA=0, shrinkB=0), zorder=z)


# ---------------------------------------------------------------- belief marks
def ring(ax, x, y, r, color=SKY, lw=1.0, z=7, fc="none"):
    """Hollow ring: located by a range sensor, class unknown."""
    ax.add_patch(Circle((x, y), r, fc=fc, ec=color, lw=lw, zorder=z))


def dot(ax, x, y, r, color=INK, z=7, ec="white", lw=0.4):
    """Filled dot: identified (class known)."""
    ax.add_patch(Circle((x, y), r, fc=color, ec=ec, lw=lw, zorder=z))


def wedge(ax, x, y, r, heading_deg, half_deg=22.0, color=GOLD, alpha=0.55, z=5, edge=True):
    """Golden wedge: where camera + lamp point."""
    ax.add_patch(Wedge((x, y), r, heading_deg - half_deg, heading_deg + half_deg, fc=color, ec="none", alpha=alpha,
                       zorder=z))
    if edge:
        ax.add_patch(Wedge((x, y), r, heading_deg - half_deg, heading_deg + half_deg, fc="none", ec=GOLD_D, lw=0.4,
                           alpha=0.9, zorder=z + 0.05))


def fan(ax, x, y, r, heading_deg, half_deg, color=SKY, alpha=0.18, z=4, lw=0.6):
    """Sky fan: sonar footprint (or a lidar sector)."""
    ax.add_patch(Wedge((x, y), r, heading_deg - half_deg, heading_deg + half_deg, fc=color, ec="none", alpha=alpha,
                       zorder=z))
    ax.add_patch(Wedge((x, y), r, heading_deg - half_deg, heading_deg + half_deg, fc="none", ec=color, lw=lw,
                       zorder=z + 0.05))


def reach_ring(ax, x, y, r, color=SKY, lw=0.6, z=4, ls=(0, (3, 2))):
    """Sky dashed circle: the lidar's detection reach around the robot."""
    ax.add_patch(Circle((x, y), r, fc="none", ec=color, lw=lw, ls=ls, zorder=z))


def event(ax, x, y, n, r, fs=6.5, z=12, color=INK):
    """Black numbered disc (events 1-4, the same numbers as in the text)."""
    ax.add_patch(Circle((x, y), r, fc=color, ec="white", lw=0.6, zorder=z))
    ax.text(x, y - r * 0.04, str(n), ha="center", va="center", color="white", fontsize=fs, fontweight="bold",
            zorder=z + 0.1)


if __name__ == "__main__":       # contact sheet of the glyphs (preview only)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(4.0, 0.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 4.0)
    ax.set_ylim(0, 0.8)
    ax.set_aspect("equal")
    ax.axis("off")
    for i, f in enumerate((lamp, lidar, sonar, modem, autopilot, altitude)):
        f(ax, 0.3 + i * 0.4, 0.55, 0.22)
    icons.catamaran(ax, 2.8, 0.55, 0.26)
    icons.rov(ax, 3.3, 0.55, 0.26)
    icons.camera(ax, 3.75, 0.55, 0.18)
    ring(ax, 0.3, 0.18, 0.05)
    dot(ax, 0.6, 0.18, 0.04)
    wedge(ax, 0.9, 0.12, 0.22, 60)
    fan(ax, 1.4, 0.12, 0.25, 60, 30)
    event(ax, 2.0, 0.18, 2, 0.06)
    os.makedirs("/data/lumen/paper_viz/previews", exist_ok=True)
    fig.savefig("/data/lumen/paper_viz/previews/glyphs_sheet.png", dpi=400)
    print("wrote /data/lumen/paper_viz/previews/glyphs_sheet.png")
