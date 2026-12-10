"""lumen v1 figure style: crane.mplstyle + the colour roles of reviews/FIGURES.md §0 (owned by figure group B).

    import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # papers/lumen_v1/viz
    import style as S
    S.apply()                       # crane.mplstyle + a few lumen defaults
    fig = S.figure("full", 2.05)    # 7.16 x 2.05 in, constrained layout
    ax.plot(x, y, color=S.ARM_COLOR["lumen"], lw=S.LW_OURS)
    S.save(fig, "headline")         # figs/headline.pdf (vector, 1:1) + previews in /data/lumen/paper_viz/previews/

Same colour = same thing in every figure; no figure uses more than 4 hues. Run python is ~/lumen/.venv/bin/python
(matplotlib + numpy; no pandas needed).
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
FIGS = os.path.join(PAPER, "figs")
PREVIEW = "/data/lumen/paper_viz/previews"
CRANE = os.path.expanduser("~/paperkit/style/crane.mplstyle")
ICONS = os.path.expanduser("~/paperkit/icons")

# ---- colour roles (FIGURES.md §0) -----------------------------------------------------------------------------
OURS = "#2a78d6"      # lumen
STRONG = "#7b4fc4"    # published GOSPA planner (Hernandez et al.)
FIELD = "#52514e"     # field-practice stack
FRONTIER = "#8a8985"  # frontier exploration (ladder)
LAWN = "#c9c8c4"      # lawnmower survey (ladder)
OURS2 = "#0b6670"     # lumen with a sensor removed (ablation)
ALERT = "#eb6834"     # a baseline is better (regime map only)
GOLD = "#e6b800"      # attention: camera + lamp aim, lamp cone
SKY = "#56b4e9"       # memory: lidar / sonar contacts and footprints
INK = "#0b0b0b"       # truth (Fig. 6), text, measured points
INK2 = "#52514e"      # secondary ink (same value as FIELD; use for text, never as a method colour next to FIELD)
GREY = "#8a8985"
GREY_L = "#c9c8c4"
TINT = "#f1f0ed"
GRID = "#e4e3df"
DEV_RED = "#d0021b"   # the DEV DATA stamp only

# darker variants for text that sits on white (contrast >= 4.5:1); the fills above stay as they are
GOLD_TXT = "#8a6d00"
SKY_TXT = "#1f6f9e"

# λ, "not yet ruled out": warm-grey sequential
LAMBDA_CMAP = LinearSegmentedColormap.from_list("lumen_lambda", ["#f1f0ed", "#52514e"])
# regime map: orange (a baseline is better) <- white -> blue (lumen pays)
REGIME_CMAP = LinearSegmentedColormap.from_list("lumen_regime", [ALERT, "#ffffff", OURS])

# ---- method names (never run codes) ---------------------------------------------------------------------------
ARM_ORDER = ["lawn", "frontier", "stack", "hernandez", "lumen"]          # the rule ladder, bottom to top
ARM_COLOR = {"lumen": OURS, "hernandez": STRONG, "stack": FIELD, "frontier": FRONTIER, "lawn": LAWN}
ARM_LABEL = {
    "lumen": "lumen",
    "hernandez": "published GOSPA planner (Hernandez et al.)",
    "stack": "field-practice stack",
    "frontier": "frontier exploration",
    "lawn": "lawnmower survey",
}
ARM_SHORT = {  # for tight places (tick labels, chips); still a description, not a code
    "lumen": "lumen",
    "hernandez": "GOSPA planner",
    "stack": "field stack",
    "frontier": "frontier",
    "lawn": "lawnmower",
}
ARM_INITIAL = {"hernandez": "H", "stack": "S", "frontier": "F", "lawn": "L"}  # regime-map cell initials
DOMAIN_LABEL = {"asv": "ASV (surface)", "rov": "ROV (underwater)"}
METRIC_LABEL = {
    "auc": "anytime picture quality",
    "auc_e": "anytime picture quality per energy",
    "HOTA": "picture quality (HOTA)",
    "IDF1": "identification (ID-F1)",
    "GOSPA": "GOSPA error (m)",
    "energy_wh": "energy (Wh)",
}

# ---- sizes (inches) and strokes (points) ----------------------------------------------------------------------
FULL_W = 7.16
COL_W = 3.5
LW_OURS = 1.4
LW_DATA = 1.0
LW_THIN = 0.6
FS = 7.0       # body labels
FS_SMALL = 6.5  # never below this


def apply():
    """Load crane.mplstyle and lumen defaults. Call once before drawing."""
    plt.style.use(CRANE)
    plt.rcParams.update({
        "axes.titlesize": 8.0,
        "savefig.bbox": "standard",   # keep the exact figure size
        "pdf.fonttype": 42,
    })


def figure(width="full", height=2.0, **kw):
    """Figure at exact print size. width: 'full' (7.16 in), 'col' (3.5 in) or a number of inches."""
    w = {"full": FULL_W, "col": COL_W}.get(width, width)
    return plt.figure(figsize=(float(w), float(height)), **kw)


def panel_title(ax, letter, text, x=0.0, y=1.0, pad=3.0, fontsize=8.0, **kw):
    """Bold '(a)' + plain title, left-aligned above the axes (same placement in every figure)."""
    ax.set_title("")
    return ax.annotate(f"$\\bf{{({letter})}}$ {text}" if letter else text, xy=(x, y), xycoords="axes fraction",
                       xytext=(0, pad), textcoords="offset points", ha="left", va="bottom",
                       fontsize=fontsize, fontweight="bold", color=INK, annotation_clip=False, **kw)


def better_arrow(ax, text="better", direction="up", x=-0.02, y=1.0, color=INK2, fontsize=FS_SMALL):
    """A small 'better ↑' marker next to an axis (axes-fraction coordinates)."""
    arrow = {"up": "↑", "down": "↓", "right": "→", "left": "←"}[direction]
    return ax.text(x, y, f"{text} {arrow}", transform=ax.transAxes, ha="right", va="bottom",
                   fontsize=fontsize, color=color, fontweight="bold")


def save(fig, name, previews=True, gray=True, dpi_in_page=110):
    """figs/<name>.pdf at the figure's exact size (vector, fonts embedded), plus previews:
    /data/lumen/paper_viz/previews/<name>_300.png, <name>_300_gray.png, <name>_110.png. Returns the PDF path."""
    os.makedirs(FIGS, exist_ok=True)
    pdf = os.path.join(FIGS, f"{name}.pdf")
    fig.savefig(pdf, format="pdf")
    if previews:
        os.makedirs(PREVIEW, exist_ok=True)
        p300 = os.path.join(PREVIEW, f"{name}_300.png")
        fig.savefig(p300, dpi=300, format="png")
        fig.savefig(os.path.join(PREVIEW, f"{name}_{dpi_in_page}.png"), dpi=dpi_in_page, format="png")
        if gray:
            try:
                import numpy as np
                img = plt.imread(p300)
                g = (img[..., :3] @ np.array([0.299, 0.587, 0.114]))
                plt.imsave(os.path.join(PREVIEW, f"{name}_300_gray.png"), g, cmap="gray", vmin=0, vmax=1)
            except Exception as e:  # previews must never break a build
                print(f"[style.save] gray preview failed: {e}")
    return pdf
