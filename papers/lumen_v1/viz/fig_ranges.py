"""Fig. 2 (figs/ranges.pdf, 7.16 x 1.9 in): detect far, identify near, measured.

(a) range at P = 0.5 from lumen's capability tables at the method tag (viz/ranges.json, extract_ranges.py);
(b)-(e) model vs public real data (~/lumen/results/real/*.csv, read-only; model curves from the tagged code via
extract_checks.py, and the study's optics model grid for (b)). No snapshot dependence.
    ~/lumen/.venv/bin/python papers/lumen_v1/viz/fig_ranges.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import style as S  # noqa: E402

REAL = os.path.expanduser("~/lumen/results/real")
OPTICS_MODEL = os.path.expanduser("~/lumen/.tmp/w6/model_om60.npz")   # the study's optics model grid (read-only)
CHECKS = "/data/lumen/paper_viz/ranges/checks.json"

LIGHT_GOLD = "#f6e7a6"
LIGHT_SKY = "#cfe8f7"


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def ranges_lookup():
    d = json.load(open(os.path.join(HERE, "ranges.json")))

    def get(domain, sensor, cond, lamp=0.0, shape="ball"):
        for r in d["rows"]:
            if (r["domain"], r["sensor"], r["cond"], r.get("shape", "ball")) == (domain, sensor, cond, shape) and \
                    abs(r["lamp"] - lamp) < 1e-6:
                return r
        raise KeyError((domain, sensor, cond, lamp))
    return get


def _nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def panel_ranges(ax):
    g = ranges_lookup()
    rows = [  # (label, row record or None, hue) ; None = group header
        ("Surface vessel, night", None, None),
        ("lidar, clear", g("asv", "lidar", "vis 20 km, 0.001 lx"), "sky"),
        ("lidar, 50 m fog", g("asv", "lidar", "vis 50 m, 0.001 lx"), "sky"),
        ("camera + lamp, clear", g("asv", "cam", "vis 20 km, 0.001 lx", 1.0), "gold"),
        ("camera + lamp, 50 m fog", g("asv", "cam", "vis 50 m, 0.001 lx", 1.0), "gold"),
        ("camera, lamp off", g("asv", "cam", "vis 20 km, 0.001 lx", 0.0), "gold"),
        ("ROV, lamps on", None, None),
        ("sonar, any water", g("rov", "sonar", "c 0.4/m, 0.001 lx"), "sky"),
        ("camera, $c$ = 0.15/m", g("rov", "cam", "c 0.15/m, 0.001 lx", 1.0), "gold"),
        ("camera, $c$ = 0.4/m", g("rov", "cam", "c 0.4/m, 0.001 lx", 1.0), "gold"),
        ("camera, $c$ = 0.8/m", g("rov", "cam", "c 0.8/m, 0.001 lx", 1.0), "gold"),
        ("camera, $c$ = 1.5/m", g("rov", "cam", "c 1.5/m, 0.001 lx", 1.0), "gold"),
    ]
    n = len(rows)
    xlo, xhi = 0.3, 70.0
    h = 0.62
    for i, (lab, r, hue) in enumerate(rows):
        y = n - 1 - i
        if r is None:
            ax.text(xlo * 0.97, y - 0.05, lab, ha="right", va="center", fontsize=6.8, fontweight="bold", color=S.INK,
                    transform=ax.get_yaxis_transform() if False else ax.transData, clip_on=False)
            continue
        ax.text(xlo * 0.95, y, lab, ha="right", va="center", fontsize=6.5, color=S.INK2, clip_on=False)
        full = S.GOLD if hue == "gold" else S.SKY
        light = LIGHT_GOLD if hue == "gold" else LIGHT_SKY
        edge = S.GOLD_TXT if hue == "gold" else S.SKY_TXT
        dn, df, inn, idf = r["detect_near"], r["detect_far"], r["identify_near"], r["identify_far"]
        if _nan(df):
            msg = "sees nothing (no light)" if "lamp off" in lab else "P(detect) < 0.5 at every range"
            ax.text(0.6, y, msg, ha="left", va="center", fontsize=6.5, color=S.INK2, style="italic")
            continue
        ax.barh(y, df - dn, left=dn, height=h, color=light, edgecolor=edge, linewidth=0.5, zorder=2)
        if not _nan(idf):
            ax.barh(y, idf - dn, left=dn, height=h, color=full, edgecolor=edge, linewidth=0.5, zorder=3)
        ax.text(df * 1.07, y, f"{df:.0f} m" if df >= 2 else f"{df:.1f} m", ha="left", va="center",
                fontsize=6.5, color=S.INK)
        if not _nan(idf) and idf / max(inn, 1e-3) > 2.2:
            ax.text(math.sqrt(inn * idf), y, f"{idf:.0f} m" if idf >= 2 else f"{idf:.1f} m", ha="center",
                    va="center", fontsize=6.0, color=S.INK, fontweight="bold", zorder=4)
        elif _nan(idf) and hue == "gold":
            ax.text(df * 1.07 + 2.2, y, "(never names)", ha="left", va="center", fontsize=6.0, color=S.INK2,
                    style="italic")
    # key in the empty right-hand area: dark = identifies, light = detects only
    ky = n - 1                                   # key on the first header row (empty on the right)
    ax.barh(ky, 0.32, left=0.55, height=h * 0.8, color=S.GOLD, edgecolor=S.GOLD_TXT, linewidth=0.5)
    ax.text(0.95, ky, "identifies", ha="left", va="center", fontsize=6.3, color=S.INK)
    ax.barh(ky, 1.0, left=3.2, height=h * 0.8, color=LIGHT_GOLD, edgecolor=S.GOLD_TXT, linewidth=0.5)
    ax.barh(ky, 1.4, left=4.3, height=h * 0.8, color=LIGHT_SKY, edgecolor=S.SKY_TXT, linewidth=0.5)
    ax.text(6.0, ky, "detects only", ha="left", va="center", fontsize=6.3, color=S.INK)
    ax.set_xscale("log")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel("range at which P = 0.5 (m)")
    for x in (1, 10):
        ax.axvline(x, color=S.GRID, lw=0.4, zorder=0)


def panel_lamp(ax):
    b = _read(os.path.join(REAL, "optics_rovframe_batemans_sand_srgb_bins.csv"))
    alt = np.array([float(r["alt_m"]) for r in b])
    I = np.array([float(r["I_G"]) for r in b])
    lo = np.array([float(r["I_G_lo"]) for r in b])
    hi = np.array([float(r["I_G_hi"]) for r in b])
    i2 = int(np.argmin(abs(alt - 2.0)))
    m = dict(np.load(OPTICS_MODEL))
    cen = (slice(3, 5), slice(4, 6))
    Sx = (m["S_ext"][:, :, cen[0], cen[1]] + 0.25 * m["B"][:, :, cen[0], cen[1]]).mean(axis=(2, 3))
    a = m["alts"]
    j2 = int(np.argmin(abs(a - 2.0)))
    rel = Sx / Sx[:, [j2]]
    cs = m["cs"]
    k_lo, k_hi = int(np.argmin(abs(cs - 0.4))), int(np.argmin(abs(cs - 0.6)))
    sel = (a >= 1.6) & (a <= 3.0)
    ax.fill_between(a[sel], rel[k_hi, sel], rel[k_lo, sel], color=S.SKY if False else LIGHT_GOLD, lw=0, zorder=1)
    ax.plot(a[sel], rel[k_lo, sel], color=S.GOLD, lw=0.8, zorder=2)
    ax.plot(a[sel], rel[k_hi, sel], color=S.GOLD, lw=0.8, zorder=2)
    ax.errorbar(alt, I / I[i2], yerr=[(I - lo) / I[i2], (hi - I) / I[i2]], fmt="o", ms=2.6, color=S.INK,
                mfc=S.INK, elinewidth=0.6, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(0.28, 1.6)
    ax.set_yticks([0.3, 0.5, 1.0])
    ax.set_yticklabels(["0.3", "0.5", "1"])
    ax.minorticks_off()
    ax.set_xlim(1.65, 2.95)
    ax.set_xticks([2.0, 2.5])
    ax.set_xlabel("altitude (m)")
    ax.set_ylabel("brightness, rel. to 2 m", labelpad=2.0)
    ax.text(2.93, 1.52, "IMOS AUV", ha="right", va="top", fontsize=6.5, color=S.INK)
    ax.text(1.70, 0.30, "model,\n$c$ = 0.4–0.6/m", ha="left", va="bottom", fontsize=6.0, color=S.GOLD_TXT,
            linespacing=0.95)


def _cp(k, n, a=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def panel_sonar(ax):
    d = json.load(open(CHECKS))["sonar_ball"]
    styles = {"720k": dict(ls="-", m="o", mfc=S.INK, lab="720 kHz"), "1200k": dict(ls="--", m="s", mfc="white",
                                                                                   lab="1.2 MHz")}
    for f, st in styles.items():
        v = d[f]
        ax.plot(v["r"], v["p_det"], st["ls"], color=S.SKY, lw=1.1, zorder=2)
        u = v["uatd"]
        dx = -0.09 if f == "720k" else 0.09          # side by side so the intervals stay apart
        ecol = S.INK if f == "720k" else S.GREY
        for r, p, n in zip(u["r"], u["pd"], u["n"]):
            lo, hi = _cp(round(p * n), n)
            ax.errorbar([r + dx], [p], yerr=[[p - lo], [hi - p]], fmt=st["m"], ms=2.6, color=S.INK, ecolor=ecol,
                        mfc=st["mfc"], mew=0.6, elinewidth=0.6, zorder=4)
    # key, lower left: line style + marker per band
    for k, (f, st) in enumerate(styles.items()):
        yk = 0.30 - 0.15 * k            # compact key: clear of the 1.2 MHz curve and the 6.5 m points
        ax.plot([2.10, 2.62], [yk, yk], st["ls"], color=S.SKY, lw=1.1, solid_capstyle="butt")
        ax.plot([2.36], [yk], st["m"], ms=2.4, color=S.INK, mfc=st["mfc"], mew=0.6)
        ax.text(2.68, yk, st["lab"], fontsize=6.3, color=S.INK, ha="left", va="center")
    ax.set_xlim(2, 10)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("range (m)")
    ax.set_ylabel("P(detect)", labelpad=1)
    ax.text(9.9, 1.02, "UATD", ha="right", va="top", fontsize=6.5, color=S.INK)


def panel_lidar(ax):
    rows = [r for r in _read(os.path.join(REAL, "lidar_model_bijelic_fig7.csv")) if r["model"] == "HDL64 Last rc0.1@50m"]
    V = np.array([float(r["V_m"]) for r in rows])
    meas = np.array([float(r["measured_dmax_m"]) for r in rows])
    mod = np.array([float(r["model_r50_m"]) for r in rows])
    ax.plot(V, mod, "-", color=S.SKY, lw=1.1, zorder=2)
    ax.plot(V, meas, "D", ms=2.8, color=S.INK, mfc=S.INK, zorder=4)
    ax.set_xlim(10, 48)
    ax.set_ylim(0, 30)
    ax.set_xticks([15, 30, 45])
    ax.set_xticklabels(["15", "30", "45"])
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xlabel("fog visibility (m)")
    ax.set_ylabel("max range (m)", labelpad=1)
    ax.text(11, 29, "Bijelic et al.\nHDL-64", ha="left", va="top", fontsize=6.5, color=S.INK, linespacing=0.95)
    ax.text(47, 17.5, "model", fontsize=6.0, color=S.SKY_TXT, ha="right", va="top")


def _ttpf(c, n50):
    q = np.clip(np.asarray(c, float) / n50, 1e-12, 30.0)
    e = (2.7 + 0.7 * q) * np.log(q)
    return np.where(q >= 30.0, 1.0, 1.0 / (1.0 + np.exp(-e)))


def panel_camera(ax):
    rows = [r for r in _read(os.path.join(REAL, "camera_model_recall_bins.csv"))
            if (r["detector"], r["cond"], r["cls"], r["var"]) == ("pol11s", "night", "ship", "h_px")]
    fit = [r for r in _read(os.path.join(REAL, "camera_model_fits.csv"))
           if (r["detector"], r["cond"], r["cls"], r["cycles_def"], r["form"]) == ("pol11s", "night", "ship",
                                                                                     "min_wh/2", "A*TTPF")][0]
    par = dict(kv.split("=") for kv in fit["params"].split(";"))
    A, N50 = float(par["A"]), float(par["N50"])
    c = np.geomspace(0.3, 400, 300)
    ax.plot(c, _ttpf(c, 1.0), ":", color=S.GREY, lw=0.9, zorder=1)
    ax.plot(c, A * _ttpf(c, N50), "-", color=S.GOLD, lw=1.2, zorder=2)
    for r in rows:
        lo_e, hi_e = float(r["lo"]), min(float(r["hi"]), 512.0)
        cc = math.sqrt(lo_e * hi_e) / 2.0           # cycles across the smaller dimension (min_wh / 2)
        p, l, h = float(r["recall"]), float(r["ci_lo"]), float(r["ci_hi"])
        ax.errorbar([cc], [p], yerr=[[p - l], [h - p]], fmt="o", ms=2.6, color=S.INK, mfc=S.INK, elinewidth=0.6,
                    zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 300)
    ax.set_ylim(-0.03, 1.08)
    ax.set_xticks([1, 10, 100])
    ax.set_xticklabels(["1", "10", "100"])
    ax.minorticks_off()
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("cycles across target")
    ax.set_ylabel("recall", labelpad=1)
    ax.text(2.0, 0.79, "human-\nobserver\nrule", fontsize=6.0, color=S.INK2, ha="left", va="center",
            linespacing=0.9)
    ax.text(290, 0.04, "Pohang,\nheld out", ha="right", va="bottom", fontsize=6.5, color=S.INK, linespacing=0.95)
    ax.text(290, 0.74, "fit", fontsize=6.0, color=S.GOLD_TXT, ha="right", va="top")


def build():
    S.apply()
    W, H = S.FULL_W, 1.9
    fig = S.figure("full", H)
    fig.set_constrained_layout(False)
    bot, top = 0.40, 1.56                                  # inches
    ax_in = lambda x0, w: fig.add_axes([x0 / W, bot / H, w / W, (top - bot) / H])
    a = ax_in(1.02, 1.62)
    bx = [ax_in(3.08 + k * 1.03, 0.70) for k in range(4)]
    panel_ranges(a)
    panel_lidar(bx[0])
    panel_camera(bx[1])
    panel_sonar(bx[2])
    panel_lamp(bx[3])
    S.panel_title(a, "a", "detect far, identify near", x=-0.60, pad=5)
    for ax, (k, t) in zip(bx, [("b", "lidar in fog"), ("c", "camera at night"), ("d", "sonar"),
                               ("e", "lamp in water")]):
        S.panel_title(ax, k, t, x=-0.40, pad=5)
    # one header over the checks: surface pair | underwater pair
    y_h = (top + 0.215) / H
    fig.text((3.08 - 0.30) / W, y_h, "(b)–(e): the models against public real data", ha="left", va="bottom", fontsize=6.5,
             color=S.INK, style="italic")
    return fig


def main():
    fig = build()
    print(S.save(fig, "ranges"))


if __name__ == "__main__":
    main()
