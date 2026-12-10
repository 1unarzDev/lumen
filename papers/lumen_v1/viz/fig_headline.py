"""Fig. 4 (figs/headline.pdf, 7.16 x 2.05 in): lumen builds a better picture sooner, on the surface and underwater.

(a) the rule ladder as stairs (lawnmower -> frontier -> field-practice stack -> published GOSPA planner -> lumen), per
    domain, mean anytime picture quality with 95 % CIs; arms not run are ghosted; paired gains of lumen over the stack
    and over the GOSPA planner (diff, 95 % CI, wins/seeds) in a strip at the right;
(b) mean picture quality (HOTA) against mission time (fig_felt_curves), stacked per domain; "X min sooner" marker only
    if its CI excludes 0 and the stack's own curve reaches its final quality late, else the paired end gap (q_end);
(c) anytime picture quality against mission energy, stacked per domain, direct labels, and lumen's energy relative to
    the stack on the stack -> lumen arrow (percent from the 1-dp means, as the text prints them).
    ~/lumen/.venv/bin/python papers/lumen_v1/viz/make_figs.py --snap data/paper-method-v1 --only headline
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import numbers as N  # noqa: E402  (viz/numbers.py)
import style as S  # noqa: E402

SOURCES = os.path.expanduser("~/lumen/docs/SOURCES.md")
DOMAINS = ("asv", "rov")
DOM_TXT = {"asv": "surface (ASV)", "rov": "underwater (ROV)"}


def battery_wh():
    """{'asv': Wh, 'rov': Wh} from the SOURCES.md rows '| ASV battery | 500 | Wh |' / '| ROV battery | 266 | Wh |'."""
    out = {}
    try:
        for line in open(SOURCES):
            m = re.match(r"\|\s*(ASV|ROV) battery\s*\|\s*([0-9.]+)\s*\|\s*Wh", line)
            if m:
                out[m.group(1).lower()] = float(m.group(2))
    except OSError:
        pass
    return out


def ladder_means(snap, dom, metric):
    rs = {r["arm"]: r for r in snap.rows("fig_ladder", domain=dom, kind="mean", metric=metric)}
    return rs


# ---------------------------------------------------------------------------------------------------------------- (a)
def panel_ladder(ax, snap):
    xs, ticks, labels = 0.0, [], []
    width = 0.78
    ymax = 0.0
    group_x = {}
    for dom in DOMAINS:
        means = ladder_means(snap, dom, "auc")
        x0 = xs
        prev = None
        for k, arm in enumerate(S.ARM_ORDER):
            x = xs + k
            ticks.append(x)
            labels.append(S.ARM_SHORT[arm])
            r = means.get(arm)
            col = S.ARM_COLOR[arm]
            if r is None or N.isnan(r.get("value")):
                ax.add_patch(Rectangle((x - width / 2, 0), width, 0.006, facecolor="none", edgecolor=S.GREY_L,
                                       lw=0.6, ls=(0, (2, 1.5)), zorder=1))
                ax.text(x, 0.009, "not run", rotation=90, ha="center", va="bottom", fontsize=6.0, color=S.GREY)
                continue
            v, lo, hi = r["value"], r["lo"], r["hi"]
            ymax = max(ymax, hi)
            ax.add_patch(Rectangle((x - width / 2, lo), width, hi - lo, facecolor=col, alpha=0.22, lw=0, zorder=1))
            ax.plot([x - width / 2, x + width / 2], [v, v], color=col, lw=S.LW_OURS * 1.4,
                    solid_capstyle="butt", zorder=3)
            if prev is not None:   # riser: the stair from the previous rung that ran
                ax.plot([prev[0] + width / 2, x - width / 2], [prev[1], v], color=S.GREY_L, lw=0.6, zorder=2)
            prev = (x, v)
        group_x[dom] = (x0, xs + len(S.ARM_ORDER) - 1)
        xs += len(S.ARM_ORDER) + 0.9
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=40, ha="right", rotation_mode="anchor", fontsize=6.3)
    for t, lab in zip(ax.get_xticklabels(), labels):
        if lab == "lumen":
            t.set_color(S.OURS)
            t.set_fontweight("bold")
    ax.set_xlim(-0.6, xs - 0.9 - 0.4)
    ax.set_ylim(0, ymax * 1.22)
    ax.set_ylabel(S.METRIC_LABEL["auc"], labelpad=2)
    for dom, (a, b) in group_x.items():
        ax.text((a + b) / 2, ymax * 1.20, DOM_TXT[dom], ha="center", va="top", fontsize=6.8, color=S.INK,
                fontweight="bold")
    ax.axvline(group_x["asv"][1] + 0.95, color=S.GRID, lw=0.6)
    ax.tick_params(axis="x", length=0, pad=1.5)
    S.better_arrow(ax, x=-0.005, y=1.0)
    # surface: the class-blind published planner dips below field practice (label above its rung)
    xa = group_x["asv"][0] + S.ARM_ORDER.index("hernandez")
    ra = ladder_means(snap, "asv", "auc").get("hernandez")
    if ra is not None:
        ax.text(xa, ra["hi"] + ymax * 0.035, "class-blind", rotation=90, ha="center", va="bottom", fontsize=6.8,
                color=S.STRONG, fontweight="bold")
    # underwater: lumen and the published planner tie when the paired interval spans 0
    p = snap.one("fig_paired", domain="rov", arm="hernandez", metric="auc")
    mr = ladder_means(snap, "rov", "auc")
    if p is not None and not N.ci_excludes_zero(p["lo"], p["hi"]) and "hernandez" in mr and "lumen" in mr:
        x1 = group_x["rov"][0] + S.ARM_ORDER.index("hernandez")
        x2 = group_x["rov"][0] + S.ARM_ORDER.index("lumen")
        yb = max(mr["hernandez"]["hi"], mr["lumen"]["hi"]) + ymax * 0.05
        tk = ymax * 0.035
        xa1, xa2 = x1 - width / 2, x2 + width / 2          # the bracket spans both bars in full
        ax.plot([xa1, xa1, xa2, xa2], [yb - tk, yb, yb, yb - tk], color=S.INK, lw=0.7, zorder=4)
        ax.text((x1 + x2) / 2, yb + ymax * 0.015, "tie (n.s.)", ha="center", va="bottom", fontsize=6.5,
                color=S.INK, fontweight="bold")


def panel_gains(ax, snap):
    """Paired lumen - baseline on anytime picture quality: dot, 95 % CI whiskers, and the number line under each dot
    (diff · worlds won; for a tie, diff and CI). Rows: domain x {stack, GOSPA}."""
    rows = []
    for dom in DOMAINS:
        for arm in ("stack", "hernandez"):
            rows.append((dom, arm, snap.one("fig_paired", domain=dom, arm=arm, metric="auc")))
    ys = {("asv", "stack"): 4.6, ("asv", "hernandez"): 3.35, ("rov", "stack"): 1.3, ("rov", "hernandez"): 0.0}
    lim = 0.0
    for dom, arm, r in rows:
        if r is not None and not N.isnan(r.get("diff")) and r.get("not_run") is not True:
            lim = max(lim, abs(r["lo"]), abs(r["hi"]))
    lim = lim * 1.10 if lim > 0 else 0.05
    left = -0.016
    for dom, arm, r in rows:
        y = ys[(dom, arm)]
        col = S.ARM_COLOR[arm]
        lab = "vs field stack" if arm == "stack" else "vs GOSPA planner"
        ax.text(-0.04, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.3,
                color=col)
        if r is None or r.get("not_run") is True or N.isnan(r.get("diff")):
            ax.text(lim * 0.02, y, "not run", ha="left", va="center", fontsize=6.0, color=S.GREY, style="italic")
            continue
        d, lo, hi = r["diff"], r["lo"], r["hi"]
        sig = N.ci_excludes_zero(lo, hi)
        ax.errorbar([d], [y], xerr=[[d - lo], [hi - d]], fmt="o", ms=3.0, color=S.OURS, mfc=S.OURS if sig else "white",
                    mew=0.9, elinewidth=1.0, capsize=2.2, capthick=1.0, zorder=3)
        if sig:
            num = f"{N.fmt_signed(d, 3)} \u00b7 {N.fmt_wins(r)}"
        else:
            ci_hi = N.fmt(hi, 3) if abs(hi) < 5e-4 else N.fmt_signed(hi, 3)   # as the \nv{} key prints it
            num = f"{N.fmt_signed(d, 3)} [{N.fmt_signed(lo, 3)}, {ci_hi}]"
            ax.text(hi + lim * 0.07, y, "tie (n.s.)", ha="left", va="center", fontsize=6.3, color=S.INK, fontweight="bold")
        ax.text(1.0, y - 0.52, num, ha="right", va="center", fontsize=6.0, color=S.INK,
                transform=ax.get_yaxis_transform(), zorder=5,
                bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none"))
    ax.set_xlim(left, lim)
    ax.axvline(0, color=S.INK2, lw=0.6, zorder=1)
    ax.set_ylim(-0.9, 5.8)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("lumen gain, paired", labelpad=1)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.0, 0.05]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: "0" if abs(v) < 1e-12 else N.fmt_signed(v, 2)))
    for dom, y in (("asv", 5.35), ("rov", 2.05)):
        ax.text(-0.04, y, DOM_TXT[dom].split(" ")[0], transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=6.3, color=S.INK, fontweight="bold")
    ax.text(1.0, 5.75, "better \u2192", ha="right", va="top", fontsize=6.0, color=S.INK2, fontweight="bold",
            transform=ax.get_yaxis_transform())


# ---------------------------------------------------------------------------------------------------------------- (b)
LOW_ARMS = ("frontier", "lawn")   # near zero in both domains: one shared grey label
GREY_TXT = "#6f6e6a"                # darker than the frontier line so the label reads at print size


def panel_curves(axs, snap, doms):
    for ax, dom in zip(axs, doms):
        curves = {}
        for r in snap.rows("fig_felt_curves", domain=dom):
            curves.setdefault(r["arm"], []).append(r)
        ytop = 0.0
        for arm in S.ARM_ORDER:
            if arm not in curves:
                continue
            c = sorted(curves[arm], key=lambda r: r["t_s"])
            t = np.array([r["t_s"] for r in c]) / 60.0
            q = np.array([r["q_mean"] for r in c])
            sd = np.array([r["q_sd"] for r in c])
            nn = np.array([r["n"] for r in c])
            half = 1.96 * sd / np.sqrt(np.maximum(nn, 1))
            col = S.ARM_COLOR[arm]
            lw = S.LW_OURS * 1.15 if arm == "lumen" else S.LW_DATA * 0.9
            if arm in ("lumen", "stack", "hernandez"):
                ax.fill_between(t, q - half, q + half, color=col, alpha=0.16 if arm == "lumen" else 0.10, lw=0,
                                zorder=1)
            ax.plot(t, q, color=col, lw=lw, zorder=4 if arm == "lumen" else 3,
                    ls=(0, (3.0, 1.0)) if arm == "hernandez" else "-")   # dash: tells GOSPA from lumen in grayscale
            ytop = max(ytop, float(np.max(q + half)))
            curves[arm] = (t, q)
        tdata = max(curves[a][0][-1] for a in curves)
        tmax = float(math.ceil(tdata - 1e-6))       # the mission length in whole minutes (5, 20)
        # direct labels in a column at the right end, spread so they do not collide; the two near-zero arms
        # (frontier, lawnmower) share one two-line grey label sitting on the axis floor
        ylim_top = ytop * 1.22
        ax_h_in = ax.get_position().height * ax.figure.get_figheight()
        line = (6.3 / 72.0) / ax_h_in * ylim_top * 1.05
        labs = []   # (y_centre, height, text, colour, bold)
        for a in curves:
            if a in LOW_ARMS:
                continue
            v = float(np.mean(curves[a][1][-max(3, len(curves[a][1]) // 10):]))
            labs.append([v, line, S.ARM_SHORT[a], S.ARM_COLOR[a], a == "lumen"])
        low = [a for a in LOW_ARMS if a in curves]
        if low:
            labs.append([line, line, "frontier, lawnmower", GREY_TXT, False])
        labs.sort(key=lambda L: L[0])
        if low:   # the grey label is pinned to the floor; everything above is pushed up as needed
            k0 = [i for i, L in enumerate(labs) if L[2].startswith("frontier")][0]
            labs.insert(0, labs.pop(k0))
            labs[0][0] = labs[0][1] / 2
        for k in range(1, len(labs)):
            need = labs[k - 1][0] + (labs[k - 1][1] + labs[k][1]) / 2
            labs[k][0] = max(labs[k][0], need)
        for y, h, txt, col, bold in labs:
            ax.text(tmax * 1.025, y, txt, va="center", ha="left", fontsize=6.3 if not txt.startswith("frontier")
                    else 6.0, color=col, fontweight="bold" if bold else "normal", clip_on=False, linespacing=1.0)
        ax.set_xlim(0, tmax)
        ax.set_ylim(0, ylim_top)
        ax.text(0.02, 0.97, DOM_TXT[dom], transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
                fontweight="bold", color=S.INK)
        # "X min sooner" only if its CI excludes 0 AND the stack's own mean curve reaches its end quality late
        # (on the surface the stack peaks early and fades, so "sooner" would mislead: show the end gap instead)
        r = snap.one("fig_felt_minutes_earlier", domain=dom, who="lumen", ref="stack")
        if r is not None and "lumen" in curves and "stack" in curves and not N.isnan(r.get("ref_end_q")):
            tl, ql = curves["lumen"]
            ts, qs = curves["stack"]
            yq = r["ref_end_q"]
            il, is_ = np.nonzero(ql >= yq)[0], np.nonzero(qs >= yq)[0]
            t_hit = tl[il[0]] if len(il) else None
            t_ref = ts[is_[0]] if len(is_) else tmax
            sooner_ok = (t_hit is not None and not N.isnan(r.get("min_earlier_meancurve"))
                         and N.ci_excludes_zero(r["lo"], r["hi"]) and (t_ref - t_hit) > 0.5 * tmax)
            if sooner_ok:
                ax.annotate("", xy=(t_hit, yq), xytext=(tmax, yq),
                            arrowprops=dict(arrowstyle="<->", lw=0.6, color=S.INK, shrinkA=0, shrinkB=0), zorder=6)
                ax.text(tmax * 0.985, yq + ytop * 0.035, f"{r['min_earlier_meancurve']:.1f} min sooner",
                        ha="right", va="bottom", fontsize=6.0, color=S.INK, zorder=6)
            else:
                p = snap.one("fig_paired", domain=dom, arm="stack", metric="q_end")
                if p is not None and N.ci_excludes_zero(p["lo"], p["hi"]):
                    ye_l = float(np.mean(ql[-max(3, len(ql) // 10):]))
                    ye_s = float(np.mean(qs[-max(3, len(qs) // 10):]))
                    xe = tmax * 0.975
                    ax.annotate("", xy=(xe, ye_l), xytext=(xe, ye_s),
                                arrowprops=dict(arrowstyle="<->", lw=0.6, color=S.INK, shrinkA=0, shrinkB=0),
                                zorder=6)
                    ax.text(xe, min(ye_l, ye_s) - ytop * 0.03, f"{N.fmt_signed(p['diff'], 3)} at end",
                            ha="right", va="top", fontsize=6.0, color=S.INK, zorder=6)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1 if tmax <= 6 else 5))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
        ax.tick_params(axis="x", pad=1.5)
    axs[-1].set_xlabel("mission time (min)", labelpad=1)


# ---------------------------------------------------------------------------------------------------------------- (c)
MARK = {"lumen": "o", "hernandez": "D", "stack": "s", "frontier": "^", "lawn": "^"}   # shapes survive grayscale


def panel_energy(axs, snap):
    """Per domain: anytime picture quality against mission energy (means, 95 % CIs), lumen's energy relative to the
    field stack written on the link between them, and the battery that bounds the mission."""
    bat = battery_wh()
    for ax, dom in zip(axs, DOMAINS):
        e = ladder_means(snap, dom, "energy_wh")
        q = ladder_means(snap, dom, "auc")
        xs, ys = [], []
        for arm in S.ARM_ORDER:
            if arm not in e or arm not in q:
                continue
            col = S.ARM_COLOR[arm]
            ex, ey = e[arm], q[arm]
            ax.errorbar([ex["value"]], [ey["value"]], xerr=[[ex["value"] - ex["lo"]], [ex["hi"] - ex["value"]]],
                        yerr=[[ey["value"] - ey["lo"]], [ey["hi"] - ey["value"]]], fmt=MARK[arm],
                        ms=4.6 if arm == "lumen" else (3.6 if arm in ("stack", "hernandez") else 3.0), color=col, mfc=col, mec="white" if arm == "lumen" else col,
                        mew=0.5, elinewidth=0.7, zorder=5 if arm == "lumen" else 4)
            xs += [ex["lo"], ex["hi"]]
            ys += [ey["hi"]]
        if "lumen" in e and "stack" in e:
            xl, yl = e["lumen"]["value"], q["lumen"]["value"]
            xk, yk = e["stack"]["value"], q["stack"]["value"]
            ax.annotate("", xy=(xl, yl), xytext=(xk, yk), zorder=3,
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=S.OURS, mutation_scale=6,
                                        shrinkA=3.5, shrinkB=4.5, ls=(0, (2.2, 1.2))))
            pct = 100.0 * (round(xl, 1) - round(xk, 1)) / round(xk, 1)   # from the means as printed (1 dp)
            word = f"{N.MINUS}{abs(pct):.0f} % energy" if pct < 0 else f"+{pct:.0f} % energy"
            ytxt = max(yl, yk) + max(ys) * 0.05      # above the link, clear of both points
            xtxt = (xl + xk) / 2
            ax.text(xtxt, ytxt, word, ha="center", va="bottom", fontsize=6.3, color=S.OURS,
                    fontweight="bold", zorder=6, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
        x0, x1 = min(xs), max(xs)
        pad = (x1 - x0) * 0.12
        ax.set_xlim(max(0.0, x0 - (3.0 if dom == "asv" else 4.0) * pad), x1 + pad)   # room on the left for the labels
        ax.set_ylim(-max(ys) * 0.08, max(ys) * 1.45)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
        ax.tick_params(axis="x", pad=1.5)
        # direct labels (offsets in points from each mean; chosen per domain where there is room)
        yr = max(ys) * 1.45
        LAB = {"asv": {"lumen": (-5, 0, "right", "center"), "stack": (3, -5, "right", "top"),
                       "hernandez": (-3, 3, "right", "bottom"), "low": (5, 0, "left", "center")},
               "rov": {"lumen": (0, -6, "center", "top"), "stack": (4, -5, "right", "top"),
                       "hernandez": (0, 5, "center", "bottom"), "low": (5, 2, "left", "center")}}[dom]
        # the grey low rungs are named once, in the surface row (same triangles underwater)
        for arm, key in (("lumen", "lumen"), ("stack", "stack"), ("hernandez", "hernandez")) + \
                ((("frontier", "low"),) if dom == "asv" else ()):
            if arm not in e or arm not in q:
                continue
            dx, dy, ha, va = LAB[key]
            if key == "low":
                xa = max(e[a_]["value"] for a_ in LOW_ARMS if a_ in e)
                ya = max(q[a_]["value"] for a_ in LOW_ARMS if a_ in q)
                txt, col = ("frontier, lawnmower" if dom == "asv" else "frontier,\nlawnmower"), GREY_TXT
            else:
                xa, ya = e[arm]["value"], q[arm]["value"]
                txt, col = {"lumen": "lumen", "stack": "field stack", "hernandez": "GOSPA"}[arm], S.ARM_COLOR[arm]
            ax.annotate(txt, xy=(xa, ya), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=6.0, color=col, fontweight="bold" if arm == "lumen" else "normal", zorder=6,
                        linespacing=0.95)
        ax.text(1.03, 0.5, DOM_TXT[dom].split(" ")[0], transform=ax.transAxes, ha="left", va="center",
                rotation=270, fontsize=6.3, fontweight="bold", color=S.INK)
    axs[-1].set_xlabel("mission energy (Wh)", labelpad=1)


def build(snap):
    S.apply()
    W, H = S.FULL_W, 2.05
    fig = S.figure("full", H)
    fig.set_constrained_layout(False)
    bot, top = 0.52, 1.72
    gap = 0.17
    hh = (top - bot - gap) / 2
    ax_in = lambda x0, y0, w, h: fig.add_axes([x0 / W, y0 / H, w / W, h / H])
    a = ax_in(0.42, bot, 1.58, top - bot)
    g = ax_in(2.76, bot, 0.60, top - bot)
    doms_c = [d for d in DOMAINS if snap.rows("fig_felt_curves", domain=d)]
    xb, wb = 3.86, 1.00
    if len(doms_c) >= 2:
        bs = [ax_in(xb, bot + hh + gap, wb, hh), ax_in(xb, bot, wb, hh)]
    else:
        bs = [ax_in(xb, bot, wb, top - bot)]
    xc, wc = 6.00, 1.04
    cs = [ax_in(xc, bot + hh + gap, wc, hh), ax_in(xc, bot, wc, hh)]
    panel_ladder(a, snap)
    panel_gains(g, snap)
    if doms_c:
        panel_curves(bs, snap, doms_c)
    panel_energy(cs, snap)
    # one y label per stacked pair
    fig.text((xb - 0.34) / W, (bot + (top - bot) / 2) / H, "picture quality (HOTA)", rotation=90, ha="center",
             va="center", fontsize=plt_fs())
    fig.text((xc - 0.33) / W, (bot + (top - bot) / 2) / H, S.METRIC_LABEL["auc"], rotation=90, ha="center",
             va="center", fontsize=plt_fs())
    S.better_arrow(cs[0], x=-0.02, y=1.0)
    S.panel_title(a, "a", "the rule ladder, and lumen's paired gain", x=-0.22, pad=6)
    S.panel_title(bs[0], "b", "picture against mission time", x=-0.30, pad=6)
    S.panel_title(cs[0], "c", "picture against energy", x=-0.36, pad=6)
    snap.stamp(fig)
    return fig


def plt_fs():
    return matplotlib.rcParams["axes.labelsize"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default="data/dryrun_dev")
    a = ap.parse_args(argv)
    snap = N.Snap(a.snap)
    fig = build(snap)
    print(S.save(fig, "headline"))


if __name__ == "__main__":
    main()
