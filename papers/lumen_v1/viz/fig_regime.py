"""Fig. 5 (figs/regime.pdf, column 3.5 x 3.1 in): where lumen pays.

(a) ASV and (b) ROV condition grids (fig_regime.csv, analyze REGIME_AXES): each tile = lumen minus the best other arm
    in that cell on anytime picture quality, that arm's initial (S/H/F/L) and a dot when the paired 95 % CI excludes 0.
    Blue = lumen pays, orange = a baseline is better. Cells not reported are hatched "not run" (never interpolated).
    Column headers: the camera's identification range there (capability tables, viz/ranges.json, lamp on, night).
(c) remove a sensor (fig_ablation.csv, lumen only): identification (ID-F1), full set vs each variant.
Fallbacks: no ablation -> (a)+(b) only; no regime -> "why lumen pays": ablation + stress dot plot (fig_stress.csv);
neither -> no figure (exit code 3).
    ~/lumen/.venv/bin/python papers/lumen_v1/viz/fig_regime.py --snap data/dryrun_dev [--aux /data/lumen/paper_viz/dev_regime]
--aux reads fig_regime/fig_ablation/fig_stress from a scratch analyze --dev build when the snapshot lacks them; such a
figure always carries the DEV stamp.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import numbers as N  # noqa: E402
import style as S  # noqa: E402

AXES = {"asv": ("vis_m", [20000.0, 1000.0, 200.0, 50.0], "ambient_lux", [3.0, 0.1, 0.001]),
        "rov": ("c530", [0.15, 0.4, 0.8, 1.5, 2.2], "ambient_lux", [0.1, 0.001])}
BASE_ARMS = ("hernandez", "stack", "frontier", "lawn")


def _src(snap, aux, name):
    """Rows of fig_<name> from the snapshot, else from the aux (dev) build. Returns (rows, used_aux)."""
    rows = snap.csv(name)
    if rows or aux is None:
        return rows, False
    return aux.csv(name), bool(aux.csv(name))


def parse_cell(cell):
    out = {}
    for kv in cell.split(","):
        k, v = kv.strip().split("=")
        out[k.strip()] = float(v)
    return out


def regime_table(rows, dom, metric="auc"):
    """{(col_value, row_value): dict(diff, lo, hi, arm, wins, n, status)} for the domain."""
    xk, xs, yk, ys = AXES[dom]
    cells = {}
    for r in rows:
        if r["domain"] != dom:
            continue
        c = parse_cell(r["cell"])
        key = (c.get(xk), c.get(yk))
        cells.setdefault(key, []).append(r)
    out = {}
    for key, rs in cells.items():
        rep = [r for r in rs if r.get("metric") == metric and str(r.get("status", "")).startswith("reported")]
        lum = [r for r in rep if r["method"] == "lumen"]
        base = [r for r in rep if r["method"] in BASE_ARMS and not N.isnan(r.get("mean"))]
        if not lum or not base:
            out[key] = dict(status="not run")
            continue
        best = max(base, key=lambda r: r["mean"])
        out[key] = dict(status=best.get("status", "reported"), diff=best["diff"], lo=best["diff_lo"],
                        hi=best["diff_hi"], arm=best["method"], wins=best.get("wins"), n=best.get("n_seeds"),
                        lumen=lum[0]["mean"])
    return out


def id_headers(dom):
    """Camera identification range (m) per column from viz/ranges.json, lamp on, night (0.001 lx), ball."""
    try:
        d = json.load(open(os.path.join(HERE, "ranges.json")))
    except OSError:
        return {}
    out = {}
    for r in d["rows"]:
        if r["domain"] != dom or r["sensor"] != "cam" or r.get("shape", "ball") != "ball" or abs(r["lamp"] - 1) > 1e-6:
            continue
        if abs(r["ambient_lux"] - 0.001) > 1e-9:
            continue
        col = r["vis_m"] if dom == "asv" else r["c530"]
        out[float(col)] = r["identify_far"]
    return out


def fmt_col(dom, v):
    if dom == "asv":
        return f"{v / 1000:g} km" if v >= 1000 else f"{v:g} m"
    return f"{v:g}"


def fmt_lux(v):
    return f"{v:g} lx"


def panel_grid(ax, table, dom, vmax, letter, title):
    xk, xs, yk, ys = AXES[dom]
    nx, ny = len(xs), len(ys)
    cmap = S.REGIME_CMAP
    for i, xv in enumerate(xs):
        for j, yv in enumerate(ys):
            y = ny - 1 - j
            t = table.get((xv, yv), {"status": "not run"})
            if t["status"] == "not run" or N.isnan(t.get("diff")):
                ax.add_patch(Rectangle((i, y), 1, 1, facecolor=S.TINT, edgecolor="white", lw=1.2, hatch="////",
                                       zorder=1))
                ax.text(i + 0.5, y + 0.5, "not run", ha="center", va="center", fontsize=6.0, color=S.GREY,
                        bbox=dict(boxstyle="square,pad=0.08", fc=S.TINT, ec="none"))
                continue
            d = t["diff"]
            col = cmap(0.5 + 0.5 * max(-1.0, min(1.0, d / vmax)))
            ax.add_patch(Rectangle((i, y), 1, 1, facecolor=col, edgecolor="white", lw=1.2, zorder=1))
            strong = abs(d) / vmax > 0.6
            tc = "white" if strong else S.INK
            sig = N.ci_excludes_zero(t["lo"], t["hi"])
            ax.text(i + 0.5, y + 0.58, N.fmt_signed(d, 3), ha="center", va="center", fontsize=6.5, color=tc,
                    fontweight="bold")
            ax.text(i + 0.5, y + 0.24, f"vs {S.ARM_INITIAL.get(t['arm'], t['arm'][:1].upper())}"
                    + (" •" if sig else ""), ha="center", va="center", fontsize=6.0, color=tc)
    ax.set_xlim(0, nx)
    ax.set_ylim(0, ny)
    ax.xaxis.tick_top()
    ax.set_xticks([i + 0.5 for i in range(nx)])
    ax.set_xticklabels([fmt_col(dom, v) for v in xs], fontsize=6.3)
    ax.set_yticks([ny - 1 - j + 0.5 for j in range(ny)])
    ax.set_yticklabels([fmt_lux(v) for v in ys], fontsize=6.3)
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_aspect("auto")
    xl = "visibility \u2192" if dom == "asv" else "turbidity $c$ \u2192"
    ax.text(-0.03, ny + 0.06, xl, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6.3,
            color=S.INK2)
    # identification-range line under the grid (capability tables)
    hdr = id_headers(dom)
    for i, xv in enumerate(xs):
        idr = hdr.get(float(xv))
        txt = "none" if idr is None or N.isnan(idr) else f"{idr:.1f} m"
        ax.text(i + 0.5, -0.08, txt, ha="center", va="top", fontsize=6.0, color=S.GOLD_TXT)
    ax.text(-0.03, -0.08, "camera ID range", transform=ax.get_yaxis_transform(), ha="right", va="top",
            fontsize=6.0, color=S.GOLD_TXT)
    S.panel_title(ax, letter, title, x=-0.27, pad=11)


def variant_label(full, var):
    fs = set(re.sub(r"\(.*?\)", "", full).split("+"))
    vs_raw = var
    vs = set(re.sub(r"\(.*?\)", "", var).split("+"))
    gone, added = fs - vs, vs - fs
    names = {"lidar": "lidar", "sonar": "sonar", "lamp": "lamp", "lamps": "lamps", "cam": "camera",
             "thermal": "thermal camera"}
    if gone and not added:
        return "without " + " and ".join(names.get(g, g) for g in sorted(gone))
    if added and not gone:
        return "with " + " and ".join(names.get(a, a) for a in sorted(added))
    m = re.search(r"\((.*?)\)", vs_raw)
    if m:
        return m.group(1).replace("boom", "lamps on a").strip() + " boom" if "boom" in m.group(1) else m.group(1)
    return var


def panel_ablation(ax, rows, letter, metric="IDF1"):
    lum = [r for r in rows if r["method"] == "lumen"]
    doms = [d for d in ("asv", "rov") if any(r["domain"] == d for r in lum)]
    y = 0
    yt, yl = [], []
    xmax = 0.0
    for dom in doms:
        rs = [r for r in lum if r["domain"] == dom]
        full = [r for r in rs if r["variant"] == r["full"]]
        rest = [r for r in rs if r["variant"] != r["full"]]
        rest.sort(key=lambda r: r.get(f"{metric}_vs_full", 0.0))
        for r in full + rest:
            isfull = r["variant"] == r["full"]
            v, lo, hi = r[metric], r[f"{metric}_lo"], r[f"{metric}_hi"]
            col = S.OURS if isfull else S.OURS2
            ax.barh(y, v, height=0.66, color=col, edgecolor="none", zorder=2)
            ax.plot([lo, hi], [y, y], color=S.INK, lw=0.6, zorder=3)
            xmax = max(xmax, hi)
            lab = dom.upper() + ": " + ("all sensors" if isfull else variant_label(r["full"], r["variant"]))
            yt.append(y)
            yl.append(lab)
            if not isfull:
                d = r.get(f"{metric}_vs_full")
                sig = N.ci_excludes_zero(r.get(f"{metric}_vs_full_lo"), r.get(f"{metric}_vs_full_hi"))
                ax.text(max(hi, v) + 0.01, y, N.fmt_signed(d, 2) + (" •" if sig else ""), ha="left",
                        va="center", fontsize=6.0, color=S.INK)
            y -= 1
        y -= 0.6
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=6.3)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, xmax * 1.25 if xmax > 0 else 1)
    ax.set_ylim(y + 0.6 - 0.5, 0.6)
    ax.set_xlabel("identification (ID-F1)", labelpad=1)
    ax.spines["left"].set_visible(False)
    S.panel_title(ax, letter, "remove a sensor from lumen's robot", x=-0.70, pad=3)


def panel_stress(ax, rows, letter):
    """Fallback: lumen minus the best other arm per adversary family (auc), paired CI, by domain."""
    fams = {}
    for r in rows:
        if r.get("metric") != "auc" or r["arm"] not in BASE_ARMS or N.isnan(r.get("diff")):
            continue
        k = (r["domain"], r["family"])
        if k not in fams or r["mean"] > fams[k]["mean"]:
            fams[k] = r
    items = sorted(fams.items())
    for i, ((dom, fam), r) in enumerate(items):
        y = -i
        sig = N.ci_excludes_zero(r["diff_lo"], r["diff_hi"])
        col = S.OURS if r["diff"] >= 0 else S.ALERT
        ax.plot([r["diff_lo"], r["diff_hi"]], [y, y], color=col, lw=1.0)
        ax.plot([r["diff"]], [y], "o", ms=3.2, color=col, mfc=col if sig else "white")
    ax.set_yticks([-i for i in range(len(items))])
    ax.set_yticklabels([f"{d.upper()} {f.split('_', 1)[1].replace('_', ' ')}" for (d, f), _ in items], fontsize=6.0)
    ax.axvline(0, color=S.INK2, lw=0.6)
    ax.set_xlabel("lumen minus best other arm (anytime picture quality)", labelpad=1)
    S.panel_title(ax, letter, "adversarial scenario families", x=-0.5, pad=3)


def build(snap, aux=None):
    S.apply()
    reg, aux_r = _src(snap, aux, "fig_regime")
    abl, aux_a = _src(snap, aux, "fig_ablation")
    stress, aux_s = _src(snap, aux, "fig_stress")
    tabs = {d: regime_table(reg, d) for d in ("asv", "rov")}
    have_reg = any(t.get("status") != "not run" for d in tabs for t in tabs[d].values())
    have_abl = bool([r for r in abl if r["method"] == "lumen"])
    if not have_reg and not have_abl and not stress:
        return None
    W, H = S.COL_W, 3.1
    fig = S.figure("col", H)
    fig.set_constrained_layout(False)
    ax_in = lambda x0, y0, w, h: fig.add_axes([x0 / W, y0 / H, w / W, h / H])
    used_aux = False
    if have_reg:
        used_aux = aux_r
        diffs = [abs(t["diff"]) for d in tabs for t in tabs[d].values() if t.get("status") != "not run"
                 and not N.isnan(t.get("diff"))]
        vmax = max(diffs) if diffs and max(diffs) > 0 else 0.05
        if have_abl:
            a = ax_in(0.72, 2.18, 2.70, 0.60)
            b = ax_in(0.72, 1.26, 2.70, 0.44)
            c = ax_in(1.42, 0.28, 1.95, 0.52)
            ky = 0.98
        else:
            a = ax_in(0.72, 1.90, 2.70, 0.90)
            b = ax_in(0.72, 0.62, 2.70, 0.62)
            c = None
            ky = 0.22
        panel_grid(a, tabs["asv"], "asv", vmax, "a", "surface (ASV)")
        panel_grid(b, tabs["rov"], "rov", vmax, "b", "underwater (ROV)")
        if c is not None:
            used_aux = used_aux or aux_a
            panel_ablation(c, abl, "c")
        # colour key (one line, under the grids)
        x0 = 0.72
        for col, txt, w in ((S.OURS, "lumen pays", 0.66), (S.ALERT, "a baseline is better", 1.08)):
            fig.patches.append(Rectangle((x0 / W, ky / H), 0.09 / W, 0.07 / H, transform=fig.transFigure,
                                         facecolor=col, edgecolor="none", figure=fig))
            fig.text((x0 + 0.12) / W, (ky + 0.035) / H, txt, ha="left", va="center", fontsize=6.0, color=S.INK2)
            x0 += w
        fig.text(x0 / W, (ky + 0.035) / H, "\u2022 95 % CI excludes 0",
                 ha="left", va="center", fontsize=6.0, color=S.INK2)
    else:   # fallback 2: why lumen pays
        a = ax_in(1.42, 1.75, 1.95, 1.10) if have_abl else None
        b = ax_in(1.42, 0.35, 1.95, 1.05) if stress else None
        if a is not None:
            used_aux = used_aux or aux_a
            panel_ablation(a, abl, "a")
        if b is not None:
            used_aux = used_aux or aux_s
            panel_stress(b, stress, "b")
    if snap.is_dev or used_aux:
        nm = snap.name + (" + " + aux.name if used_aux else "")
        fig.text(0.998, 0.998, f"DEV DATA · {nm}", ha="right", va="top", fontsize=6.0, color=N.DEV_RED,
                 fontweight="bold", family="sans-serif", zorder=100)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default="data/dryrun_dev")
    ap.add_argument("--aux", default=None, help="dev scratch analyze build (stamps DEV)")
    a = ap.parse_args(argv)
    snap = N.Snap(a.snap)
    aux = N.Snap(a.aux) if a.aux else None
    fig = build(snap, aux)
    if fig is None:
        print("fig_regime: no regime, ablation or stress data in the snapshot; Fig. 5 is cut")
        sys.exit(3)
    print(S.save(fig, "regime"))


if __name__ == "__main__":
    main()
