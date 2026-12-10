"""MVE-1: light position in media (H1/H1b pilot). F0 photometry, one camera + one light, no planner.

Sections (each writes one CSV under ~/.cache/lumen-runs/mve12/<timestamp>-mve1/):
  bands.csv     r50 per domain x band x target class x C_L x arm (s0, boom, free_far, free) + generalised-T5
                prediction; plus patch-radius sensitivity (w = 0 point target, w = 2 m cue patch) and the
                no-backscatter decomposition (omega = 0) for the dark class.
  phase.csv     G = r50(arm)/r50(s0) on a (sigma, omega) grid (water and air optics) x C_L, sim and prediction.
  boundary.csv  sigma where G first reaches 1.2 and where it falls back below 1.2 (sim vs prediction).
  h1b.csv       boom capture ratio per band: per camera, and at equal $ and equal energy (team proxy).
  controls.csv  K2, K4, K8, K9, K10, K11 checks.
Usage: python -m lumen.mve12.mve1 [--quick] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time

import numpy as np

from .common import (ARMS, Ctx, eval_configs, finish_meta, get_domain, lateral_r50, make_ctx, make_run_dir, r50,
                     set_threads)
from .t5 import predict, range_lateral

DOMAIN_BANDS = {
    "water": ["dark", "clear", "moderate", "turbid", "murky", "very_turbid", "harbour"],
    "drone": ["dark", "haze", "light_fog", "fog", "dense_fog", "thick_fog", "light_smoke", "smoke", "dense_smoke"],
    "swarm": ["dark", "dust", "light_smoke", "smoke", "dense_smoke", "very_dense_smoke", "smoldering_smoke"],
}
CLASSES = ["dark", "light", "retro"]
C_LS = [0.02, 0.1, 0.36]
# ASSUMPTION (no boom entry in design/cost_model.yaml): boom/mast add-on per domain at s_max.
#   water: 1 m carbon boom + cable + float, $200, 0.8 kg, +9 W drag (10 % of move_w 90 W)
#   drone: 0.5 m carbon arm + counterweight for the 130 g lamp, $30, 0.19 kg -> 128 W/kg x 0.19 = 24 W hover
#   swarm: 0.3 m mast, $10, 0.05 kg, ~0 W
BOOM = {"water": dict(cost=200.0, mass=0.8, dP=9.0), "drone": dict(cost=30.0, mass=0.19, dP=24.3),
        "swarm": dict(cost=10.0, mass=0.05, dP=0.0)}


def _cost_types():
    import yaml
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs",
                     "design", "cost_model.yaml")
    d = yaml.safe_load(open(p))
    return {dom: d["domains"][dom]["types"] for dom in ("water", "drone", "swarm")}


def _w(fh, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    wr = csv.DictWriter(fh, fieldnames=keys)
    wr.writeheader()
    wr.writerows(rows)


def band_rows(ctx: Ctx, extra: dict, with_pred: bool = True) -> list:
    rows = []
    sim = {}
    for arm in ARMS:
        r, info = r50(ctx, arm)
        sim[arm] = r
        rows.append(dict(extra, **ctx.meta, arm=arm, w=ctx.w, r50=r, **{f"best_{k}": v for k, v in info.items()}))
    pred = predict(ctx) if with_pred else {}
    for row in rows:
        a = row["arm"]
        row["G"] = row["r50"] / sim["s0"] if sim["s0"] > 0 else float("nan")
        row["tau_s0"] = ctx.meta["sigma"] * sim["s0"]
        row["tau"] = ctx.meta["sigma"] * row["r50"]
        # single-scatter validity (theory A1: sigma R < ~3): cap the arm's range at max(r50_s0, 3/sigma)
        sg = ctx.meta["sigma"]
        cap = max(sim["s0"], 3.0 / sg) if sg > 0 else float("inf")
        row["G_A1cap"] = min(row["r50"], cap) / sim["s0"] if sim["s0"] > 0 else float("nan")
        if pred:
            row["r50_pred"] = pred[a]
            row["G_pred"] = pred[a] / pred["s0"] if pred["s0"] > 0 else float("nan")
    return rows


# ------------------------------------------------------------------------------------------------------------
def run_bands(quick: bool):
    rows = []
    for dom, bands in DOMAIN_BANDS.items():
        for band in (bands[::3] if quick else bands):
            for cls in (CLASSES[:1] if quick else CLASSES):
                for cl in C_LS:
                    ctx = make_ctx(dom, band, cls, contrast_th=cl)
                    rows += band_rows(ctx, dict(domain=dom, variant="main"))
            # sensitivity (dark, domain-default C_L): patch radius and no-backscatter decomposition
            dflt = get_domain(dom).modality("camera")["contrast_th"]
            for w in (0.0, 2.0):
                ctx = make_ctx(dom, band, "dark", contrast_th=dflt, w=w)
                rows += band_rows(ctx, dict(domain=dom, variant=f"w={w:g}"), with_pred=False)
            for cl in C_LS:     # F0 c_inc = 1 convention (upper bound on separation gains), for comparison
                ctx = make_ctx(dom, band, "dark", contrast_th=cl)
                ctx.cinc_one = True
                rows += band_rows(ctx, dict(domain=dom, variant="cinc=1"), with_pred=False)
            m = dict(get_domain(dom).medium(band))
            m["omega"] = 0.0
            m.pop("back_lobe", None)
            ctx = make_ctx(dom, band, "dark", contrast_th=dflt, medium_override=m)
            ctx.meta["band"] = band
            rows += band_rows(ctx, dict(domain=dom, variant="omega=0"), with_pred=False)
    return rows


def run_phase(quick: bool):
    sig = np.geomspace(1e-4, 2.0, 10 if quick else 22)
    rows = []
    specs = [("water", [0.1, 0.3, 0.5, 0.7, 0.9], C_LS, 0.92, None),
             ("drone", [0.3, 0.6, 0.9, 0.999], [0.02, 0.36], 0.85, None)]
    for dom, omegas, cls_, g, lobe in specs:
        for om in (omegas[::2] if quick else omegas):
            for cl in cls_:
                for s in sig:
                    m = dict(sigma=float(s), omega=float(om), g=g)
                    ctx = make_ctx(dom, None, "dark", contrast_th=cl, medium_override=m)
                    rows += band_rows(ctx, dict(domain=dom, variant="phase"))
    return rows


def boundaries(phase_rows):
    out = []
    keyf = lambda r: (r["domain"], r["omega"], r["contrast_th"], r["arm"])
    groups = {}
    for r in phase_rows:
        groups.setdefault(keyf(r), []).append(r)
    for (dom, om, cl, arm), rs in groups.items():
        if arm == "s0":
            continue
        rs = sorted(rs, key=lambda r: r["sigma"])
        s = np.array([r["sigma"] for r in rs])
        rec = dict(domain=dom, omega=om, contrast_th=cl, arm=arm)
        for lab, key in (("sim", "G"), ("pred", "G_pred")):
            G = np.array([r[key] for r in rs])
            on, off = _crossings(s, G, 1.2)
            rec[f"sigma_on_{lab}"], rec[f"sigma_off_{lab}"] = on, off
            rec[f"Gmax_{lab}"] = float(np.nanmax(G))
            rec[f"sigma_at_Gmax_{lab}"] = float(s[int(np.nanargmax(G))])
        a, b = rec["sigma_on_sim"], rec["sigma_on_pred"]
        rec["on_err_frac"] = (b - a) / a if (a and b and np.isfinite(a) and np.isfinite(b)) else float("nan")
        out.append(rec)
    return out


def _crossings(s, G, thr):
    """First sigma (log-interpolated) where G rises to >= thr, and first sigma after that where it falls below."""
    on = off = float("nan")
    above = G >= thr
    idx = np.nonzero(above)[0]
    if idx.size == 0:
        return on, off
    i = idx[0]
    on = float(s[0]) if i == 0 else _interp(s[i - 1], s[i], G[i - 1], G[i], thr)
    after = np.nonzero(~above[i:])[0]
    if after.size:
        j = i + after[0]
        off = _interp(s[j - 1], s[j], G[j - 1], G[j], thr)
    return on, off


def _interp(s1, s2, g1, g2, thr):
    if g2 == g1:
        return float(s2)
    f = (thr - g1) / (g2 - g1)
    return float(math.exp(math.log(s1) + f * (math.log(s2) - math.log(s1))))


def h1b(rows):
    """Capture ratios from the main dark-class rows."""
    ct = _cost_types()
    out = []
    main = [r for r in rows if r["variant"] in ("main", "w=2", "cinc=1") and r["target_class"] == "dark"]
    keys = sorted({(r["variant"], r["domain"], r["band"], r["contrast_th"]) for r in main})
    for var, dom, band, cl in keys:
        rr = {r["arm"]: r for r in main
              if (r["variant"], r["domain"], r["band"], r["contrast_th"]) == (var, dom, band, cl)}
        if "s0" not in rr or rr["s0"]["r50"] <= 0:
            continue
        r0, rb, rf, rff = (rr[a]["r50"] for a in ("s0", "boom", "free", "free_far"))
        t = ct[dom]
        bat = get_domain(dom).platform["battery_wh"]
        T_lc = bat / t["LC"]["power_w_light_on"]
        T_lcb = bat / (t["LC"]["power_w_light_on"] + BOOM[dom]["dP"])
        T_pair = min(bat / t["C"]["power_w_light_on"], bat / t["L"]["power_w_light_on"])
        cost_2lc, cost_2b, cost_cl = 2 * t["LC"]["cost_usd"], 2 * (t["LC"]["cost_usd"] + BOOM[dom]["cost"]), \
            t["C"]["cost_usd"] + t["L"]["cost_usd"]
        eff0 = 2 * r0 * T_lc
        rec = dict(variant=var, domain=dom, band=band, contrast_th=cl, sigma=rr["s0"]["sigma"], omega=rr["s0"]["omega"],
                   r50_s0=r0, r50_boom=rb, r50_free_far=rff, r50_free=rf,
                   G_boom=rb / r0, G_free_far=rff / r0, G_free=rf / r0,
                   G_free_A1cap=rr["free"]["G_A1cap"], G_free_far_A1cap=rr["free_far"]["G_A1cap"])
        for lab, rsep in (("free", rf), ("free_far", rff)):
            Gb, Gs = rb / r0, rsep / r0
            rec[f"cap_ratio_percam_{lab}"] = Gb / Gs
            rec[f"cap_frac_percam_{lab}"] = (Gb - 1) / (Gs - 1) if Gs > 1.0001 else float("nan")
            GbE = 2 * rb * T_lcb / eff0
            GsE = 1 * rsep * T_pair / eff0
            rec[f"G$E_boom"] = GbE
            rec[f"G$E_{lab}"] = GsE
            rec[f"cap_ratio_$E_{lab}"] = GbE / GsE
            rec[f"cap_frac_$E_{lab}"] = (GbE - 1) / (GsE - 1) if GsE > 1.0001 else float("nan")
        rec.update(cost_2LC=cost_2lc, cost_2LCboom=cost_2b, cost_C_plus_L=cost_cl, T_LC_h=T_lc, T_LCboom_h=T_lcb,
                   T_pair_h=T_pair)
        out.append(rec)
    return out


def controls(quick: bool):
    rows = []
    # K2: sigma = 0, photon-limited variant (power 1e-5): lateral offset never improves r50 (Lambertian)
    for dom in ("water", "drone", "swarm"):
        for pf in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4):      # largest power at which sigma = 0 is photon-limited
            ctx = make_ctx(dom, "dark", "dark", power_frac=pf)
            r0 = lateral_r50(ctx, ctx.s0)
            if 0 < r0 < 0.8 * ctx.r_pix:
                break
        ss = [ctx.s0, 0.5, 1.0, 2.0, 5.0]
        rs = [lateral_r50(ctx, s) for s in ss]
        rows.append(dict(control="K2", domain=dom, detail=f"sigma=0 power {pf:g} (photon-limited) lateral s {ss}",
                         values=";".join(f"{r:.3f}" for r in rs),
                         passed=bool(all(r <= rs[0] * 1.001 for r in rs[1:]))))
        rf, info = r50(ctx, "free")
        rows.append(dict(control="K2-note", domain=dom,
                         detail=f"sigma=0 power {pf:g}: free (forward, near-target) light r50 / s0 (range asymmetry, "
                                f"H3 mechanism; not a K2 violation: K2 is about off-robot separation at equal distance)",
                         values=f"{rf / max(rs[0], 1e-9):.3f} (d={info.get('d_light_target', 0):.2f} m)",
                         passed=True))
        ctxd = make_ctx(dom, "dark", "dark")
        g = r50(ctxd, "free")[0] / r50(ctxd, "s0")[0]
        rows.append(dict(control="K2-full", domain=dom, detail="sigma=0 full power: G_free (pixel-limited => 1)",
                         values=f"{g:.3f}", passed=bool(abs(g - 1) < 0.01)))
    # K4 + K9: backscatter vs lateral separation at fixed R (water turbid, R = 3 m)
    ctx = make_ctx("water", "turbid", "dark")
    ss = np.array([1e-3, 0.01, 0.05, ctx.s0, 0.5, 1.0, 2.0, 4.0])
    B = np.array([eval_configs(ctx, 3.0, np.zeros(1), np.array([s]), np.radians(20.0))[2][0] for s in ss])
    rows.append(dict(control="K4", domain="water", detail="turbid R=3m theta=20: B vs s " + str(list(ss)),
                     values=";".join(f"{b:.4g}" for b in B), passed=bool(np.all(np.diff(B) < 0))))
    rows.append(dict(control="K9", domain="water", detail="B(s=1mm)/B(s0) (singular co-located veil)",
                     values=f"{B[0] / B[3]:.3g}", passed=bool(B[0] / B[3] > 3.0)))
    # K8: retro flip (r50 vs lateral s: retro falls, dark rises) in clear and turbid water and drone fog
    for dom, band in (("water", "dark"), ("water", "clear"), ("water", "turbid"), ("drone", "fog"),
                      ("swarm", "smoke")):
        res = {}
        ss = list(np.geomspace(0.01, 4.0, 7 if quick else 14))
        for cls in ("dark", "retro"):
            pf = 1e-3 if band == "dark" else 1.0          # dark band: photon-limited power (else pixel-limited)
            c = make_ctx(dom, band, cls, power_frac=pf)
            c.s0 = 0.0
            res[cls] = [lateral_r50(c, s) for s in ss]
        s_d, s_r = ss[int(np.argmax(res["dark"]))], ss[int(np.argmax(res["retro"]))]
        # flip: the retro optimum sits at (much) smaller separation than the Lambertian one
        flip = s_r < 0.5 * s_d or (res["retro"][0] >= max(res["retro"]) * 0.999 and s_d > ss[0])
        rows.append(dict(control="K8", domain=dom,
                         detail=f"{band}: s*_dark={s_d:.3f} s*_retro={s_r:.3f}; r50 vs s {[round(x, 3) for x in ss]} "
                                f"dark | retro", values=";".join(f"{v:.2f}" for v in res["dark"]) + " | " +
                         ";".join(f"{v:.2f}" for v in res["retro"]), passed=bool(flip)))
    # K11: power invariance of the optimum lateral separation s* (and of the free-light optimum)
    for dom, band in (("water", "turbid"), ("water", "murky"), ("drone", "dense_fog"), ("swarm", "smoke")):
        ss = np.geomspace(0.15, 12.0, 8 if quick else 20)
        stars, frees = [], []
        for pf in (0.01, 0.1, 1.0, 10.0):
            c = make_ctx(dom, band, "dark", power_frac=pf)
            rs = [lateral_r50(c, s) for s in ss]
            k = int(np.argmax(rs))
            stars.append((pf, ss[k], rs[k], rs[k] / max(range_lateral(c, c.s0), 1e-9)))
            rf, info = r50(c, "free")
            frees.append((pf, info.get("d_light_target", float("nan")), info.get("alpha_deg", float("nan")), rf))
        sv = np.array([s[1] for s in stars])
        rows.append(dict(control="K11", domain=dom, detail=f"{band} lateral s* per power (pf,s*,r50*)",
                         values=";".join(f"{p:g}:{s:.2f}:{r:.2f}" for p, s, r, _ in stars),
                         passed=bool(sv.max() / sv.min() < 1.5)))
        rows.append(dict(control="K11-free", domain=dom, detail=f"{band} free optimum per power (pf,d,alpha,r50)",
                         values=";".join(f"{p:g}:{d:.2f}:{a:.0f}:{r:.2f}" for p, d, a, r in frees), passed=True))
    return rows


def k10(hb):
    """K10: a regime where the boom saturates the gain (capture >= 0.9 per camera vs free_far) exists."""
    out = []
    for r in hb:
        if r["variant"] != "main":
            continue
        if r["cap_ratio_percam_free_far"] >= 0.9:
            out.append(f"{r['domain']}/{r['band']}/CL{r['contrast_th']:g}:{r['cap_ratio_percam_free_far']:.2f}")
    return dict(control="K10", domain="all", detail="bands with per-camera boom capture >= 0.9 vs free_far",
                values=" ".join(out), passed=bool(out))


# ------------------------------------------------------------------------------------------------------------
def plots(run_dir, rows, phase_rows, bounds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"boom": "#3b6ea8", "free_far": "#d08c2e", "free": "#3a9a5b"}
    # 1. gain per band (dark, default C_L)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, dom in zip(axes, DOMAIN_BANDS):
        dflt = get_domain(dom).modality("camera")["contrast_th"]
        rs = [r for r in rows if r["variant"] == "main" and r["domain"] == dom and r["target_class"] == "dark"
              and abs(r["contrast_th"] - dflt) < 1e-9]
        bands = [b for b in DOMAIN_BANDS[dom] if any(r["band"] == b for r in rs)]
        x = np.arange(len(bands))
        for i, arm in enumerate(("boom", "free_far", "free")):
            g = [next(r["G"] for r in rs if r["band"] == b and r["arm"] == arm) for b in bands]
            gp = [next(r["G_pred"] for r in rs if r["band"] == b and r["arm"] == arm) for b in bands]
            ax.bar(x + (i - 1) * 0.27, g, 0.25, color=col[arm], label=f"{arm} (F0)")
            ax.plot(x + (i - 1) * 0.27, gp, "k_", ms=10, mew=2, label="T5 pred" if i == 0 else None)
        ax.axhline(1.2, color="grey", ls=":", lw=1)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(bands, rotation=40, ha="right", fontsize=8)
        ax.set_title(f"{dom} (C_L={dflt:g}), dark target")
    axes[0].set_ylabel("detection-range gain over s0")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "mve1_gain_by_band.png"), dpi=130)
    plt.close(fig)
    # 2. phase: G vs sigma per omega (water, C_L = 0.36 and 0.02)
    for dom, cl in (("water", 0.36), ("water", 0.02), ("drone", 0.02)):
        rs = [r for r in phase_rows if r["domain"] == dom and abs(r["contrast_th"] - cl) < 1e-9]
        if not rs:
            continue
        oms = sorted({r["omega"] for r in rs})
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        for ax, arm in zip(axes, ("boom", "free_far", "free")):
            cmap = plt.get_cmap("viridis")
            for i, om in enumerate(oms):
                q = sorted([r for r in rs if r["omega"] == om and r["arm"] == arm], key=lambda r: r["sigma"])
                c = cmap(i / max(len(oms) - 1, 1))
                ax.plot([r["sigma"] for r in q], [r["G"] for r in q], "-o", ms=3, color=c, label=f"ϖ={om:g}")
                ax.plot([r["sigma"] for r in q], [r["G_pred"] for r in q], "--", color=c, lw=1)
            ax.axhline(1.2, color="grey", ls=":")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("σ (1/m)")
            ax.set_title(f"{dom} optics, {arm}, C_L={cl:g} (solid F0, dashed T5)")
        axes[0].set_ylabel("G = r50(arm)/r50(s0)")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(run_dir, f"mve1_phase_{dom}_CL{cl:g}.png"), dpi=130)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    set_threads(a.threads)
    cfg = dict(script="mve1", quick=a.quick, domain_bands=DOMAIN_BANDS, classes=CLASSES, C_L=C_LS, boom=BOOM,
               arms=list(ARMS), patch_w="target radius (main); 0 and 2 m sensitivity",
               target_phase="Lambert sphere", r_body={"water": 0.3, "drone": 0.3, "swarm": 0.15})
    run_dir = make_run_dir("mve1" + ("-quick" if a.quick else ""), cfg, a.out)
    t0 = time.time()
    tc = time.process_time()
    rows = run_bands(a.quick)
    with open(os.path.join(run_dir, "bands.csv"), "w", newline="") as fh:
        _w(fh, rows)
    print(f"bands: {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
    ph = run_phase(a.quick)
    with open(os.path.join(run_dir, "phase.csv"), "w", newline="") as fh:
        _w(fh, ph)
    bd = boundaries(ph)
    with open(os.path.join(run_dir, "boundary.csv"), "w", newline="") as fh:
        _w(fh, bd)
    print(f"phase: {len(ph)} rows, {time.time() - t0:.0f}s", flush=True)
    hb = h1b(rows)
    with open(os.path.join(run_dir, "h1b.csv"), "w", newline="") as fh:
        _w(fh, hb)
    ctl = controls(a.quick)
    ctl.append(k10(hb))
    with open(os.path.join(run_dir, "controls.csv"), "w", newline="") as fh:
        _w(fh, ctl)
    print(f"controls: {time.time() - t0:.0f}s", flush=True)
    plots(run_dir, rows, ph, bd)
    finish_meta(run_dir, wall_s=time.time() - t0, cpu_s=time.process_time() - tc)
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
