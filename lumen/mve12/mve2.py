"""MVE-2: product-effort search and the beam law (H2 pilot, T8). F0 detection kernels + greedy glimpse search.

Model. A downward-looking camera robot at standoff R0 above an N x N grid of 1 m cells (seabed / ground), light at
the built-in offset s0, aimed at the glimpse's aim cell. One glimpse = (aim cell, beam half-angle theta). Per-cell
detection for a target at ground offset rho from the aim point is F0 camera_pd (flux-conserving beam: narrower =
brighter on a smaller footprint; zero outside the camera FOV; beams that do not cover the target, R0 tan theta <
target radius, are not allowed). Glimpses are independent: q_j <- q_j (1 - pd_j); P(find by K) = sum_j p_j (1 - q_j).
Prior: Gaussian (std 0.75-6 m) or uniform -> prior entropy axis. Budget K glimpses (anytime curve 1..K_max).
Path: 'free' (any aim each glimpse) or 'path' (aim moves <= D_step per glimpse, starting off the prior mass; greedy
value adds a discounted reachability potential, identical for every arm).
Arms (all greedy on the same machinery):
  adaptive      choose (aim, theta) per glimpse                                  (the 'optimal beam' policy)
  fixed_<th>    theta fixed; best_fixed = best over theta, tuned per (cell, K)  (strongest fixed baseline)
  combo_default fixed native headlamp beam (widest in the domain set, 60 deg)     (combination-robot default)
  wf_u          planner uses the T8 relaxation: exponential detection in u = sqrt(phi_L phi_C), with phi_C = camera
                dwell (1 in FOV) and phi_L = delivered irradiance, i.e. pd_s = 1 - exp(-kappa sqrt(E/E_ref)), kappa
                calibrated on the widest beam's sweep width; chooses (aim, theta) on that model; scored with F0.
Usage: python -m lumen.mve12.mve2 [--quick] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import spearmanr

from lumen.photometry.f0 import omega_cached
from .common import eval_configs, finish_meta, make_ctx, make_run_dir, r50, set_threads

THETAS_DEG = [3.0, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0, 37.5, 45.0, 60.0]
CELLS = [("water", "clear", None), ("water", "turbid", None), ("water", "murky", None),
         ("water", "turbid", 0.02), ("water", "turbid", 0.1), ("drone", "dense_fog", None), ("swarm", "smoke", None)]
PRIORS = [0.75, 1.5, 3.0, 6.0, "uniform"]
R0_FACTORS = [0.2, 0.3, 0.45, 0.6, 0.75, 0.9]
K_MAX = 48
N = 41
D_STEP = 2.0
START_OFF = (-4.0, -4.0)


# ------------------------------------------------------------------------------------------------------------
def kernels(ctx, R0, thetas_deg, M):
    """F0 per-cell P_d kernels (2M+1)^2 per allowed theta, plus irradiance (for the wf_u surrogate)."""
    di = np.arange(-M, M + 1)
    DI, DJ = np.meshgrid(di, di, indexing="ij")
    rho = np.hypot(DI, DJ).astype(float)
    uniq, inv = np.unique(rho.ravel(), return_inverse=True)
    out, irr, ths = [], [], []
    sigma = ctx.meta["sigma"]
    for td in thetas_deg:
        th = math.radians(td)
        if R0 * math.tan(th) < ctx.w - 1e-9:
            continue
        pd = np.zeros(uniq.size)
        E = np.zeros(uniq.size)
        for k, r in enumerate(uniq):
            if math.atan2(r, R0) > ctx.fov_half:
                continue
            pd[k] = eval_configs(ctx, R0, np.zeros(1), np.array([ctx.s0]), th, ty=float(r), aim_at=(R0, 0.0))[0][0]
            rl = math.hypot(R0, r - ctx.s0)
            psi = abs(math.atan2(r - ctx.s0, R0) - math.atan2(-ctx.s0, R0))
            E[k] = ctx.flux / omega_cached(th) * math.exp(-math.log(2) * (psi / th) ** 2) * math.exp(-sigma * rl) / rl ** 2
        out.append(pd[inv].reshape(rho.shape))
        irr.append(E[inv].reshape(rho.shape))
        ths.append(td)
    return np.array(out), np.array(irr), ths


def prior_grid(spec, rng_center=(0.0, 0.0)):
    c = (N - 1) / 2.0
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    if spec == "uniform":
        p = np.ones((N, N))
    else:
        s = float(spec)
        p = np.exp(-((ii - c - rng_center[0]) ** 2 + (jj - c - rng_center[1]) ** 2) / (2 * s * s))
    p /= p.sum()
    H = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return p, H


def _place(K, a):
    """Kernel K ((2M+1)^2) placed with centre at cell a on the N x N grid (zero elsewhere)."""
    M = K.shape[0] // 2
    out = np.zeros((N, N))
    i0, j0 = a
    ia, ib = max(0, i0 - M), min(N, i0 + M + 1)
    ja, jb = max(0, j0 - M), min(N, j0 + M + 1)
    out[ia:ib, ja:jb] = K[ia - i0 + M:ib - i0 + M, ja - j0 + M:jb - j0 + M]
    return out


def greedy(p, plan_K, true_K, path: bool, k_max: int, disc: np.ndarray):
    """Greedy glimpse search. plan_K/true_K: (T, 2M+1, 2M+1) planner and true kernels (same theta list).
    Returns per-glimpse P(find) curve (true), chosen theta indices, and the planner's own predicted curve."""
    q_true = np.ones((N, N))
    q_plan = np.ones((N, N))
    c = (N - 1) // 2
    pos = (int(round(c + START_OFF[0])), int(round(c + START_OFF[1])))
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    curve, curve_plan, th_idx = [], [], []
    for _ in range(k_max):
        w = p * q_plan
        gains = np.array([fftconvolve(w, Kt[::-1, ::-1], mode="same") for Kt in plan_K])
        if path:
            reach = np.hypot(ii - pos[0], jj - pos[1]) <= D_STEP + 1e-9
            gmap = gains.max(0)
            pot = (disc * gmap.ravel()[None, :]).max(1).reshape(N, N)
            val = gains + 1.0 * pot[None]
            val[:, ~reach] = -np.inf
        else:
            val = gains
        t, i, j = np.unravel_index(int(np.argmax(val)), val.shape)
        pos = (int(i), int(j))
        q_plan *= 1.0 - _place(plan_K[t], pos)
        q_true *= 1.0 - _place(true_K[t], pos)
        curve.append(float((p * (1 - q_true)).sum()))
        curve_plan.append(float((p * (1 - q_plan)).sum()))
        th_idx.append(int(t))
    return np.array(curve), np.array(th_idx), np.array(curve_plan)


def run(quick: bool):
    rows, summ = [], []
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    P = np.stack([ii.ravel(), jj.ravel()], 1).astype(float)
    dist = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    disc = 0.7 ** (dist / D_STEP)
    k_max = 16 if quick else K_MAX
    cells = CELLS[:2] if quick else CELLS
    for dom, band, cl in cells:
        ctx0 = make_ctx(dom, band, "dark", contrast_th=cl)
        r0_s0, _ = r50(ctx0, "s0")
        for f in (R0_FACTORS[::2] if quick else R0_FACTORS):
            R0 = f * r0_s0
            ctx = make_ctx(dom, band, "dark", contrast_th=cl)
            M = int(math.ceil(R0 * math.tan(ctx.fov_half))) + 1
            Ks, Es, ths = kernels(ctx, R0, THETAS_DEG, M)
            if len(ths) == 0:
                continue
            # wf_u surrogate: pd_s = 1 - exp(-kappa sqrt(E / E_ref)), kappa matched to the F0 sweep width summed
            # over the allowed beams (Koopman-style calibration of the relaxation)
            Eref = Es.max()
            target = Ks.sum()
            lo, hi = 1e-6, 1e6
            for _ in range(80):
                kap = math.sqrt(lo * hi)
                if (1 - np.exp(-kap * np.sqrt(Es / Eref))).sum() < target:
                    lo = kap
                else:
                    hi = kap
            Kwf = 1 - np.exp(-kap * np.sqrt(Es / Eref))
            for pr in (PRIORS[::2] if quick else PRIORS):
                p, H = prior_grid(pr)
                for path in (False, True):
                    res = {}
                    res["adaptive"] = greedy(p, Ks, Ks, path, k_max, disc)
                    for t, td in enumerate(ths):
                        res[f"fixed_{td:g}"] = greedy(p, Ks[t:t + 1], Ks[t:t + 1], path, k_max, disc)
                    res["wf_u"] = greedy(p, Kwf, Ks, path, k_max, disc)
                    base = dict(domain=dom, band=band, contrast_th=ctx.meta["contrast_th"], sigma=ctx.meta["sigma"],
                                omega=ctx.meta["omega"], r50_s0=r0_s0, R0_factor=f, R0=R0,
                                prior=str(pr), H=H, path="path" if path else "free")
                    for arm, (cur, tix, cplan) in res.items():
                        for k in range(k_max):
                            thk = np.array(ths)[tix[:k + 1]] if arm in ("adaptive", "wf_u") else None
                            rows.append(dict(base, arm=arm, K=k + 1, P_find=cur[k],
                                             P_plan=cplan[k] if arm == "wf_u" else "",
                                             theta_first=ths[tix[0]] if arm in ("adaptive", "wf_u") else "",
                                             theta_mean=float(thk.mean()) if thk is not None else ""))
                    for K in range(1, k_max + 1):
                        fx = {td: res[f"fixed_{td:g}"][0][K - 1] for td in ths}
                        tbest = max(fx, key=fx.get)
                        pa, pb = res["adaptive"][0][K - 1], fx[tbest]
                        pc = fx[ths[-1]]
                        pw = res["wf_u"][0][K - 1]
                        rmst = lambda cur: float(np.mean(1 - cur[:K]))   # restricted mean 'not found' (TTF proxy)
                        summ.append(dict(base, K=K, P_adaptive=pa, P_best_fixed=pb, theta_best_fixed=tbest,
                                         P_combo_default=pc, P_wf_u=pw, P_wf_u_planned=res["wf_u"][2][K - 1],
                                         rel_adaptive_vs_fixed=(pa - pb) / max(pb, 1e-12),
                                         rel_wf_vs_fixed=(pw - pb) / max(pb, 1e-12),
                                         rel_fixed_vs_combo=(pb - pc) / max(pc, 1e-12),
                                         ttf_adaptive=rmst(res["adaptive"][0]),
                                         ttf_best_fixed=rmst(res[f"fixed_{tbest:g}"][0]),
                                         theta_adaptive_mean=float(np.array(ths)[res["adaptive"][1][:K]].mean()),
                                         kill_within_3pct=bool(abs(pa - pb) <= 0.03 * max(pb, 1e-12)),
                                         pass_10pct=bool(pa >= 1.10 * pb)))
            print(f"  {dom}/{band}/CL{ctx.meta['contrast_th']:g} R0={R0:.2f} kernels {ths}", flush=True)
    return rows, summ


def beam_law(summ):
    """Spearman of best-fixed theta with K (per band/R0/prior/path) and with prior entropy H (per K)."""
    out = []
    key = lambda r: (r["domain"], r["band"], r["contrast_th"], r["R0_factor"], r["path"])
    groups = {}
    for r in summ:
        groups.setdefault(key(r), []).append(r)
    for k, rs in groups.items():
        for pr in sorted({r["prior"] for r in rs}):
            q = sorted([r for r in rs if r["prior"] == pr], key=lambda r: r["K"])
            th = [r["theta_best_fixed"] for r in q]
            rho = spearmanr([r["K"] for r in q], th).correlation if len(set(th)) > 1 else 0.0
            out.append(dict(zip(("domain", "band", "contrast_th", "R0_factor", "path"), k), axis="K", prior=pr,
                            spearman=rho, thetas=";".join(f"{t:g}" for t in th)))
        for K in (1, 2, 4, 8, 16, 32, 48):
            q = sorted([r for r in rs if r["K"] == K], key=lambda r: r["H"])
            if len(q) < 3:
                continue
            th = [r["theta_best_fixed"] for r in q]
            rho = spearmanr([r["H"] for r in q], th).correlation if len(set(th)) > 1 else 0.0
            out.append(dict(zip(("domain", "band", "contrast_th", "R0_factor", "path"), k), axis="H", K=K,
                            spearman=rho, thetas=";".join(f"{t:g}" for t in th)))
    return out


def plots(run_dir, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = [r for r in summ if r["R0_factor"] == 0.9 and r["domain"] == "water" and r["band"] == "turbid"
           and abs(r["contrast_th"] - 0.36) < 1e-9]
    if not sel:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    priors = sorted({r["prior"] for r in sel}, key=lambda s: (s == "uniform", float(s) if s != "uniform" else 0))
    cmap = plt.get_cmap("viridis")
    for i, pr in enumerate(priors):
        q = sorted([r for r in sel if r["prior"] == pr and r["path"] == "path"], key=lambda r: r["K"])
        c = cmap(i / max(len(priors) - 1, 1))
        axes[0].plot([r["K"] for r in q], [r["theta_best_fixed"] for r in q], "-o", ms=3, color=c, label=f"prior {pr}")
        axes[1].plot([r["K"] for r in q], [100 * r["rel_adaptive_vs_fixed"] for r in q], "-o", ms=3, color=c)
        axes[2].plot([r["K"] for r in q], [r["P_adaptive"] for r in q], "-", color=c)
        axes[2].plot([r["K"] for r in q], [r["P_best_fixed"] for r in q], "--", color=c)
        axes[2].plot([r["K"] for r in q], [r["P_wf_u"] for r in q], ":", color=c)
    axes[0].set_xscale("log", base=2)
    axes[0].set_ylabel("best fixed beam half-angle (deg)")
    axes[0].set_xlabel("budget K (glimpses)")
    axes[0].legend(fontsize=7)
    axes[1].axhline(10, color="grey", ls=":")
    axes[1].axhline(3, color="r", ls=":")
    axes[1].set_xscale("log", base=2)
    axes[1].set_ylabel("adaptive vs best fixed, % P(find)")
    axes[1].set_xlabel("K")
    axes[2].set_xscale("log", base=2)
    axes[2].set_ylabel("P(find by K): adaptive -, best fixed --, wf_u :")
    axes[2].set_xlabel("K")
    fig.suptitle("MVE-2 water turbid, R0 = 0.9 r50(s0), path-constrained")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "mve2_beam_law_water_turbid.png"), dpi=130)
    plt.close(fig)


def _w(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    set_threads(a.threads)
    cfg = dict(script="mve2", quick=a.quick, thetas_deg=THETAS_DEG, cells=CELLS, priors=PRIORS, R0_factors=R0_FACTORS,
               K_max=K_MAX, N=N, cell_m=1.0, D_step=D_STEP, start_off=START_OFF, potential=dict(gamma=0.7, lam=1.0))
    run_dir = make_run_dir("mve2" + ("-quick" if a.quick else ""), cfg, a.out)
    t0, tc = time.time(), time.process_time()
    rows, summ = run(a.quick)
    _w(os.path.join(run_dir, "curves.csv"), rows)
    _w(os.path.join(run_dir, "summary.csv"), summ)
    _w(os.path.join(run_dir, "beam_law.csv"), beam_law(summ))
    plots(run_dir, summ)
    finish_meta(run_dir, wall_s=time.time() - t0, cpu_s=time.process_time() - tc)
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
