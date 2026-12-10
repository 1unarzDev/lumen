"""Regime map: where in clarity x darkness x distance do lumen's mechanisms matter? (SYSTEM.md §4 method item 1)

    python -m lumen.run.regime --domain rov --seeds 0:32 --t 1200 --tag pw1 --tuned
    python -m lumen.run.regime --domain asv --seeds 0:32 --t 600 --tag pw1 --tuned --streams 2
    python -m lumen.run.regime --plot results/regime_rov_pw1_seeds.csv        # figures only, from a finished run

Grid (defaults; override with --axes 'c530=0.4,1.5;ambient_lux=0.001,0.1'):
  ROV  c530 {0.15, 0.4, 0.8, 1.5, 2.2} /m  x  ambient_lux {1e-3, 0.1} (surface lux; ROV works at 8-16 m)
  ASV  vis_m {20000, 1000, 200, 50} m      x  ambient_lux {1e-3, 0.1, 3 (lit harbour: lit=True)}
Every key is passed to gen.make_world as an override. gen.make_world has no target-distance / site-scale override
(2026-12-06); any future world override (e.g. site_scale) can be added as an axis without code changes.
Methods: lumen, hernandez, stack and lumen ablations (light off = fixed_level 3; gaze = heading = gaze_free False;
myopic = depth2 False + seg_max_s 8). One runner per method, compiled once and reused across cells and chunks: world
overrides change array values, never shapes (checked: same treedef/shapes/dtypes across cells, else it stops).
Paired: every method sees the same worlds and random keys per (cell, seed, stream). Output:
  results/regime_<domain>_<tag>_seeds.csv  per (method, cell, seed, stream) metrics
  results/regime_<domain>_<tag>.csv        per (cell, contrast, metric): mean paired difference, bootstrap 95 % CI, n
  results/fig/regime_<domain>_<tag>_<metric>.pdf/.png   heat maps: lumen - hernandez, full - each ablation (loss)
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from ..belief import model as M
from ..belief.pmb import BeliefCfg
from ..metrics import mapq as MQ
from ..world import gen
from . import batch as B
from . import compare as CP
from .runner import make_runner

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

AXES = {
    "rov": {"c530": [0.15, 0.4, 0.8, 1.5, 2.2], "ambient_lux": [1e-3, 0.1]},
    "asv": {"vis_m": [20000.0, 1000.0, 200.0, 50.0], "ambient_lux": [1e-3, 0.1, 3.0]},
}
# extra overrides implied by an axis value (ASV: 3 lx is the lit-harbour night; darker values force an unlit night,
# otherwise gen draws a lit harbour with P 0.5 and the darkness axis would be mixed)
IMPLIED = {"asv": lambda cell: {"lit": cell.get("ambient_lux", 0.0) >= 0.3} if "ambient_lux" in cell else {}}

# method name -> (base method, knob overrides on top of the base's (tuned) knobs)
VARIANTS = {
    "lumen": ("lumen", {}),
    "hernandez": ("hernandez", {}),
    "stack": ("stack", {}),
    "frontier": ("frontier", {}),
    "lawn": ("lawn", {}),
    "lumen-lampfull": ("lumen", {"fixed_level": 3}),
    "lumen-gazehead": ("lumen", {"gaze_free": False}),
    "lumen-myopic": ("lumen", {"depth2": False, "seg_max_s": 8.0}),
}
DEFAULT_METHODS = ("lumen", "hernandez", "stack", "lumen-lampfull", "lumen-gazehead", "lumen-myopic")
# contrasts: (name, a, b) -> paired difference a - b (positive = lumen better / the mechanism earns that much)
CONTRASTS = (("lumen-hernandez", "lumen", "hernandez"), ("lumen-stack", "lumen", "stack"),
             ("light control", "lumen", "lumen-lampfull"), ("gaze", "lumen", "lumen-gazehead"),
             ("lookahead", "lumen", "lumen-myopic"))
METRICS = ("auc", "auc_e", "auc_any", "IDF1", "HOTA", "energy_wh", "map_cov")


def parse_axes(s, domain):
    if not s:
        return dict(AXES[domain])
    out = {}
    for part in s.split(";"):
        k, v = part.split("=")
        out[k.strip()] = [float(x) for x in v.split(",")]
    return out


def cells_of(axes):
    keys = list(axes)
    return [dict(zip(keys, vals)) for vals in itertools.product(*[axes[k] for k in keys])]


def bootstrap_ci(d, n_boot=4000, alpha=0.05, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan, np.nan, np.nan
    if d.size == 1:
        return float(d[0]), np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, d.size, (n_boot, d.size))].mean(1)
    return float(d.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def stream_offset(stream):
    """Key stream -> key offset: keys = seed + 1000 x (stream + 1), so streams 0 / 1 are the plan's key streams
    (seed + 1000, seed + 2000; BENCHMARKS "Final evaluation") and pair with compare runs at --key_offset 1000 / 2000.
    Before 2026-12-07 stream 1 was seed + 101000 (dev regime CSVs with stream 1 used that)."""
    return 1000 * (int(stream) + 1)


def _sig(worlds):
    return [(a.shape, a.dtype) for a in jax.tree.leaves(worlds)], jax.tree.structure(worlds)


def run(domain, seeds, t_max, methods, tag, axes, tuned=True, streams=1, chunk=16, robot_kw=None, plots=True, tuned_tag=""):
    from . import suites
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    suite = suites.real_suite(domain)
    robot = suites.real_robot(domain, **(robot_kw or {}))
    bc = BeliefCfg()
    tuned_knobs = CP.load_tuned(domain, tuned_tag) if tuned else {}
    cells = cells_of(axes)
    out_seeds = os.path.join(ROOT, "results", f"regime_{domain}_{tag}_seeds.csv")
    os.makedirs(os.path.dirname(out_seeds), exist_ok=True)
    if os.path.exists(out_seeds) and tag.startswith("paper"):
        raise SystemExit(f"{out_seeds} exists: a paper regime run never overwrites (use a new tag)")
    rows = []
    sig0 = None
    for mname in methods:
        base, extra = VARIANTS[mname]
        knobs = {**tuned_knobs.get(base, {}), **extra}
        bcm = CP.belief_cfg(bc, domain, knobs)          # the method's reporting rule, as compare.run
        pol, params, pinit = CP.method(base, domain, suite, bcm, cfg, robot, t_max)
        params = CP.apply_knobs(params, knobs)
        ec = CP.episode_cfg(base, domain, t_max, knobs)
        f = make_runner(cfg, bcm, ec, suite, pol, params, pinit)        # compiled once, reused for every cell
        print(f"{mname}: knobs {knobs} alt_auto {ec.alt_auto}", flush=True)
        t0 = time.time()
        for ci, cell in enumerate(cells):
            ov = {**cell, **IMPLIED.get(domain, lambda c: {})(cell)}
            for stream in range(streams):
                for c0 in range(0, len(seeds), chunk):
                    sd = seeds[c0:c0 + chunk]
                    worlds = gen.stack([gen.make_world(cfg, s, t_max=t_max, **ov) for s in sd])
                    sig = _sig(worlds)
                    if sig0 is None:
                        sig0 = sig
                    elif sig != sig0:
                        raise RuntimeError(f"world override {ov} changed array shapes: runner would recompile")
                    ko = stream_offset(stream)
                    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(sd) + ko)
                    b, _, trs = f(worlds, robot, keys)
                    occ_b = np.asarray(b.occ)
                    for e, s in enumerate(sd):
                        tr = jax.tree.map(lambda a: a[e], trs)
                        sc = B.score(tr, B.D0[domain], domain)
                        sc.update(MQ.map_quality(occ_b[e], np.asarray(worlds.geom.occ[e]), np.asarray(worlds.home[e]), cfg.h))
                        rows.append(dict(method=mname, domain=domain, cell=ci, **{k: cell[k] for k in cell},
                                         seed=s, stream=stream, key_offset=ko, **{k: sc[k] for k in METRICS if k in sc},
                                         **M.model_env()))
            sub = [r for r in rows if r["method"] == mname and r["cell"] == ci]
            print(f"  cell {ci} {cell}: auc {np.mean([r['auc'] for r in sub]):.4f} ({time.time() - t0:.0f}s)", flush=True)
        _write(out_seeds, rows)          # after every method: a stopped run keeps what finished
    summ = summarize(rows, axes, domain, tag)
    if plots:
        plot(rows, axes, domain, tag)
    return rows, summ


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def paired(rows, a, b, cell_vals, metric):
    """Paired differences a - b over (seed, stream) in one cell."""
    def idx(m):
        return {(r["seed"], r["stream"]): r[metric] for r in rows if r["method"] == m and
                all(np.isclose(float(r[k]), v) for k, v in cell_vals.items())}
    ia, ib = idx(a), idx(b)
    common = sorted(set(ia) & set(ib))
    return np.array([ia[k] - ib[k] for k in common], float)


def summarize(rows, axes, domain, tag, metrics=("auc", "auc_e", "IDF1", "energy_wh")):
    methods = set(r["method"] for r in rows)
    out = []
    for cell in cells_of(axes):
        for name, a, b in CONTRASTS:
            if a not in methods or b not in methods:
                continue
            for metric in metrics:
                d = paired(rows, a, b, cell, metric)
                m, lo, hi = bootstrap_ci(d)
                ma = np.mean([r[metric] for r in rows if r["method"] == a and all(np.isclose(float(r[k]), v) for k, v in cell.items())])
                out.append(dict(domain=domain, **cell, contrast=name, a=a, b=b, metric=metric, mean_a=float(ma),
                                diff=m, ci_lo=lo, ci_hi=hi, n=int(d.size),
                                sig=bool(np.isfinite(lo) and (lo > 0 or hi < 0))))
    path = os.path.join(ROOT, "results", f"regime_{domain}_{tag}.csv")
    if out:
        _write(path, out)
        print(f"wrote {path}")
        for r in out:
            if r["metric"] == "auc":
                print(f"  {json.dumps({k: r[k] for k in axes})} {r['contrast']:16s} {r['diff']:+.4f} "
                      f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] n {r['n']}" + (" *" if r["sig"] else ""))
    return out


def plot(rows, axes, domain, tag, metric="auc"):
    """Heat maps of the paired mean difference per contrast over the first two axes (further axes: one figure each
    value). Cells whose 95 % CI excludes 0 are marked with a dot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(axes)
    kx, ky = keys[0], keys[1] if len(keys) > 1 else None
    rest = [k for k in keys[2:]]
    methods = set(r["method"] for r in rows)
    cons = [c for c in CONTRASTS if c[1] in methods and c[2] in methods]
    if not cons:
        return
    os.makedirs(os.path.join(ROOT, "results", "fig"), exist_ok=True)
    for rv in itertools.product(*[axes[k] for k in rest]) if rest else [()]:
        fixed = dict(zip(rest, rv))
        xs, ys = axes[kx], axes[ky] if ky else [None]
        D = np.full((len(cons), len(ys), len(xs)), np.nan)
        SIG = np.zeros_like(D, bool)
        for ci, (_, a, b) in enumerate(cons):
            for iy, yv in enumerate(ys):
                for ix, xv in enumerate(xs):
                    cell = {kx: xv, **({ky: yv} if ky else {}), **fixed}
                    m, lo, hi = bootstrap_ci(paired(rows, a, b, cell, metric))
                    D[ci, iy, ix] = m
                    SIG[ci, iy, ix] = np.isfinite(lo) and (lo > 0 or hi < 0)
        vmax = np.nanmax(np.abs(D)) if np.isfinite(D).any() else 1.0
        vmax = vmax if vmax > 0 else 1.0
        fig, axs = plt.subplots(1, len(cons), figsize=(3.0 * len(cons) + 1.0, 2.8), squeeze=False, constrained_layout=True)
        for ci, (name, a, b) in enumerate(cons):
            ax = axs[0, ci]
            im = ax.imshow(D[ci], cmap="RdBu", vmin=-vmax, vmax=vmax, origin="lower", aspect="auto")
            for iy in range(len(ys)):
                for ix in range(len(xs)):
                    v = D[ci, iy, ix]
                    if np.isfinite(v):
                        ax.text(ix, iy, f"{v:+.3f}" + ("•" if SIG[ci, iy, ix] else ""), ha="center", va="center",
                                fontsize=7, color="white" if abs(v) > 0.6 * vmax else "black")
            ax.set_xticks(range(len(xs)), [f"{v:g}" for v in xs], fontsize=7)
            ax.set_yticks(range(len(ys)), [f"{v:g}" if v is not None else "" for v in ys], fontsize=7)
            ax.set_xlabel(kx, fontsize=8)
            if ci == 0 and ky:
                ax.set_ylabel(ky, fontsize=8)
            ax.set_title(f"{name}\n{a} − {b}", fontsize=8)
        fig.colorbar(im, ax=axs[0, -1], shrink=0.8, label=f"Δ {metric}")
        sfx = "".join(f"_{k}{v:g}" for k, v in fixed.items())
        base = os.path.join(ROOT, "results", "fig", f"regime_{domain}_{tag}_{metric}{sfx}")
        fig.suptitle(f"{domain.upper()} regime map ({metric}; • = 95 % CI excludes 0)", fontsize=9)
        fig.savefig(base + ".pdf")
        fig.savefig(base + ".png", dpi=150)
        plt.close(fig)
        print("figure", base + ".pdf/.png")


def load_rows(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            for k, v in r.items():
                if k not in ("method", "domain"):
                    try:
                        r[k] = float(v)
                    except ValueError:
                        pass
            rows.append(r)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="rov")
    ap.add_argument("--seeds", default="0:8")
    ap.add_argument("--fresh", action="store_true", help="fresh-window run (seed guard: lumen/run/seedguard.py)")
    ap.add_argument("--t", type=float, default=None, help="mission seconds (default ROV 1200, ASV 300 = the tuning horizon)")
    ap.add_argument("--tuned_tag", default="", help="read results/tuned_<domain>_<tag>.json (the method-tag re-tune)")
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--axes", default="", help="'key=v1,v2;key2=...' world overrides (default: the regime grid)")
    ap.add_argument("--untuned", action="store_true", help="default knobs instead of results/tuned_<domain>.json")
    ap.add_argument("--streams", type=int, default=1, help="random streams per seed (keys = seed + 1000 x (stream + 1))")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--robot", default="", help="JSON robot overrides")
    ap.add_argument("--plot", default="", help="only re-plot/re-summarize from a *_seeds.csv")
    a = ap.parse_args()
    if a.plot:
        rows = load_rows(a.plot)
        dom = rows[0]["domain"]
        fixed = {"method", "domain", "cell", "seed", "stream", "key_offset", "model_old", "model_env", *METRICS}
        ax_keys = [k for k in rows[0] if k not in fixed]
        axes = {k: sorted(set(float(r[k]) for r in rows)) for k in ax_keys}
        tg = os.path.basename(a.plot)[len(f"regime_{dom}_"):-len("_seeds.csv")]
        summarize(rows, axes, dom, tg)
        plot(rows, axes, dom, tg)
    else:
        s0, s1 = map(int, a.seeds.split(":"))
        __import__("lumen.run.seedguard", fromlist=["x"]).check(range(s0, s1), "single", a.fresh)
        if a.fresh:     # fresh runs: the method-tag re-tune only (tag "" reads the stale results/tuned_<d>.json)
            if a.untuned:
                raise SystemExit("--fresh runs use the tuned knobs (drop --untuned)")
            CP.require_tuned(a.domain, a.tuned_tag, sorted({VARIANTS[m][0] for m in a.methods.split(",")}), True)
        t = a.t if a.t is not None else (1200.0 if a.domain == "rov" else 300.0)
        run(a.domain, list(range(s0, s1)), t, a.methods.split(","), a.tag, parse_axes(a.axes, a.domain),
            tuned=not a.untuned, streams=a.streams, chunk=a.chunk, robot_kw=json.loads(a.robot) if a.robot else None, tuned_tag=a.tuned_tag)
