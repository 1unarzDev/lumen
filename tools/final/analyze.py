"""The committed analysis of the fresh-seed evaluation (DATA_LOOP §3.6): one script, run on one results directory.

    python tools/final/analyze.py RESULTS_DIR [--dev] [--plan plan.json] [--traces DIR ...] [--boot 10000] [--jobs 2]

Reads (recursively under RESULTS_DIR; every input is optional, a missing one is reported, never fatal):
  per-run CSVs of lumen.run.compare  (method, domain, seed[, key_offset], auc, auc_e, HOTA, IDF1, GOSPA, energy_wh ...)
      the key stream is the key_offset column, else `_k<offset>` in the file name, else "k_default"
  stress_*.csv  (lumen.run.stress: family column)       team_*.csv     (lumen.run.team_compare: roster, mode, chan)
  ablate_*.csv  (lumen.run.ablate: variant column)      regime_*_seeds.csv (lumen.run.regime: cell, stream)
  traces *.npz  (lumen.run.compare: <tag>_<domain>_<method>_c<chunk>.npz) under RESULTS_DIR/tr, RESULTS_DIR and --traces
Writes into RESULTS_DIR: analysis.json (every number with its source files), tables.md, fig_*.csv, missing_rows.csv.

Rules (measurement plan, docs/BENCHMARKS.md §Final evaluation; DATA_LOOP §2):
  - paired on (seed, key stream); differences are signed so that positive = lumen better (lower-is-better metrics,
    GOSPA* and energy_wh, are reported as arm - lumen);
  - 95 % CI: seed-level bootstrap, --boot resamples (default 10,000), both streams of a seed resampled together; the
    point estimate is the mean over seeds of the per-seed mean over streams; wins = seeds whose per-seed mean diff > 0;
  - a planned (seed, stream) row that is missing or has a non-finite metric counts as a failure and takes the arm's
    worst observed value on that metric (DATA_LOOP §2.6); the complete-case estimate is reported beside it;
  - without --dev the planned grid is PLAN (or --plan JSON); with --dev it is the union of the (seed, stream) pairs
    seen in that domain, and the arms seen.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# fresh-window measurement plan (seedguard blocks; DATA_BRIEF §1); --plan JSON overrides any key
PLAN = {
    "single": {"asv": {"seeds": [5000, 5128], "streams": [1000, 2000]},
               "rov": {"seeds": [5000, 5160], "streams": [1000, 2000]}},
    "arms": ["lumen", "hernandez", "stack", "frontier", "lawn"],
    "regime": {},          # {domain: {"seeds": [a, b], "streams": [0, 1], "methods": [...]}}; empty: seen seeds
    "stress": {"asv": {"seeds": [6000, 6016]}, "rov": {"seeds": [6000, 6016]}},   # 16 per family (family offsets inside stress.py)
    "team": {"seeds": [7000, 7096]},
}
LADDER = ["lawn", "frontier", "stack", "hernandez", "lumen"]
METRICS = ["auc", "auc_e", "HOTA", "IDF1", "GOSPA", "gospa_ms", "gospa_end", "gospa_blind", "gospa_ms_blind",
           "auc_any_blind", "energy_wh", "map_cov", "q_end"]
LOWER = {"GOSPA", "gospa_ms", "gospa_end", "gospa_blind", "gospa_ms_blind", "energy_wh", "E"}
E_BUDGET = {"asv": 20.0, "rov": 30.0}    # = lumen.run.batch.E_BUDGET (Wh; auc_e's energy axis); 0.5x and 2x also reported
E_SCALES = (0.5, 1.0, 2.0)
D0 = {"asv": 3.0, "rov": 1.5}            # = lumen.run.batch.D0 (HOTA / GOSPA scale, m)
REGIME_AXES = {"rov": {"c530": [0.15, 0.4, 0.8, 1.5, 2.2], "ambient_lux": [1e-3, 0.1]},
               "asv": {"vis_m": [20000.0, 1000.0, 200.0, 50.0], "ambient_lux": [1e-3, 0.1, 3.0]}}   # = regime.AXES
ABL_FULL = {"asv": "cam+lamp+lidar", "rov": "cam+lamps+sonar"}
SPECIAL = ("stress_", "team_", "ablate_", "regime_", "tune_", "predcheck_", "cuetrace_")
BOOT = 10000

# --------------------------------------------------------------------------------------------------- helpers


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def rel(p, base):
    return os.path.relpath(p, base)


def read_csv(path):
    try:
        with open(path, newline="") as fh:
            return list(csv.DictReader(fh))
    except Exception as e:                                    # unreadable file: report, never crash
        print(f"  WARNING cannot read {path}: {e}")
        return []


def boot_mean(per_seed, nb, rng):
    """per_seed: [n] per-seed values. Returns (mean, lo, hi) over seeds, seed-level bootstrap."""
    v = np.asarray(per_seed, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return math.nan, math.nan, math.nan
    if v.size == 1:
        return float(v[0]), math.nan, math.nan
    ms = np.empty(nb)
    step = max(1, 2_000_000 // v.size)
    for i in range(0, nb, step):
        k = min(step, nb - i)
        ms[i:i + k] = v[rng.integers(0, v.size, (k, v.size))].mean(1)
    return float(v.mean()), float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))


def jclean(o):
    if isinstance(o, dict):
        return {str(k): jclean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jclean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def fmt(m, lo=math.nan, hi=math.nan, nd=3):
    if not np.isfinite(m):
        return "—"
    s = f"{m:+.{nd}f}" if np.isfinite(lo) or np.isfinite(hi) else f"{m:.{nd}f}"
    if np.isfinite(lo) and np.isfinite(hi):
        s += f" [{lo:+.{nd}f}, {hi:+.{nd}f}]"
    return s


def fmt_mean(m, lo, hi, nd=3):
    if not np.isfinite(m):
        return "—"
    return f"{m:.{nd}f}" + (f" [{lo:.{nd}f}, {hi:.{nd}f}]" if np.isfinite(lo) else "")


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) and np.isfinite(v) else ("" if isinstance(v, float) else v))
                        for k, v in r.items()})


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# --------------------------------------------------------------------------------------------------- loading


def stream_of(row, path):
    ko = row.get("key_offset", "")
    if ko not in ("", None):
        try:
            return f"k{int(float(ko))}"
        except ValueError:
            pass
    m = re.search(r"_k(\d+)(?:_|\.|$)", os.path.basename(path))
    return f"k{m.group(1)}" if m else "k_default"


def load_compare(base):
    """-> {(domain, method, seed, stream): (row dict, path)}, duplicates, files."""
    data, dups, files = {}, [], []
    for p in sorted(glob.glob(os.path.join(base, "**", "*.csv"), recursive=True)):
        bn = os.path.basename(p)
        if bn.startswith(SPECIAL) or bn.startswith("fig_") or bn == "missing_rows.csv":
            continue
        rows = read_csv(p)
        if not rows or not {"method", "domain", "seed", "auc"} <= set(rows[0]):
            continue
        files.append(p)
        for r in rows:
            try:
                k = (r["domain"], r["method"], int(float(r["seed"])), stream_of(r, p))
            except ValueError:
                continue
            if k in data:
                dups.append((k, rel(p, base), rel(data[k][1], base)))
                continue
            data[k] = (r, p)
    return data, dups, files


def planned_grid(data, domain, arms_seen, plan, dev):
    if dev or domain not in plan["single"]:
        seeds = sorted({k[2] for k in data if k[0] == domain})
        streams = sorted({k[3] for k in data if k[0] == domain})
        arms = arms_seen
    else:
        s0, s1 = plan["single"][domain]["seeds"]
        seeds = list(range(s0, s1))
        streams = [f"k{s}" for s in plan["single"][domain]["streams"]]
        arms = list(dict.fromkeys(plan["arms"] + arms_seen))
    return seeds, streams, arms


def matrix(data, domain, arm, metric, seeds, streams):
    """[n_seeds, n_streams] metric (NaN = missing or non-finite) and the source files used."""
    M = np.full((len(seeds), len(streams)), np.nan)
    src = set()
    si = {s: i for i, s in enumerate(seeds)}
    ki = {k: j for j, k in enumerate(streams)}
    for (d, m, s, k), (r, p) in data.items():
        if d == domain and m == arm and s in si and k in ki and metric in r:
            M[si[s], ki[k]] = fnum(r[metric])
            src.add(p)
    return M, src


def impute_worst(M, metric):
    ok = np.isfinite(M)
    if not ok.any():
        return M, 0
    worst = np.nanmax(M) if metric in LOWER else np.nanmin(M)
    out = np.where(ok, M, worst)
    return out, int((~ok).sum())


def paired(Ml, Ma, metric, nb, rng):
    """lumen matrix, arm matrix (same grid) -> dict with imputed and complete-case estimates (positive = lumen better)."""
    sign = -1.0 if metric in LOWER else 1.0
    Li, nl = impute_worst(Ml, metric)
    Ai, na = impute_worst(Ma, metric)
    D = sign * (Li - Ai)
    per_seed = np.nanmean(D, 1) if D.size else np.array([])
    m, lo, hi = boot_mean(per_seed, nb, rng)
    fin = per_seed[np.isfinite(per_seed)]
    Dc = sign * (Ml - Ma)
    okc = np.isfinite(Dc)
    ps_c = np.array([Dc[i][okc[i]].mean() for i in range(Dc.shape[0]) if okc[i].any()])
    mc, loc, hic = boot_mean(ps_c, nb, rng)
    return dict(diff=m, lo=lo, hi=hi, n_seeds=int(fin.size), wins=int((fin > 0).sum()), ties=int((fin == 0).sum()),
                losses=int((fin < 0).sum()), imputed_lumen=nl, imputed_arm=na,
                diff_cc=mc, lo_cc=loc, hi_cc=hic, n_seeds_cc=int(ps_c.size))


# --------------------------------------------------------------------------------------------------- traces

TR_RE = re.compile(r"^(?P<tag>.+)_(?P<domain>asv|rov)_(?P<method>[A-Za-z0-9\-]+)_c(?P<c0>\d+)\.npz$")


def find_traces(base, extra):
    dirs = [os.path.join(base, "tr"), base] + list(extra or [])
    seen, out = set(), []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "**", "*.npz"), recursive=True)):
            rp = os.path.realpath(p)
            if rp in seen or os.path.basename(p).startswith("team_") or p.endswith("_curves.npz"):
                continue
            m = TR_RE.match(os.path.basename(p))
            if m:
                seen.add(rp)
                out.append((p, m.groupdict()))
    return out


def _assign(gp, pp, d0):
    """location-only Hungarian, gated at d0: list of (gt index, pr index)."""
    from scipy.optimize import linear_sum_assignment
    if len(gp) == 0 or len(pp) == 0:
        return []
    d = np.linalg.norm(gp[:, None, :] - pp[None, :, :], axis=-1)
    r, c = linear_sum_assignment(np.minimum(d, 1e3))
    return [(i, j) for i, j in zip(r, c) if d[i, j] < d0]


def trace_episode_stats(args):
    """One trace file -> per-episode felt-unit stats (pure numpy + scipy; run in a pool)."""
    path, info = args
    sys.path.insert(0, ROOT)
    from lumen.metrics.hota import snapshot
    d0 = D0[info["domain"]]
    m = re.search(r"_k(\d+)(?:_|$)", info["tag"])
    stream = f"k{m.group(1)}" if m else "k_default"
    try:
        z = np.load(path)
        if "key_offset" in z.files:
            stream = f"k{int(z['key_offset'])}"
        need = ("seeds", "t", "energy", "pr_rep", "pr_pos", "pr_cls", "pr_id", "gt_alive", "gt_pos", "gt_cls", "gt_id")
        Z = {k: z[k] for k in need}
    except Exception as e:
        return [dict(error=f"{path}: {e}")]
    out = []
    for e, seed in enumerate(Z["seeds"]):
        t = Z["t"][e]
        T = t.shape[0]
        q = np.zeros(T)
        tracks = {}           # pid -> [t_first, matched_first, correct_first, t_correct]
        for k in range(T):
            ga, pr = Z["gt_alive"][e, k], Z["pr_rep"][e, k]
            gp, gc = Z["gt_pos"][e, k][ga].astype(float), Z["gt_cls"][e, k][ga]
            pp, pc, pi = Z["pr_pos"][e, k][pr].astype(float), Z["pr_cls"][e, k][pr], Z["pr_id"][e, k][pr]
            q[k] = snapshot(gp, gc, pp, pc, d0)[0]
            if len(pp) == 0:
                continue
            match = dict((j, i) for i, j in _assign(gp, pp, d0))
            for j, pid in enumerate(pi):
                pid = int(pid)
                ok = j in match and bool(np.all(pc[j] == gc[match[j]]))
                if pid not in tracks:
                    tracks[pid] = [float(t[k]), j in match, ok, float(t[k]) if ok else math.nan]
                elif ok and not np.isfinite(tracks[pid][3]):
                    tracks[pid][3] = float(t[k])
        # mission end: reported tracks whose class matches the matched truth
        ga, pr = Z["gt_alive"][e, -1], Z["pr_rep"][e, -1]
        gp, gc = Z["gt_pos"][e, -1][ga].astype(float), Z["gt_cls"][e, -1][ga]
        pp, pc = Z["pr_pos"][e, -1][pr].astype(float), Z["pr_cls"][e, -1][pr]
        mt = _assign(gp, pp, d0)
        n_ok = sum(bool(np.all(pc[j] == gc[i])) for i, j in mt)
        tm = [v for v in tracks.values() if v[1]]          # tracks matched to a truth at first report
        wrong = [v for v in tm if not v[2]]
        res = [v for v in wrong if np.isfinite(v[3])]
        Em = np.maximum.accumulate(Z["energy"][e].astype(np.float64))
        aue = {}
        for f in E_SCALES:       # batch.score's auc_e on f x E_BUDGET (final picture held after the mission's energy)
            eb = np.linspace(0.0, f * E_BUDGET[info["domain"]], 201)
            aue[f"auc_e_x{f:g}"] = float(np.interp(eb, Em, q, left=0.0, right=q[-1]).mean())
        out.append(dict(**aue, domain=info["domain"], method=info["method"], seed=int(seed), stream=stream, file=path,
                        t=t.astype(float), q=q, n_gt_end=int(ga.sum()), n_found_end=len(mt), n_correct_end=int(n_ok),
                        n_tracks_first_matched=len(tm), n_first_wrong=len(wrong), n_wrong_resolved=len(res),
                        resolve_s=[v[3] - v[0] for v in res],
                        ttcc_s=[v[3] - v[0] for v in tm if np.isfinite(v[3])]))
    return out


def first_reach(t, q, level):
    idx = np.nonzero(q >= level - 1e-12)[0]
    return float(t[idx[0]]) if idx.size else math.nan


def sustained_reach(t, q, level):
    """first time after which q stays >= level to the end (NaN if the end is below)."""
    below = np.nonzero(q < level - 1e-12)[0]
    if below.size == 0:
        return float(t[0])
    return float(t[below[-1] + 1]) if below[-1] + 1 < len(t) else math.nan


def reach_stats(E, dom, who, ref, both, nb, rng):
    """How long before the mission end `who` reaches `ref`'s end-of-mission snapshot HOTA. (a) seed-averaged curves,
    first touch and sustained (stays at or above it to the end), CI over 2000 seed resamples; (b) per (seed, stream)
    pair: median minutes before the end and before `ref` itself first reaches its end value."""
    T = min(min(len(E[(dom, who, s, k)]["t"]), len(E[(dom, ref, s, k)]["t"])) for s, k in both)
    t = E[(dom, who, *both[0])]["t"][:T]
    seeds_b = sorted({s for s, _ in both})
    QW = np.array([np.mean([E[(dom, who, s, k)]["q"][:T] for s2, k in both if s2 == s], 0) for s in seeds_b])
    QR = np.array([np.mean([E[(dom, ref, s, k)]["q"][:T] for s2, k in both if s2 == s], 0) for s in seeds_b])

    def early(idx):
        qw, qr = QW[idx].mean(0), QR[idx].mean(0)
        tl, ts = first_reach(t, qw, qr[-1]), sustained_reach(t, qw, qr[-1])
        return ((t[-1] - tl) / 60.0 if np.isfinite(tl) else math.nan,
                (t[-1] - ts) / 60.0 if np.isfinite(ts) else math.nan, tl)
    m0, ms0, tl0 = early(np.arange(len(seeds_b)))
    bs = []
    if len(seeds_b) > 1:
        for _ in range(min(nb, 2000)):          # curves: 2000 resamples (documented)
            bs.append(early(rng.integers(0, len(seeds_b), len(seeds_b)))[:2])
    bs = np.asarray(bs, float).reshape(-1, 2)
    qq = lambda x: (float(np.nanquantile(x, 0.025)), float(np.nanquantile(x, 0.975))) if np.isfinite(x).any() \
        else (math.nan, math.nan)
    (lo, hi), (slo, shi) = qq(bs[:, 0]), qq(bs[:, 1])
    pe, pb, nev, zero = [], [], 0, 0
    for s, k in both:
        qw, qr = E[(dom, who, s, k)]["q"][:T], E[(dom, ref, s, k)]["q"][:T]
        if qr[-1] <= 0:
            zero += 1
            continue
        tl = first_reach(t, qw, qr[-1])
        if not np.isfinite(tl):
            nev += 1
            continue
        pe.append((t[-1] - tl) / 60.0)
        pb.append((first_reach(t, qr, qr[-1]) - tl) / 60.0)
    return dict(who=who, ref=ref, seeds=len(seeds_b), pairs=len(both), mission_min=float(t[-1] / 60),
                min_earlier_meancurve=m0, lo=lo, hi=hi, boot_never=int(np.isnan(bs[:, 0]).sum()),
                min_earlier_sustained=ms0, sus_lo=slo, sus_hi=shi, boot_never_sustained=int(np.isnan(bs[:, 1]).sum()),
                t_reach_s=tl0, ref_end_q=float(QR.mean(0)[-1]), who_end_q=float(QW.mean(0)[-1]),
                pairs_reached=len(pe), pairs_never=nev, pairs_ref_zero=zero,
                min_before_end_median=float(np.median(pe)) if pe else math.nan,
                min_before_ref_median=float(np.median(pb)) if pb else math.nan)


# --------------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("--dev", action="store_true", help="dev outputs: planned grid = seen (seed, stream) pairs and arms")
    ap.add_argument("--plan", default="", help="with --dev only: JSON overriding PLAN keys; the grid then comes from the plan")
    ap.add_argument("--traces", nargs="*", default=[], help="extra trace directories")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--jobs", type=int, default=2, help="processes for trace scoring (<= 2 on the shared box)")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    a = ap.parse_args()
    base = os.path.abspath(a.results_dir)
    if not os.path.isdir(base):
        print(f"no such directory {base}")
        return 1
    plan = json.loads(json.dumps(PLAN))
    if a.plan and not a.dev:
        print("ERROR: --plan is only allowed with --dev; the fresh-seed plan is PLAN in this committed script")
        return 2
    if a.plan:
        plan.update(json.load(open(a.plan)))
    rng = np.random.default_rng(a.seed)
    nb = a.boot
    A = dict(results_dir=base, dev=a.dev, boot=nb, plan=plan, inputs={}, missing_inputs=[])
    md = [f"# Analysis of `{os.path.basename(base)}`", "",
          f"tools/final/analyze.py{' --dev' if a.dev else ''}; 95 % CI = seed-level bootstrap ({nb} resamples, streams "
          "kept together); positive differences = lumen better (GOSPA and energy reported as arm − lumen); missing "
          "or non-finite planned rows take the arm's worst observed value (complete-case in fig_paired.csv).", ""]

    # ---------------- single-robot comparison
    trace_index = []          # (path, info + seeds + stream) for the illustrative-episode file lookup
    for p_, info_ in find_traces(base, a.traces):
        try:
            z_ = np.load(p_)
            m_ = re.search(r"_k(\d+)(?:_|$)", info_["tag"])
            st_ = f"k{int(z_['key_offset'])}" if "key_offset" in z_.files else (f"k{m_.group(1)}" if m_ else "k_default")
            trace_index.append((p_, dict(info_, seeds=set(int(x) for x in z_["seeds"]), stream=st_)))
        except Exception:
            pass
    data, dups, files = load_compare(base)
    A["inputs"]["compare"] = [rel(p, base) for p in files]
    if dups:
        print(f"ERROR: {len(dups)} duplicate (domain, method, seed, stream) rows; resolve them (superseded rows go "
              "outside RESULTS_DIR) and rerun:")
        for k, f, g in dups[:20]:
            print(f"  {k} in {f} and {g}")
        return 2
    if not data:
        A["missing_inputs"].append("compare CSVs")
        print("MISSING: no compare CSVs (method, domain, seed, auc)")
    domains = sorted({k[0] for k in data})
    paired_rows, ladder_rows, home_rows, fail_rows, miss_rows = [], [], [], [], []
    A["paired"], A["ladder"], A["home"], A["failures"] = {}, {}, {}, {}
    grids = {}
    for dom in domains:
        arms_seen = sorted({k[1] for k in data if k[0] == dom}, key=lambda m: (m != "lumen", m))
        seeds, streams, arms = planned_grid(data, dom, arms_seen, plan, a.dev and not a.plan)   # --dev --plan: test a plan on dev rows
        grids[dom] = (seeds, streams, arms)
        print(f"[{dom}] planned grid: {len(seeds)} seeds x {len(streams)} streams {streams}; arms {arms}")
        # failures / NaN / missing
        A["failures"][dom] = {}
        for arm in arms:
            M, src = matrix(data, dom, arm, "auc", seeds, streams)
            present = {(k[2], k[3]) for k in data if k[0] == dom and k[1] == arm}
            planned = {(s, k) for s in seeds for k in streams}
            missing = sorted(planned - present)
            nan = {}
            for met in ("auc", "auc_e", "HOTA", "IDF1", "GOSPA", "energy_wh"):
                Mm, _ = matrix(data, dom, arm, met, seeds, streams)
                pres_mask = np.array([[(s, k) in present for k in streams] for s in seeds], bool)
                nan[met] = int((~np.isfinite(Mm) & pres_mask).sum())
            extra = sorted(present - planned)
            fr = dict(domain=dom, arm=arm, planned=len(planned), present=len(present & planned), missing=len(missing),
                      nan_auc=nan["auc"], nan_any=max(nan.values()), outside_plan=len(extra))
            fail_rows.append(fr)
            A["failures"][dom][arm] = dict(fr, nan=nan, source=sorted(rel(p, base) for p in src))
            for s, k in missing:
                miss_rows.append(dict(kind="single", domain=dom, arm=arm, seed=s, stream=k))
            if missing:
                ex = ", ".join(f"{s}/{k}" for s, k in missing[:6])
                print(f"  MISSING [{dom}] {arm}: {len(missing)} of {len(planned)} planned rows (e.g. {ex})")
        # paired differences lumen - arm
        if "lumen" not in arms_seen:
            print(f"  [{dom}] no lumen rows: paired differences skipped")
        else:
            A["paired"][dom] = {}
            sset = set(seeds)
            for arm in [x for x in arms if x != "lumen"]:
                A["paired"][dom][arm] = {}
                not_run = not any(k[0] == dom and k[1] == arm and k[2] in sset for k in data)
                if not_run:
                    print(f"  FAILED ARM [{dom}] {arm}: zero planned rows; scored as all worst-score failures")
                for met in METRICS:
                    Ml, sl = matrix(data, dom, "lumen", met, seeds, streams)
                    Ma, sa = matrix(data, dom, arm, met, seeds, streams)
                    if not np.isfinite(Ml).any():
                        continue
                    if not np.isfinite(Ma).any():
                        if not not_run:
                            continue           # metric not written by this arm's runner (e.g. older CSV columns)
                        # an arm with no rows: every planned row is a failure at the worst value any arm of this
                        # domain reached on this metric (DATA_LOOP §2.6), flagged not_run
                        allv = np.concatenate([matrix(data, dom, x, met, seeds, streams)[0].ravel() for x in arms_seen])
                        allv = allv[np.isfinite(allv)]
                        Ma = np.full_like(Ml, (allv.max() if met in LOWER else allv.min()) if allv.size else np.nan)
                    r = paired(Ml, Ma, met, nb, rng)
                    r["not_run"] = bool(not_run)
                    if not_run:
                        r["imputed_arm"] = int(Ma.size)
                    r["source"] = sorted(rel(p, base) for p in sl | sa)
                    A["paired"][dom][arm][met] = r
                    paired_rows.append(dict(domain=dom, arm=arm, metric=met, **{k: v for k, v in r.items() if k != "source"}))
        # illustrative episode (DATA_LOOP §2.7): per domain and baseline, the seed whose paired auc gain (mean over
        # streams) is nearest the median per-seed gain (ties: lower seed), then that seed's stream nearest the median
        if "lumen" in arms_seen:
            A.setdefault("illustrative", {})[dom] = {}
            for arm in [x for x in arms if x != "lumen" and x in arms_seen]:
                Ml, _ = matrix(data, dom, "lumen", "auc", seeds, streams)
                Ma, _ = matrix(data, dom, arm, "auc", seeds, streams)
                D = Ml - Ma
                ok = np.isfinite(D).any(1)
                if not ok.any():
                    continue
                ps = np.where(ok, np.nanmean(np.where(np.isfinite(D), D, np.nan), 1), np.nan)
                med = float(np.nanmedian(ps))
                i = int(np.nanargmin(np.abs(ps - med)))
                j = int(np.nanargmin(np.where(np.isfinite(D[i]), np.abs(D[i] - med), np.inf)))
                s_, k_ = seeds[i], streams[j]
                files_ = {m: rel(data[(dom, m, s_, k_)][1], base) for m in ("lumen", arm) if (dom, m, s_, k_) in data}
                trf = {}
                for p_, info_ in trace_index:
                    if info_["domain"] == dom and info_["method"] in ("lumen", arm) and s_ in info_["seeds"] \
                            and info_["stream"] == k_:
                        trf[info_["method"]] = rel(p_, base)
                rec = dict(domain=dom, arm=arm, seed=s_, stream=k_, median_gain=med, seed_gain=float(ps[i]),
                           episode_gain=float(D[i, j]), csv=files_, traces=trf)
                A["illustrative"][dom][arm] = rec
                print(f"  ILLUSTRATIVE [{dom}] lumen vs {arm}: seed {s_} stream {k_} (gain {D[i, j]:+.3f}; median "
                      f"per-seed gain {med:+.3f}); csv {files_}; traces {trf or 'none'}")
        # ladder (means with CIs + successive paired steps), and per-arm means for the home-metric table
        A["ladder"][dom], A["home"][dom] = {"means": {}, "steps": {}}, {}
        means = {}
        for arm in arms_seen:
            means[arm] = {}
            for met in METRICS:
                M, src = matrix(data, dom, arm, met, seeds, streams)
                if not np.isfinite(M).any():
                    continue
                Mi, nimp = impute_worst(M, met)
                m, lo, hi = boot_mean(np.nanmean(Mi, 1), nb, rng)
                means[arm][met] = dict(mean=m, lo=lo, hi=hi, n_imputed=nimp, source=sorted(rel(p, base) for p in src))
        lad = [x for x in LADDER if x in arms_seen]
        for arm in lad + [x for x in arms_seen if x not in lad]:
            A["ladder"][dom]["means"][arm] = means[arm]
            for met in ("auc", "auc_e", "HOTA", "IDF1", "GOSPA", "energy_wh"):
                if met in means[arm]:
                    ladder_rows.append(dict(domain=dom, arm=arm, rung=lad.index(arm) if arm in lad else "", metric=met,
                                            kind="mean", value=means[arm][met]["mean"], lo=means[arm][met]["lo"],
                                            hi=means[arm][met]["hi"]))
        for lo_arm, hi_arm in zip(lad[:-1], lad[1:]):
            st = {}
            for met in ("auc", "auc_e", "HOTA", "IDF1", "GOSPA", "energy_wh"):
                Mh, s1 = matrix(data, dom, hi_arm, met, seeds, streams)
                Mlw, s2 = matrix(data, dom, lo_arm, met, seeds, streams)
                if not (np.isfinite(Mh).any() and np.isfinite(Mlw).any()):
                    continue
                r = paired(Mh, Mlw, met, nb, rng)
                r["source"] = sorted(rel(p, base) for p in s1 | s2)
                st[met] = r
                ladder_rows.append(dict(domain=dom, arm=f"{lo_arm}->{hi_arm}", rung="", metric=met, kind="step",
                                        value=r["diff"], lo=r["lo"], hi=r["hi"], wins=r["wins"], n_seeds=r["n_seeds"]))
            A["ladder"][dom]["steps"][f"{lo_arm}->{hi_arm}"] = st
        for arm in arms_seen:
            hr = dict(domain=dom, arm=arm)
            for met in ("GOSPA", "gospa_ms", "gospa_end", "gospa_blind", "gospa_ms_blind", "map_cov", "auc"):
                if met in means[arm]:
                    hr[met], hr[met + "_lo"], hr[met + "_hi"] = means[arm][met]["mean"], means[arm][met]["lo"], means[arm][met]["hi"]
            pg = A["paired"].get(dom, {}).get(arm, {}).get("GOSPA")
            if pg:
                hr.update(gospa_diff=pg["diff"], gospa_diff_lo=pg["lo"], gospa_diff_hi=pg["hi"], gospa_wins=pg["wins"],
                          gospa_n=pg["n_seeds"])
            pg = A["paired"].get(dom, {}).get(arm, {}).get("gospa_blind")
            if pg:
                hr.update(gospa_blind_diff=pg["diff"], gospa_blind_diff_lo=pg["lo"], gospa_blind_diff_hi=pg["hi"],
                          gospa_blind_wins=pg["wins"], gospa_blind_n=pg["n_seeds"])
            home_rows.append(hr)
            A["home"][dom][arm] = hr

    # tables: paired, ladder, home, failures
    if paired_rows:
        md += ["## Paired differences, lumen − arm (positive = lumen better)", ""]
        for dom in A["paired"]:
            mets = [m for m in ("auc", "auc_e", "HOTA", "IDF1", "GOSPA", "energy_wh") ]
            rows = []
            for arm, dd in A["paired"][dom].items():
                flag = " **(NOT RUN: all failures)**" if any(v.get("not_run") for v in dd.values()) else ""
                rows.append([arm + flag] + [(fmt(dd[m]["diff"], dd[m]["lo"], dd[m]["hi"]) + f" ({dd[m]['wins']}/{dd[m]['n_seeds']})")
                                            if m in dd else "—" for m in mets])
            md += [f"**{dom.upper()}** ({len(grids[dom][0])} seeds × {len(grids[dom][1])} streams; wins/seeds in brackets)", "",
                   md_table(["arm"] + mets, rows), ""]
    if ladder_rows:
        md += ["## Rule ladder (lawn → frontier → stack → hernandez → lumen)", ""]
        for dom in A["ladder"]:
            mets = ("auc", "auc_e", "HOTA", "IDF1", "GOSPA", "energy_wh")
            rows = [[arm] + [fmt_mean(v[m]["mean"], v[m]["lo"], v[m]["hi"]) if m in v else "—" for m in mets]
                    for arm, v in A["ladder"][dom]["means"].items()]
            md += [f"**{dom.upper()}** means", "", md_table(["arm"] + list(mets), rows), ""]
            rows = [[st] + [(fmt(v[m]["diff"], v[m]["lo"], v[m]["hi"]) + f" ({v[m]['wins']}/{v[m]['n_seeds']})") if m in v else "—"
                            for m in mets] for st, v in A["ladder"][dom]["steps"].items()]
            if rows:
                md += [f"**{dom.upper()}** successive steps (upper rung − lower rung, positive = upper better)", "",
                       md_table(["step"] + list(mets), rows), ""]
    if home_rows:
        md += ["## Baselines' home metric: GOSPA (lower is better; c = d0, p = 2)", "",
               "GOSPA = time-mean of the snapshot GOSPA on auc's snapshots; gospa_ms = its mean square (the Hernandez "
               "planner's objective); gospa_end = last snapshot; *_blind = the same on the class-blind picture (every track with "
               "existence r ≥ 0.5, no class gate: hernandez's own picture); map_cov = the coverage planners' home metric.", ""]
        rows = []
        for r in home_rows:
            g = lambda k: fmt_mean(r[k], r[k + "_lo"], r[k + "_hi"], 2) if k in r else "—"
            d = fmt(r["gospa_diff"], r["gospa_diff_lo"], r["gospa_diff_hi"], 2) + f" ({r['gospa_wins']}/{r['gospa_n']})" \
                if "gospa_diff" in r else "—"
            db = fmt(r["gospa_blind_diff"], r["gospa_blind_diff_lo"], r["gospa_blind_diff_hi"], 2) + \
                f" ({r['gospa_blind_wins']}/{r['gospa_blind_n']})" if "gospa_blind_diff" in r else "—"
            rows.append([r["domain"], r["arm"], g("GOSPA"), g("gospa_ms"), g("gospa_end"), g("gospa_blind"),
                         g("gospa_ms_blind"), g("map_cov"), d, db])
        md += [md_table(["domain", "arm", "GOSPA", "gospa_ms", "gospa_end", "gospa_blind", "gospa_ms_blind", "map_cov",
                         "arm − lumen GOSPA (wins)", "arm − lumen gospa_blind (wins)"], rows), ""]
    if fail_rows:
        md += ["## Failures, NaN and missing rows (planned seed × stream grid)", "",
               md_table(["domain", "arm", "planned", "present", "missing", "NaN auc", "NaN any", "outside plan"],
                        [[r["domain"], r["arm"], r["planned"], r["present"], r["missing"], r["nan_auc"], r["nan_any"],
                          r["outside_plan"]] for r in fail_rows]), ""]
    write_csv(os.path.join(base, "fig_paired.csv"), paired_rows)
    write_csv(os.path.join(base, "fig_ladder.csv"), ladder_rows)
    write_csv(os.path.join(base, "fig_home_gospa.csv"), home_rows)
    write_csv(os.path.join(base, "fig_failures.csv"), fail_rows)

    # ---------------- stress
    sfiles = sorted(glob.glob(os.path.join(base, "**", "stress_*.csv"), recursive=True))
    A["inputs"]["stress"] = [rel(p, base) for p in sfiles]
    srows = []
    for p in sfiles:
        srows += [(r, p) for r in read_csv(p) if "family" in r]
    A["stress"] = {}
    st_rows = []
    if not srows:
        A["missing_inputs"].append("stress CSVs")
        print("MISSING: no stress CSVs (stress_*.csv with a family column)")
    else:
        groups = defaultdict(dict)       # (domain, family) -> method -> {seed: (row, path)}
        for r, p in srows:
            groups[(r["domain"], r["family"])].setdefault(r["method"], {})[int(float(r["seed"]))] = (r, p)
        for (dom, fam), bym in sorted(groups.items()):
            pl = plan.get("stress", {}).get(dom)
            seeds = list(range(*pl["seeds"])) if (pl and not a.dev) else sorted({s for v in bym.values() for s in v})
            for arm in sorted(bym, key=lambda m: (m != "lumen", m)):
                for met in ("auc", "auc_e", "HOTA", "GOSPA"):
                    vals = np.array([fnum(bym[arm][s][0].get(met)) if s in bym[arm] else math.nan for s in seeds])
                    nmiss = int((~np.isfinite(vals)).sum())
                    vi, _ = impute_worst(vals[:, None], met)
                    m, lo, hi = boot_mean(vi[:, 0], nb, rng)
                    rec = dict(domain=dom, family=fam, arm=arm, metric=met, mean=m, lo=lo, hi=hi, n=len(seeds),
                               missing=nmiss)
                    if arm != "lumen" and "lumen" in bym:
                        lv = np.array([fnum(bym["lumen"][s][0].get(met)) if s in bym["lumen"] else math.nan for s in seeds])
                        r = paired(lv[:, None], vals[:, None], met, nb, rng)
                        rec.update(diff=r["diff"], diff_lo=r["lo"], diff_hi=r["hi"], wins=r["wins"])
                    st_rows.append(rec)
                    A["stress"].setdefault(dom, {}).setdefault(fam, {}).setdefault(arm, {})[met] = dict(
                        rec, source=sorted({rel(v[1], base) for v in bym[arm].values()}))
                    if nmiss and met == "auc":
                        print(f"  MISSING stress [{dom}/{fam}] {arm}: {nmiss} of {len(seeds)} seeds")
                        miss_rows += [dict(kind="stress", domain=dom, arm=arm, family=fam, seed=s)
                                      for s, v in zip(seeds, vals) if not np.isfinite(v)]
        md += ["## Stress suite per family (auc; lumen − arm with CI and wins)", ""]
        rows = []
        for r in st_rows:
            if r["metric"] != "auc":
                continue
            rows.append([r["domain"], r["family"], r["arm"], fmt_mean(r["mean"], r["lo"], r["hi"]),
                         (fmt(r["diff"], r["diff_lo"], r["diff_hi"]) + f" ({r['wins']}/{r['n']})") if "diff" in r else "—",
                         r["missing"]])
        md += [md_table(["domain", "family", "arm", "auc", "lumen − arm", "missing"], rows), ""]
    write_csv(os.path.join(base, "fig_stress.csv"), st_rows)

    # ---------------- teams
    tfiles = sorted(glob.glob(os.path.join(base, "**", "team_*.csv"), recursive=True))
    A["inputs"]["team"] = [rel(p, base) for p in tfiles]
    trows = []
    for p in tfiles:
        trows += [(r, p) for r in read_csv(p) if "mode" in r and "roster" in r]
    A["team"] = {}
    tm_rows = []
    if not trows:
        A["missing_inputs"].append("team CSVs")
        print("MISSING: no team CSVs (team_*.csv from lumen.run.team_compare)")
    else:
        groups = defaultdict(dict)       # (roster, chan) -> mode -> {seed: row}
        for r, p in trows:
            groups[(r["roster"], r.get("chan", ""))].setdefault(r["mode"], {})[int(float(r["seed"]))] = (r, p)
        # indep sends no messages, so its channel label is irrelevant: one indep run per roster is the reference of
        # every channel group of that roster (team_paper.sh runs indep once, on the roster's default channel)
        indep_by_roster = {}
        for (ros, chan), bym in groups.items():
            if "indep" in bym:
                if ros in indep_by_roster:
                    raise SystemExit(f"two indep runs for roster {ros} (channels differ): ambiguous team reference")
                indep_by_roster[ros] = bym["indep"]
        ref_only = set()
        for (ros, chan), bym in groups.items():
            if "indep" not in bym and ros in indep_by_roster:
                bym["indep"] = indep_by_roster[ros]
                ref_only.add((ros, chan))
        for (ros, chan), bym in sorted(groups.items()):
            pl = plan.get("team", {})
            seeds = list(range(*pl["seeds"])) if (pl and not a.dev) else sorted({s for v in bym.values() for s in v})
            ref = "indep" if "indep" in bym else None
            for mode in bym:
                if mode == "indep" and (ros, chan) in ref_only:
                    continue                                    # reported once, under its own channel label
                rec = dict(roster=ros, chan=chan, mode=mode, n=len(seeds))
                for met in ("auc", "auc_e", "HOTA", "IDF1", "GOSPA", "energy_wh", "bits"):
                    vals = np.array([fnum(bym[mode][s][0].get(met)) if s in bym[mode] else math.nan for s in seeds])
                    if not np.isfinite(vals).any():
                        continue
                    vi, nmiss = impute_worst(vals[:, None], met)
                    m, lo, hi = boot_mean(vi[:, 0], nb, rng)
                    rec.update({met: m, met + "_lo": lo, met + "_hi": hi})
                    if met == "auc":
                        rec["missing"] = nmiss
                    if ref and mode != ref and met in ("auc", "auc_e", "GOSPA"):
                        rv = np.array([fnum(bym[ref][s][0].get(met)) if s in bym[ref] else math.nan for s in seeds])
                        r = paired(vals[:, None], rv[:, None], met, nb, rng)
                        rec.update({f"{met}_vs_{ref}": r["diff"], f"{met}_vs_{ref}_lo": r["lo"],
                                    f"{met}_vs_{ref}_hi": r["hi"], f"{met}_vs_{ref}_wins": r["wins"]})
                rec["source"] = sorted({rel(v[1], base) for v in bym[mode].values()})
                tm_rows.append({k: v for k, v in rec.items() if k != "source"})
                A["team"].setdefault(f"{ros}/{chan}", {})[mode] = rec
        md += ["## Team modes (auc; mode − indep, positive = better than independent search)", ""]
        rows = [[r["roster"], r["chan"], r["mode"], r["n"], fmt_mean(r.get("auc", math.nan), r.get("auc_lo", math.nan),
                                                                     r.get("auc_hi", math.nan)),
                 fmt(r["auc_vs_indep"], r["auc_vs_indep_lo"], r["auc_vs_indep_hi"]) + f" ({r['auc_vs_indep_wins']}/{r['n']})"
                 if "auc_vs_indep" in r else "—",
                 fmt_mean(r.get("GOSPA", math.nan), r.get("GOSPA_lo", math.nan), r.get("GOSPA_hi", math.nan), 2),
                 f"{r.get('bits', math.nan):.0f}"] for r in tm_rows]
        md += [md_table(["roster", "channel", "mode", "n", "auc", "vs indep", "GOSPA", "bits"], rows), ""]
    write_csv(os.path.join(base, "fig_team.csv"), tm_rows)

    # ---------------- ablations
    afiles = sorted(glob.glob(os.path.join(base, "**", "ablate_*.csv"), recursive=True))
    A["inputs"]["ablation"] = [rel(p, base) for p in afiles]
    A["ablation"] = {}
    ab_rows = []
    if not afiles:
        A["missing_inputs"].append("ablation CSVs")
        print("MISSING: no ablation CSVs (ablate_*.csv)")
    groups = defaultdict(dict)           # (domain, method) -> variant -> {(seed, stream): (row, path)}
    for p in afiles:
        dm = re.search(r"ablate_(asv|rov)", os.path.basename(p))
        for r in read_csv(p):
            if "variant" not in r:
                continue
            dom = r.get("domain") or (dm.group(1) if dm else "?")
            k = (int(float(r["seed"])), f"k{r.get('key_offset') or 'default'}")
            groups[(dom, r["method"])].setdefault(r["variant"], {})[k] = (r, p)
    for (dom, meth), byv in sorted(groups.items()):
        full = ABL_FULL.get(dom) if ABL_FULL.get(dom) in byv else next(iter(byv))
        keys = sorted({k for v in byv.values() for k in v})
        seeds = sorted({k[0] for k in keys})
        streams = sorted({k[1] for k in keys})
        for var in byv:
            rec = dict(domain=dom, method=meth, variant=var, full=full, n_seeds=len(seeds))
            for met in ("auc", "HOTA", "IDF1", "E"):
                M = np.full((len(seeds), len(streams)), np.nan)
                F = np.full_like(M, np.nan)
                for (s, k), (r, _) in byv[var].items():
                    M[seeds.index(s), streams.index(k)] = fnum(r.get(met))
                for (s, k), (r, _) in byv[full].items():
                    F[seeds.index(s), streams.index(k)] = fnum(r.get(met))
                Mi, nmiss = impute_worst(M, met)
                m, lo, hi = boot_mean(np.nanmean(Mi, 1), nb, rng)
                rec.update({met: m, met + "_lo": lo, met + "_hi": hi})
                if met == "auc":
                    rec["missing"] = nmiss
                if var != full:
                    r = paired(M, F, met, nb, rng)      # variant - full (positive = the removal helps)
                    rec.update({met + "_vs_full": r["diff"], met + "_vs_full_lo": r["lo"], met + "_vs_full_hi": r["hi"],
                                met + "_vs_full_wins": r["wins"]})
            ab_rows.append(rec)
            A["ablation"].setdefault(dom, {}).setdefault(meth, {})[var] = dict(
                rec, source=sorted({rel(v[1], base) for v in byv[var].values()}))
    if ab_rows:
        md += ["## Sensor ablations (variant − full set; positive = the variant is better)", ""]
        rows = [[r["domain"], r["method"], r["variant"], r["n_seeds"], fmt_mean(r["auc"], r["auc_lo"], r["auc_hi"]),
                 (fmt(r["auc_vs_full"], r["auc_vs_full_lo"], r["auc_vs_full_hi"]) + f" ({r['auc_vs_full_wins']}/{r['n_seeds']})")
                 if "auc_vs_full" in r else "(full set)",
                 fmt(r["IDF1_vs_full"], r["IDF1_vs_full_lo"], r["IDF1_vs_full_hi"]) if "IDF1_vs_full" in r else "—",
                 f"{r['E']:.1f}"] for r in ab_rows]
        md += [md_table(["domain", "method", "variant", "seeds", "auc", "auc − full (wins)", "IDF1 − full", "Wh"], rows), ""]
    write_csv(os.path.join(base, "fig_ablation.csv"), ab_rows)

    # ---------------- regime map
    rfiles = sorted(glob.glob(os.path.join(base, "**", "regime_*_seeds.csv"), recursive=True))
    A["inputs"]["regime"] = [rel(p, base) for p in rfiles]
    A["regime"] = {}
    rg_rows = []
    if not rfiles:
        A["missing_inputs"].append("regime CSVs")
        print("MISSING: no regime CSVs (regime_<domain>_<tag>_seeds.csv)")
    reg = defaultdict(dict)              # domain -> {(method, cell values, seed, stream): (row, path)}
    for p in rfiles:
        for r in read_csv(p):
            if "cell" not in r:
                continue
            reg[r["domain"]][(r["method"], tuple(fnum(r.get(ax)) for ax in REGIME_AXES.get(r["domain"], {})),
                              int(float(r["seed"])), int(float(r.get("stream", 0) or 0)))] = (r, p)
    for dom, rows_d in sorted(reg.items()):
        axes = REGIME_AXES[dom]
        import itertools
        cells = list(itertools.product(*axes.values()))
        pl = plan.get("regime", {}).get(dom)
        methods = sorted({k[0] for k in rows_d}, key=lambda m: (m != "lumen", m))
        if pl and not a.dev:
            seeds, streams = list(range(*pl["seeds"])), list(pl.get("streams", [0]))
            methods = list(dict.fromkeys(pl.get("methods", methods) + methods))
        else:
            seeds, streams = sorted({k[2] for k in rows_d}), sorted({k[3] for k in rows_d})
        for cell in cells:
            cname = ", ".join(f"{ax}={v:g}" for ax, v in zip(axes, cell))
            def mat(meth, met):
                M = np.full((len(seeds), len(streams)), np.nan)
                src = set()
                for i, s in enumerate(seeds):
                    for j, k in enumerate(streams):
                        rr = rows_d.get((meth, tuple(float(x) for x in cell), s, k))
                        if rr:
                            M[i, j] = fnum(rr[0].get(met))
                            src.add(rr[1])
                return M, src
            for meth in methods:
                Mm, src = mat(meth, "auc")
                nrep = int(np.isfinite(Mm).sum())
                if nrep == 0:
                    rg_rows.append(dict(domain=dom, cell=cname, method=meth, status="not reported",
                                        planned=Mm.size, present=0))
                    miss_rows.append(dict(kind="regime", domain=dom, arm=meth, cell=cname, seed="all", stream="all"))
                    continue
                for met in ("auc", "auc_e", "HOTA", "IDF1", "energy_wh"):
                    M, src = mat(meth, met)
                    Mi, nmiss = impute_worst(M, met)
                    m, lo, hi = boot_mean(np.nanmean(Mi, 1), nb, rng)
                    rec = dict(domain=dom, cell=cname, method=meth, metric=met, status="reported" if nmiss == 0 else
                               f"partial ({nmiss} of {M.size} missing)", planned=M.size, present=M.size - nmiss,
                               mean=m, lo=lo, hi=hi)
                    if meth != "lumen" and "lumen" in methods:
                        L, sl = mat("lumen", met)
                        if np.isfinite(L).any():
                            r = paired(L, M, met, nb, rng)
                            rec.update(diff=r["diff"], diff_lo=r["lo"], diff_hi=r["hi"], wins=r["wins"],
                                       n_seeds=r["n_seeds"])
                            src |= sl
                    rg_rows.append(rec)
                    A["regime"].setdefault(dom, {}).setdefault(cname, {}).setdefault(meth, {})[met] = dict(
                        rec, source=sorted(rel(p, base) for p in src))
        n_rep = len({r["cell"] for r in rg_rows if r["domain"] == dom and r.get("status", "").startswith(("reported", "partial"))})
        print(f"[regime {dom}] {n_rep} of {len(cells)} planned cells reported; methods {methods}; "
              f"{len(seeds)} seeds x {len(streams)} streams")
    if rg_rows:
        md += ["## Regime map (auc: lumen − arm per cell, CI, wins; full planned grid)", ""]
        for dom in sorted({r["domain"] for r in rg_rows}):
            arms_r = [m for m in dict.fromkeys(r["method"] for r in rg_rows if r["domain"] == dom) if m != "lumen"]
            cells_d = list(dict.fromkeys(r["cell"] for r in rg_rows if r["domain"] == dom))
            rows = []
            for c in cells_d:
                lm = next((r for r in rg_rows if r["domain"] == dom and r["cell"] == c and r["method"] == "lumen"
                           and r.get("metric", "auc") == "auc"), None)
                row = [c, fmt_mean(lm["mean"], lm["lo"], lm["hi"]) if lm and "mean" in lm else "not reported"]
                for arm in arms_r:
                    r = next((r for r in rg_rows if r["domain"] == dom and r["cell"] == c and r["method"] == arm
                              and r.get("metric", "auc") == "auc"), None)
                    row.append("not reported" if (r is None or "mean" not in r) else
                               (fmt(r["diff"], r["diff_lo"], r["diff_hi"]) + f" ({r['wins']}/{r['n_seeds']})" if "diff" in r
                                else fmt_mean(r["mean"], r["lo"], r["hi"])))
                rows.append(row)
            md += [f"**{dom.upper()}**", "", md_table(["cell", "lumen auc"] + [f"lumen − {m}" for m in arms_r], rows), ""]
    write_csv(os.path.join(base, "fig_regime.csv"), rg_rows)

    # ---------------- felt units (traces)
    trs = find_traces(base, a.traces)
    A["inputs"]["traces"] = [rel(p, base) for p, _ in trs]
    A["felt"] = {}
    eps = []
    if not trs:
        A["missing_inputs"].append("traces")
        print("MISSING: no traces (<tag>_<domain>_<method>_c<chunk>.npz under RESULTS_DIR/tr or --traces)")
    else:
        if a.jobs > 1 and len(trs) > 1:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(min(a.jobs, len(trs))) as pool:
                for res in pool.imap_unordered(trace_episode_stats, trs):
                    eps += res
        else:
            for x in trs:
                eps += trace_episode_stats(x)
        for e in [e for e in eps if "error" in e]:
            print(f"  WARNING trace unreadable: {e['error']}")
        eps = [e for e in eps if "error" not in e]
        # one episode per (domain, method, seed, stream); first file wins
        E = {}
        for e in sorted(eps, key=lambda e: e["file"]):
            E.setdefault((e["domain"], e["method"], e["seed"], e["stream"]), e)
        felt_id, felt_cc, felt_curve, felt_early, felt_aue = [], [], [], [], []
        for dom in sorted({k[0] for k in E}):
            arms_t = sorted({k[1] for k in E if k[0] == dom}, key=lambda m: (m != "lumen", m))
            # trace grid: the compare grid when there is one, else the seen pairs
            if dom in grids:
                g_seeds, g_streams = grids[dom][0], grids[dom][1]
            else:
                g_seeds = sorted({k[2] for k in E if k[0] == dom})
                g_streams = sorted({k[3] for k in E if k[0] == dom})
            pairs = [(s, k) for s in g_seeds for k in g_streams]
            A["felt"][dom] = {}
            for arm in arms_t:
                have = [(s, k) for s, k in pairs if (dom, arm, s, k) in E]
                miss = len(pairs) - len(have)
                if miss:
                    print(f"  MISSING traces [{dom}] {arm}: {miss} of {len(pairs)} planned episodes")
                ee = [E[(dom, arm, s, k)] for s, k in have]
                src = sorted({rel(e["file"], base) for e in ee})
                # targets correctly identified at mission end (per seed: mean over streams)
                per = defaultdict(list)
                for e in ee:
                    per[e["seed"]].append((e["n_correct_end"], e["n_gt_end"], e["n_found_end"]))
                v = np.array([np.mean([x[0] for x in per[s]]) for s in sorted(per)])
                m, lo, hi = boot_mean(v, nb, rng)
                ngt = float(np.mean([x[1] for s in per for x in per[s]])) if per else math.nan
                nfd = float(np.mean([x[2] for s in per for x in per[s]])) if per else math.nan
                ntm = sum(e["n_tracks_first_matched"] for e in ee)
                nw = sum(e["n_first_wrong"] for e in ee)
                nr = sum(e["n_wrong_resolved"] for e in ee)
                rs = np.concatenate([np.asarray(e["resolve_s"], float) for e in ee]) if ee else np.array([])
                tc = np.concatenate([np.asarray(e["ttcc_s"], float) for e in ee]) if ee else np.array([])
                rec = dict(domain=dom, arm=arm, episodes=len(ee), missing_traces=miss, correct_end=m,
                           correct_end_lo=lo, correct_end_hi=hi, found_end=nfd, truth_end=ngt,
                           tracks_matched_at_first_report=ntm, first_report_wrong_class=nw,
                           frac_first_wrong=(nw / ntm) if ntm else math.nan, wrong_resolved=nr,
                           frac_wrong_resolved=(nr / nw) if nw else math.nan,
                           resolve_s_median=float(np.median(rs)) if rs.size else math.nan,
                           resolve_s_p90=float(np.quantile(rs, 0.9)) if rs.size else math.nan,
                           ttcc_s_median=float(np.median(tc)) if tc.size else math.nan)
                felt_id.append(rec)
                A["felt"][dom][arm] = dict(rec, source=src)
                for x in rs:
                    felt_cc.append(dict(domain=dom, arm=arm, resolve_s=float(x)))
            # minutes earlier, both directions: lumen reaches the baseline's end value, and the baseline reaches lumen's
            if "lumen" in arms_t:
                for arm in [x for x in arms_t if x != "lumen"]:
                    both = [(s, k) for s, k in pairs if (dom, "lumen", s, k) in E and (dom, arm, s, k) in E]
                    if not both:
                        continue
                    srcs = sorted({rel(E[(dom, mm, s, k)]["file"], base) for s, k in both for mm in ("lumen", arm)})
                    for who, ref in (("lumen", arm), (arm, "lumen")):
                        rec = reach_stats(E, dom, who, ref, both, nb, rng)
                        rec.update(domain=dom, arm=arm, direction=f"{who} reaches {ref}'s end")
                        felt_early.append(rec)
                        key = "_minutes_earlier" if who == "lumen" else "_minutes_earlier_reverse"
                        A["felt"][dom].setdefault(key, {})[arm] = dict(rec, source=srcs)
                    # auc_e at 0.5x, 1x, 2x E_BUDGET from the energy traces, paired lumen - arm
                    seeds_b = sorted({s for s, _ in both})
                    for f in E_SCALES:
                        kk = f"auc_e_x{f:g}"
                        L = np.array([np.mean([E[(dom, "lumen", s, k)][kk] for s2, k in both if s2 == s]) for s in seeds_b])
                        B_ = np.array([np.mean([E[(dom, arm, s, k)][kk] for s2, k in both if s2 == s]) for s in seeds_b])
                        r = paired(L[:, None], B_[:, None], "auc_e", nb, rng)
                        ml, lol, hil = boot_mean(L, nb, rng)
                        mb, lob, hib = boot_mean(B_, nb, rng)
                        rec = dict(domain=dom, arm=arm, budget_x=f, budget_wh=f * E_BUDGET[dom], lumen=ml, lumen_lo=lol,
                                   lumen_hi=hil, baseline=mb, baseline_lo=lob, baseline_hi=hib, diff=r["diff"],
                                   lo=r["lo"], hi=r["hi"], wins=r["wins"], n_seeds=r["n_seeds"])
                        felt_aue.append(rec)
                        A["felt"][dom].setdefault("_auc_e_budget", {}).setdefault(arm, {})[kk] = dict(rec, source=srcs)
            # mean curves per arm (figure data)
            for arm in arms_t:
                ee = [E[(dom, arm, s, k)] for s, k in pairs if (dom, arm, s, k) in E]
                if not ee:
                    continue
                T = min(len(e["t"]) for e in ee)
                Q = np.array([e["q"][:T] for e in ee])
                t = ee[0]["t"][:T]
                step = max(1, T // 120)
                for i in range(0, T, step):
                    felt_curve.append(dict(domain=dom, arm=arm, t_s=float(t[i]), q_mean=float(Q[:, i].mean()),
                                           q_sd=float(Q[:, i].std()), n=len(ee)))
        if felt_id:
            md += ["## Felt units (from traces)", "",
                   "Targets correctly identified at mission end = reported tracks matched to a truth target (location, "
                   "within d0) whose reported class equals the truth class. Wrong-class first report = a track whose "
                   "first report matches a truth target with the wrong class; resolved = it later carries the right "
                   "class while matched.", ""]
            rows = [[r["domain"], r["arm"], r["episodes"], fmt_mean(r["correct_end"], r["correct_end_lo"], r["correct_end_hi"], 2),
                     f"{r['found_end']:.2f}", f"{r['truth_end']:.1f}",
                     f"{r['frac_first_wrong']:.2f}" if np.isfinite(r["frac_first_wrong"]) else "—",
                     f"{r['frac_wrong_resolved']:.2f}" if np.isfinite(r["frac_wrong_resolved"]) else "—",
                     f"{r['resolve_s_median']:.0f}" if np.isfinite(r["resolve_s_median"]) else "—",
                     r["missing_traces"]] for r in felt_id]
            md += [md_table(["domain", "arm", "episodes", "correct at end", "found at end", "truth at end",
                             "first report wrong class", "of those resolved", "median s to resolve", "missing traces"], rows), ""]
        if felt_early:
            md += ["**Minutes earlier** (both directions): on the seed-averaged curves, how long before the mission end "
                   "the first arm reaches the second's end-of-mission snapshot HOTA, first touch and sustained (stays at "
                   "or above it to the end); CI: 2000 seed resamples; 'never' counts resamples where it is not reached. "
                   "Per pair: median minutes before the end, and before the reference arm itself first reaches its end "
                   "value.", "",
                   md_table(["domain", "direction", "pairs", "mission min", "min earlier (mean curve)", "boot never",
                             "sustained min earlier", "pairs reached / never / ref 0", "median min before end",
                             "median min before ref"],
                            [[r["domain"], r["direction"], r["pairs"], f"{r['mission_min']:.0f}",
                              fmt_mean(r["min_earlier_meancurve"], r["lo"], r["hi"], 1) if np.isfinite(r["min_earlier_meancurve"]) else "never",
                              r["boot_never"],
                              fmt_mean(r["min_earlier_sustained"], r["sus_lo"], r["sus_hi"], 1) if np.isfinite(r["min_earlier_sustained"]) else "never",
                              f"{r['pairs_reached']} / {r['pairs_never']} / {r['pairs_ref_zero']}",
                              f"{r['min_before_end_median']:.1f}" if np.isfinite(r["min_before_end_median"]) else "—",
                              f"{r['min_before_ref_median']:+.1f}" if np.isfinite(r["min_before_ref_median"]) else "—"]
                             for r in felt_early]), ""]
        if felt_aue:
            md += ["**auc_e on other energy budgets** (recomputed from the energy traces; 1× = E_BUDGET, the CSV's auc_e)", "",
                   md_table(["domain", "baseline", "budget", "lumen", "baseline auc_e", "lumen − baseline (wins)"],
                            [[r["domain"], r["arm"], f"{r['budget_x']:g}× ({r['budget_wh']:g} Wh)",
                              fmt_mean(r["lumen"], r["lumen_lo"], r["lumen_hi"]),
                              fmt_mean(r["baseline"], r["baseline_lo"], r["baseline_hi"]),
                              fmt(r["diff"], r["lo"], r["hi"]) + f" ({r['wins']}/{r['n_seeds']})"] for r in felt_aue]), ""]
        write_csv(os.path.join(base, "fig_felt_identified.csv"), felt_id)
        write_csv(os.path.join(base, "fig_felt_minutes_earlier.csv"), felt_early)
        write_csv(os.path.join(base, "fig_felt_auc_e_budget.csv"), felt_aue)
        write_csv(os.path.join(base, "fig_felt_curves.csv"), felt_curve)
        write_csv(os.path.join(base, "fig_felt_resolve_times.csv"), felt_cc)

    # ---------------- outputs
    if A["missing_inputs"]:
        md += ["## Inputs not found", "", ", ".join(A["missing_inputs"]), ""]
    A["missing_rows"] = len(miss_rows)
    write_csv(os.path.join(base, "missing_rows.csv"), miss_rows)
    with open(os.path.join(base, "analysis.json"), "w") as fh:
        json.dump(jclean(A), fh, indent=1)
    with open(os.path.join(base, "tables.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {base}/analysis.json, tables.md, fig_*.csv; {len(miss_rows)} planned rows missing "
          f"(missing_rows.csv); inputs not found: {A['missing_inputs'] or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
