"""Results pipeline for papers/lumen_v1: CSVs -> LaTeX macros, tables and figures.

    .venv/bin/python papers/lumen_v1/make_results.py                       # paper inputs under results/
    .venv/bin/python papers/lumen_v1/make_results.py --main 'cam_dev_{d}.csv' --stress 'stress_smoke_{d}.csv'   # dev test

Inputs (globs under --results; {d} = asv | rov):
  --main    compare.py output, one file per (domain, method, stream): paper_{d}_<method>_k<key>_{d}.csv (per-seed rows:
            method, seed, auc, auc_e, HOTA, IDF1, energy_wh, map_cov, map_f1, ...). Pairs are (seed, stream); the stream
            is the _k<key> part of the file name (or a key_offset column). The matching *_curves.npz (per method, rows in
            CSV order) gives the anytime curves; traces under results/tr/<tag>_{d}_<method>_c*.npz (if present) give the
            energy axis of the curves.
  --stress  lumen/run/stress.py output: rows (family, method, seed, auc, ...), pairs on (family, seed).
  --teams   lumen/run/team_compare.py output: rows (roster, mode, chan, seed, auc, ...); every mode is paired with
            'indep' on (roster, chan, n_sweeps, kappa, share_every, seed), falling back to (roster, seed).
Outputs (in --out): results_macros.tex (every result number in the paper), tab_main.tex, tab_stress.tex,
tab_teams.tex, figs/anytime_curves.pdf, results_summary.json (each macro's value and the files it came from).
A missing input never becomes a number: its macros print a red [name] placeholder and its table cells print '--'.
Paired statistics: mean of per-pair differences with a percentile bootstrap 95 % CI over pairs (4000 resamples,
lumen/run/paired.py:boot, copied here so this script does not import JAX).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

DOMAINS = ("asv", "rov")
METHODS = ("lumen", "hernandez", "stack", "frontier", "lawn")
BASELINES = METHODS[1:]
MNAME = {"lumen": "Lumen", "hernandez": "Hern", "stack": "Stack", "frontier": "Front", "lawn": "Lawn"}
MLABEL = {"lumen": "lumen", "hernandez": "GOSPA la.", "stack": "scripted", "frontier": "frontier", "lawn": "lawnmower"}
DNAME = {"asv": "Asv", "rov": "Rov"}
T_MAX = {"asv": 300.0, "rov": 1200.0}          # mission length (s): BENCHMARKS / tools/final/run_jobs.sh
E_BUDGET = {"asv": 20.0, "rov": 30.0}          # Wh: lumen/run/batch.py E_BUDGET (common energy axis of auc_e)
# per-method metric -> (macro suffix, format)
MAIN_METRICS = {"auc": ("AUC", "3"), "auc_e": ("AUCE", "3"), "auc_idf": ("AUCIDF", "3"), "HOTA": ("HOTA", "3"), "IDF1": ("IDF", "3"),
                "energy_wh": ("E", "1"), "map_f1": ("MapF", "2"), "map_cov": ("MapCov", "2")}
# paired lumen - baseline metrics -> macro infix ("" for auc keeps the draft's \AsvDiffHern names)
DIFF_METRICS = {"auc": "", "auc_e": "AUCE", "auc_idf": "AUCIDF", "IDF1": "IDF", "HOTA": "HOTA", "energy_wh": "E", "map_cov": "MapCov"}
DIFF_FMT = {"energy_wh": "1", "map_cov": "2"}

STRESS_LABEL = {
    "asv_fog_dark": "fog 26\\,m, moonless", "asv_fog_patchy": "fog bank 40\\,m", "asv_dark_far": "moonless, large site",
    "asv_fast": "fast movers", "asv_crowded": "crowded, rain, SS3", "asv_sparse_late": "sparse, late births",
    "asv_sens_worst": "worst-case sensors", "asv_misalign": "lidar/camera misaligned", "asv_kitchen_sink": "all combined",
    "rov_harbour": "harbour water, moonless", "rov_plume_patchy": "turbidity plume", "rov_medcal_low": "turbidity read 39\\,\\% low",
    "rov_sens_worst": "worst-case sensors", "rov_fast": "fast movers", "rov_crowded": "crowded",
    "rov_sparse_late": "sparse, late birth", "rov_kitchen_sink": "all combined"}
MODE_LABEL = {"indep": "independent", "share": "share", "sector": "sectors", "voi": "talk on surprise (VOI)",
              "joint": "joint (best response)"}
ROSTER_LABEL = {"rov_uneven": "ROV: camera+lamps, 2 sonar, lamp-only", "asv_uneven": "ASV: full boat, 2 lidar-only boats",
                "rov_cue": "ROV: full, 2 camera+lamps", "asv_cue": "ASV: full boat, 2 camera boats",
                "rov_camsonar": "ROV: camera+lamps, 2 sonar"}
CHAN_LABEL = {"wl_m64": "M64 (64\\,bps)", "evologics_s2cr_18_34": "S2C R (13.9\\,kbps)", "rfd900x": "RFD900x",
              "none": "none"}

# ------------------------------------------------------------------------------------------------ numbers not from
# the paper runs. Each has its source; DEV rows are development-seed analyses on code before the method tag and the
# text must say so where it uses them.
SETUP = {  # run setup (not results)
    "WorldTag": ("\\texttt{paper-world-v1}", "SYSTEM.md §4, git tag 8fb822d"),
    "AsvMissionS": ("300", "tools/final/run_jobs.sh"), "RovMissionS": ("1200", "tools/final/run_jobs.sh"),
    "TuneConfigs": ("8", "tools/final/run_jobs.sh / tune.py: default + 8 random configurations"),
    "TuneSeeds": ("100--131", "tools/final/run_jobs.sh --seeds 100:132"),
    "TuneNSeeds": ("32", "tools/final/run_jobs.sh"),
    "StressSeeds": ("6000--6063", "SYSTEM.md §4 final runs"),
    "StressNFamTotal": ("17", "lumen/run/stress.py (9 ASV, 8 ROV)"),
    "StressNFamAsv": ("9", "lumen/run/stress.py"), "StressNFamRov": ("8", "lumen/run/stress.py"),
    "TeamSeeds": ("7000--7031", "SYSTEM.md §4 final runs (teams)"),
    "EBudgetAsv": ("20", "lumen/run/batch.py E_BUDGET"), "EBudgetRov": ("30", "lumen/run/batch.py E_BUDGET"),
    "IdfChecks": (str(20), "make_results.py N_IDF_CHECK"),
    "MedSig": ("0.25", "LOG 2026-12-07 00:22Z (c6eb523): believed c530 lognormal sigma_log, ASSUMED"),
    "MedBiasSig": ("0.25", "LOG 00:22Z: world med_bias sigma_log, ASSUMED, swept 0-0.5"),
    "MedBiasSweep": ("0--0.5", "LOG 00:22Z"),
    "GHPoints": ("3", "LOG 00:22Z: 3-point Gauss-Hermite over c"),
    "RviewM": ("5", "lumen/sense/measure.py R_VIEW (ASSUMED, swept 2-8)"),
    # world composition on the paper seeds 5000-5063 (gen.make_world only, no simulation; 2026-12-07)
    "AsvTgtPerWorld": ("18.1", "gen.make_world seeds 5000-5063, ASV mean targets per world"),
    "RovTgtPerWorld": ("11.0", "gen.make_world seeds 5000-5063, ROV"),
    "AsvFracStatic": ("14", "ASV % static"), "AsvFracMoored": ("62", "ASV % moored"),
    "AsvFracDrift": ("14", "ASV % drifting"), "AsvFracSwim": ("11", "ASV % self-propelled (people, vessel)"),
    "AsvFracLate": ("11", "ASV % born during the mission"),
    "RovFracStatic": ("57", "ROV % static"), "RovFracMoored": ("31", "ROV % moored"),
    "RovFracSwim": ("13", "ROV % self-propelled (divers, vehicle)"), "RovFracLate": ("5", "ROV % born during the mission"),
    "GateAheadM": ("15", "lumen/world/gen.py make_asv: first gate 15 m ahead of home"),
}
EXTERNAL = {  # CRANE closed-loop cross-check (papers/lumen_v1/NOTES.md; citation approved by Liam 2026-12-07 00:40Z)
    "CraneSeeds": ("14", "NOTES.md: night seeds 0-13 per scene"),
    "CraneTrials": ("56", "NOTES.md: 14 seeds x 2 scenes x 2 lamp levels"),
    "CranePassMain": ("46/56", "NOTES.md: ratio 1.5 lamp-on nav PASS"),
    "CranePassPess": ("29/56", "NOTES.md: ratio 4 lamp-on"),
    "CranePassDefault": ("52/56", "NOTES.md: CRANE default detection law, lamp on"),
    "CranePassOff": ("0/56", "NOTES.md: lamp off"),
    "CraneDiffLo": ("+0.71", "NOTES.md: paired on-off at ratio 1.5, per scene"),
    "CraneDiffHi": ("+0.93", "NOTES.md"),
    "CraneJudged": ("87\\,\\%", "NOTES.md: gate judged a median 87 % of due frames"),
    "CraneFirstID": ("3.0", "NOTES.md: night first-ID ~3.0 m"),
}
DEV = {  # LOG.md entries (2026-12-06/07), dev seeds, pre-method-tag code
    "DevOverAsv": ("4", "LOG 01:11Z: planner over-predicts its chosen action's gain 4x (ASV)"),
    "DevOverRov": ("8", "LOG 01:11Z: 8x (ROV)"),
    "DevHoldPlanRov": ("0.040", "LOG 01:52Z qdec2: ROV chosen-action dTP planned"),
    "DevHoldRealRov": ("0.0055", "LOG 01:52Z qdec2: realised"),
    "DevHoldFrac": ("a third", "LOG 01:52Z qdec2: a third of decisions were holds that realised ~0"),
    "DevBeamBefore": ("6", "LOG 02:16Z: roll_beam ROV dQ calibration 6x -> 2.2x"),
    "DevBeamAfter": ("2.2", "LOG 02:16Z"),
    "DevBeamAuc": ("+0.002", "LOG 02:16Z: roll_beam ROV auc neutral"),
    "DevShapePlan": ("+1.11", "LOG 23:00Z: shape log-odds planned"), "DevShapeReal": ("+0.59", "LOG 23:00Z: realised"),
    "DevColPlan": ("+4.57", "LOG 23:00Z: colour log-odds planned"), "DevColReal": ("+1.54", "LOG 23:00Z: realised"),
    "DevStandoffFrac": ("63\\,\\%", "LOG 23:00Z: 63 % of ASV goals are track standoffs"),
    "DevOffAxisPlan": ("10.7", "LOG 03:28Z qdec5: camera off-axis planned (deg)"),
    "DevOffAxisExec": ("25.7", "LOG 03:28Z qdec5: executed (deg)"),
    "DevInFovPlan": ("0.95", "LOG 03:28Z"), "DevInFovExec": ("0.69", "LOG 03:28Z"),
    "DevYawGap": ("19.4", "LOG 03:28Z: mean yaw gap (deg)"),
    "DevCloseCredPlan": ("3.89", "LOG 03:01Z qdec4c: rollout credits on focused close looks"),
    "DevCloseCredReal": ("1.81", "LOG 03:01Z qdec4c: realised along executed path"),
    "DevCamCountPlan": ("0.62", "LOG 03:01Z: camera counts planned (average)"),
    "DevCamCountReal": ("0.63", "LOG 03:01Z: realised"),
    "DevMartAsv": ("$-0.028$ [$-0.045$, $-0.011$]", "LOG 02:25Z: FM2 roll_mart vs F, ASV auc"),
    "DevMartRov": ("$-0.028$ [$-0.045$, $-0.012$]", "LOG 02:25Z: ROV auc"),
    "DevMartIdf": ("$-0.088$", "LOG 02:25Z: ASV IDF1"),
    "DevMartUnder": ("2.5", "LOG 02:16Z: roll_mart v1 flipped to 2.5x under-prediction"),
    "DevTrkDetOver": ("2.6", "LOG 01:51Z: track detections planned 2.6x realised"),
    "DevLosHern": ("$-0.016$ [$-0.027$, $-0.007$]", "LOG 01:29Z: ASV los isolation, hernandez auc"),
    "DevLosmixIdf": ("$+0.041$ [$+0.020$, $+0.062$]", "LOG 02:49Z: losmix filter, ASV lumen IDF1"),
    "DevLosmixHern": ("$+0.009$ [$+0.001$, $+0.018$]", "LOG 02:49Z: losmix filter, ASV hernandez auc"),
    "DevViewCands": ("$-0.013$ [$-0.019$, $-0.006$]", "LOG 02:15Z: view_cands ASV auc vs base"),
    "DevAltOneTracked": ("$-0.58$ [$-0.95$, $-0.22$]", "LOG 02:15Z: alt_mode 1 ROV targets tracked"),
    "DevLatLumen": ("24.0", "LOG 02:15Z: ASV detect->ID latency lumen (s)"),
    "DevLatStack": ("29.6", "LOG 02:15Z: stack (s)"),
    "DevLatDiff": ("$-5.6$ [$-8.9$, $-2.5$]", "LOG 02:15Z"),
    "DevAltStress": ("$+0.019$ [$+0.011$, $+0.028$]", "LOG 03:43Z: alt_mode 2 stress 64 pairs"),
    "DevAltDev": ("$+0.008$ [$+0.002$, $+0.015$]", "LOG 03:43Z: alt_mode 2 dev 0-31 x 2"),
    "DevAltLookHarbour": ("0.03", "LOG 03:43Z: best look above chance at c 2.19, 1.75 m"),
    "DevAltLookLow": ("0.56", "LOG 03:43Z: at 1.0 m"),
    "DevFlagsAsv": ("$+0.007$ [$+0.000$, $+0.015$]", "LOG 01:11Z: X11 vs flags off, ASV auc"),
    "DevFirstRepConf": ("0.43", "LOG 01:29Z: believed p_shape at first report (~35 m)"),
    "DevFirstRepTrue": ("0.42", "LOG 01:29Z: truth"),
    "DevFirstRepWrong": ("61\\,\\%", "LOG 00:27Z: wrong-classed at first report"),
    "DevChanceOld": ("4", "LOG 01:10Z: camera n_shape before the fix"),
    "DevChanceNew": ("7", "LOG 01:10Z: = the world class set"),
}


def PH(name):
    return "\\PH{%s}" % name


def fmt(x, nd="3", signed=False):
    if x is None or not np.isfinite(x):
        return None
    if float(f"{x:.{nd}f}") == 0.0:          # no "-0.000"
        x = 0.0
    s = f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    return s.replace("-", "$-$") if signed or x < 0 else s


def fmt_ci(lo, hi, nd="3"):
    return f"[{fmt(lo, nd, True)}, {fmt(hi, nd, True)}]"


def boot(d, n=4000, seed=0):
    """lumen/run/paired.py:boot (same RNG, resamples and percentiles)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ffloat(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


class Macros:
    def __init__(self):
        self.vals, self.src = {}, {}

    def set(self, name, val, src):
        assert re.fullmatch(r"[A-Za-z]+", name), name
        self.vals[name] = val
        self.src[name] = src

    def get(self, name):
        return self.vals.get(name)

    def tex(self, name):
        v = self.vals.get(name)
        return PH(name) if v is None else v

    def write(self, path):
        with open(path, "w") as fh:
            fh.write("% results_macros.tex -- GENERATED by make_results.py; do not edit. Sources: results_summary.json.\n")
            fh.write("% A red [name] in the PDF = that result's input file was missing when this was generated.\n")
            for k in sorted(self.vals):
                fh.write("\\newcommand{\\%s}{%s}\n" % (k, self.tex(k)))


# ------------------------------------------------------------------------------------------------ traces
N_IDF_CHECK = 20       # checkpoints for the area under ID-F1(t)


def idf1_curve(tr, e, d0, n_check=N_IDF_CHECK):
    """ID-F1 over [0, t_k] at n_check evenly spaced t_k (Ristani et al. 2016; same matching rule as
    lumen/metrics/hota.py:idf1: a frame counts for a (truth, track) pair when both are present, classes match and the
    distance is < d0; one global one-to-one assignment per prefix). Returns [n_check]."""
    from scipy.optimize import linear_sum_assignment
    T = tr["gt_alive"].shape[1]
    checks = set(np.unique(np.round(np.linspace(T / n_check, T, n_check)).astype(int) - 1))
    gmap, pmap, cnt, glen, plen, out = {}, {}, defaultdict(float), defaultdict(float), defaultdict(float), []
    for k in range(T):
        ga, pr = tr["gt_alive"][e, k], tr["pr_rep"][e, k]
        gi = [gmap.setdefault(int(i), len(gmap)) for i in tr["gt_id"][e, k][ga]]
        pi = [pmap.setdefault(int(i), len(pmap)) for i in tr["pr_id"][e, k][pr]]
        for i in gi:
            glen[i] += 1
        for i in pi:
            plen[i] += 1
        if gi and pi:
            gp, pp = tr["gt_pos"][e, k][ga], tr["pr_pos"][e, k][pr]
            gc, pc = tr["gt_cls"][e, k][ga], tr["pr_cls"][e, k][pr]
            dd = np.linalg.norm(gp[:, None] - pp[None], axis=-1)
            ok = (dd < d0) & np.all(gc[:, None] == pc[None], axis=-1)
            for a, b in zip(*np.nonzero(ok)):
                cnt[(gi[a], pi[b])] += 1
        if k in checks:
            NG, NP = len(gmap), len(pmap)
            if NG == 0 or NP == 0:
                out.append(0.0 if NG + NP else 1.0)
                continue
            m = np.zeros((NG, NP))
            for (a, b), v in cnt.items():
                m[a, b] = v
            r, c = linear_sum_assignment(-m)
            out.append(float(2 * m[r, c].sum() / (sum(glen.values()) + sum(plen.values()))))
    return np.array(out)


D0 = {"asv": 3.0, "rov": 1.5}        # lumen/run/batch.py D0 (HOTA / ID-F1 distance scale)
_TR_CACHE = {}


def trace_metrics(tr_dir, tag, domain, method):
    """{seed: dict(E=[T] cumulative energy, idf=[N_IDF_CHECK] ID-F1(t))} from results/tr/<tag>_<d>_<m>_c*.npz."""
    key = (tr_dir, tag, domain, method)
    if key in _TR_CACHE:
        return _TR_CACHE[key]
    out = {}
    need = ("gt_alive", "gt_id", "gt_pos", "gt_cls", "pr_rep", "pr_id", "pr_pos", "pr_cls", "energy", "seeds")
    for f in sorted(glob.glob(os.path.join(tr_dir, f"{tag}_{domain}_{method}_c*.npz"))):
        z = np.load(f)
        if not all(n in z.files for n in need):
            continue
        tr = {n: z[n] for n in need}
        for e, s in enumerate(tr["seeds"]):
            out[int(s)] = dict(E=np.asarray(tr["energy"][e], float), idf=idf1_curve(tr, e, D0[domain]))
    _TR_CACHE[key] = out
    return out


# ------------------------------------------------------------------------------------------------ main comparison
def load_main(results, pattern, domain, tr_dir=None):
    """-> {method: {(seed, stream): row}}, {method: [files]}, {(method, file): tag}"""
    rows, files = defaultdict(dict), defaultdict(list)
    for path in sorted(glob.glob(os.path.join(results, pattern.format(d=domain)))):
        if path.endswith("_curves.npz"):
            continue
        m = re.search(r"_k(\d+)", os.path.basename(path))
        tag = os.path.basename(path)[:-len(f"_{domain}.csv")]
        for r in csv.DictReader(open(path)):
            if r.get("domain", domain) != domain:
                continue
            if tr_dir and "auc_idf" not in r:          # area under ID-F1(t) from the traces, if copied back
                tm = trace_metrics(tr_dir, tag, domain, r["method"]).get(int(r["seed"]))
                if tm is not None:
                    r["auc_idf"] = float(tm["idf"].mean())
                    r["_idf_end_check"] = float(tm["idf"][-1])
            ko = r.get("key_offset") or (m.group(1) if m else "0")
            key = (int(r["seed"]), str(ko))
            if key in rows[r["method"]]:
                raise SystemExit(f"duplicate pair {key} for {r['method']} in {path}")
            rows[r["method"]][key] = r
            if path not in files[r["method"]]:
                files[r["method"]].append(path)
    return rows, files


def main_block(mac, results, pattern, summary, tr_dir=None):
    tables = {}
    for d in DOMAINS:
        D = DNAME[d]
        rows, files = load_main(results, pattern, d, tr_dir)
        chk = [abs(r["_idf_end_check"] - ffloat(r["IDF1"])) for R in rows.values() for r in R.values()
               if "_idf_end_check" in r]
        if chk:
            summary.setdefault("idf_check", {})[d] = dict(n=len(chk), max_abs_err_vs_csv_IDF1=max(chk))
        summary["main"][d] = {m: [os.path.relpath(f, ROOT) for f in fs] for m, fs in files.items()}
        lum = rows.get("lumen", {})
        seeds = sorted({s for m in rows.values() for (s, _) in m})
        streams = sorted({k for m in rows.values() for (_, k) in m})
        src = ";".join(os.path.basename(f) for fs in files.values() for f in fs) or "missing"
        mac.set(f"{D}NSeeds", str(len(seeds)) if seeds else None, src)
        mac.set(f"{D}NStreams", str(len(streams)) if streams else None, src)
        mac.set(f"{D}SeedRange", f"{seeds[0]}--{seeds[-1]}" if seeds else None, src)
        for m in METHODS:
            R = rows.get(m, {})
            for col, (suf, nd) in MAIN_METRICS.items():
                v = np.array([ffloat(r.get(col)) for r in R.values()]) if R else np.array([])
                ok = np.isfinite(v)
                val = fmt(float(v[ok].mean()), nd) if ok.sum() else None
                mac.set(f"{D}{MNAME[m]}{suf}", val, ";".join(os.path.basename(f) for f in files.get(m, [])) or "missing")
        npairs = {}
        for b in BASELINES:
            B = rows.get(b, {})
            keys = sorted(set(lum) & set(B))
            npairs[b] = len(keys)
            fsrc = ";".join(os.path.basename(f) for f in files.get("lumen", []) + files.get(b, [])) or "missing"
            for col, infix in DIFF_METRICS.items():
                nd = DIFF_FMT.get(col, "3")
                base = f"{D}Diff{MNAME[b]}{infix}"
                d_ = np.array([ffloat(lum[k].get(col)) - ffloat(B[k].get(col)) for k in keys]) if keys else np.array([])
                ok = np.isfinite(d_)
                if ok.sum() >= 2:
                    mu, lo, hi = boot(d_[ok])
                    mac.set(base, fmt(mu, nd, True), fsrc)
                    mac.set(base + "CI", fmt_ci(lo, hi, nd), fsrc)
                    mac.set(base + "Sig", "1" if (lo > 0 or hi < 0) else "0", fsrc)
                    if col == "auc":
                        mac.set(f"{D}Wins{MNAME[b]}", f"{int((d_[ok] > 0).sum())}/{int(ok.sum())}", fsrc)
                else:
                    mac.set(base, None, fsrc)
                    mac.set(base + "CI", None, fsrc)
                    mac.set(base + "Sig", None, fsrc)
                    if col == "auc":
                        mac.set(f"{D}Wins{MNAME[b]}", None, fsrc)
        np_ = sorted(set(npairs.values()))
        mac.set(f"{D}NPairs", str(np_[0]) if np_ and np_[0] > 0 else None,
                "pairs (seed x stream) common to lumen and each baseline; min over baselines")
        tables[d] = rows
    return tables


def write_main_table(mac, path):
    L = ["% GENERATED by make_results.py", "\\begin{tabular}{@{}l l c c c c c c l l@{}}", "\\toprule",
         " & method & AUC & AUC$_E$ & AUC$_{\\mathrm{ID}}$ & ID-F1 & E (Wh) & map cov. & "
         "$\\Delta$AUC [95\\,\\% CI], wins & $\\Delta$AUC$_E$ [95\\,\\% CI] \\\\"]
    for d in DOMAINS:
        D = DNAME[d]
        L.append("\\midrule")
        L.append("\\multirow{5}{*}{\\rotatebox{90}{%s}}" % d.upper())
        for m in METHODS:
            M = MNAME[m]
            cells = [mac.tex(f"{D}{M}{s_}") for s_ in ("AUC", "AUCE", "AUCIDF", "IDF", "E", "MapCov")]
            if m == "lumen":
                cells = ["\\textbf{%s}" % c if not c.startswith("\\PH") else c for c in cells]
                last = ["--", "--"]
            else:
                last = ["%s %s, %s" % (mac.tex(f"{D}Diff{M}"), mac.tex(f"{D}Diff{M}CI"), mac.tex(f"{D}Wins{M}")),
                        "%s %s" % (mac.tex(f"{D}Diff{M}AUCE"), mac.tex(f"{D}Diff{M}AUCECI"))]
            L.append(" & %s & %s \\\\" % (MLABEL[m], " & ".join(cells + last)))
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ anytime curves
def load_curves(results, pattern, domain, tr_dir):
    """-> {method: dict(q=[n, T] time curves, qe=[n, G] energy curves or None)} in pair order of the CSV rows."""
    out = {}
    for path in sorted(glob.glob(os.path.join(results, pattern.format(d=domain)))):
        if path.endswith("_curves.npz") or not path.endswith(".csv"):
            continue
        npz = path[:-4] + "_curves.npz"
        if not os.path.exists(npz):
            continue
        z = np.load(npz)
        rows = list(csv.DictReader(open(path)))
        tag = os.path.basename(path)[:-len(f"_{domain}.csv")]
        for m in z.files:
            q = np.asarray(z[m], float)
            seeds = [int(r["seed"]) for r in rows if r["method"] == m]
            if len(seeds) != q.shape[0]:
                print(f"  curves {os.path.basename(npz)}:{m}: {q.shape[0]} curves vs {len(seeds)} rows, skipped")
                continue
            # energy axis from traces, if they were copied back
            E = {s_: v["E"] for s_, v in trace_metrics(tr_dir, tag, domain, m).items()}
            qe = None
            if E and all(s in E for s in seeds):
                eb = np.linspace(0.0, E_BUDGET[domain], 201)
                qe = []
                for s, qq in zip(seeds, q):
                    Em = np.maximum.accumulate(E[s])
                    if len(Em) != len(qq):          # trace and curve sampled differently: resample on time fraction
                        Em = np.interp(np.linspace(0, 1, len(qq)), np.linspace(0, 1, len(Em)), Em)
                    qe.append(np.interp(eb, Em, qq, left=0.0, right=qq[-1]))
                qe = np.array(qe)
            d = out.setdefault(m, dict(q=[], qe=[], has_e=True))
            d["q"].append(q)
            if qe is None:
                d["has_e"] = False
            else:
                d["qe"].append(qe)
    for m, d in out.items():
        T = min(x.shape[1] for x in d["q"])
        d["q"] = np.concatenate([x[:, :T] for x in d["q"]])
        d["qe"] = np.concatenate(d["qe"]) if d["has_e"] and d["qe"] else None
    return out


def band(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    mb = x[idx].mean(1)
    return x.mean(0), np.percentile(mb, 2.5, axis=0), np.percentile(mb, 97.5, axis=0)


def anytime_figure(results, pattern, tr_dir, path, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5, "lines.linewidth": 1.0,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42})
    col = {"lumen": "#c2410c", "hernandez": "#2563eb", "stack": "#059669", "frontier": "#7c3aed", "lawn": "#6b7280"}
    fig, ax = plt.subplots(2, 2, figsize=(3.5, 2.9), constrained_layout=True)
    any_data = False
    for i, d in enumerate(DOMAINS):
        C = load_curves(results, pattern, d, tr_dir)
        summary["curves"][d] = {m: dict(n=int(v["q"].shape[0]), energy=v["qe"] is not None) for m, v in C.items()}
        for j, kind in enumerate(("q", "qe")):
            a = ax[i, j]
            drawn = False
            for m in METHODS[::-1]:
                if m not in C or C[m][kind] is None:
                    continue
                y = C[m][kind]
                w = max(1, y.shape[1] // 40)        # display smoothing: running mean over 2.5 % of the axis
                if w > 1:
                    ker = np.ones(w) / w
                    y = np.array([np.convolve(np.pad(r, (w - 1, 0), mode="edge"), ker, "valid") for r in y])
                mu, lo, hi = band(y)
                x = (np.arange(1, y.shape[1] + 1) / y.shape[1] * T_MAX[d] / 60.0 if kind == "q"
                     else np.linspace(0.0, E_BUDGET[d], y.shape[1]))
                a.fill_between(x, lo, hi, color=col[m], alpha=0.18, lw=0)
                a.plot(x, mu, color=col[m], lw=1.3 if m == "lumen" else 0.9, label=MLABEL[m])
                drawn = any_data = True
            if not drawn:
                a.text(0.5, 0.5, "missing input", transform=a.transAxes, ha="center", va="center", color="red")
            a.set_xlabel("mission time (min)" if kind == "q" else "energy spent (Wh)", labelpad=1)
            if j == 0:
                a.set_ylabel(f"{d.upper()}  class-aware HOTA", labelpad=1)
            a.spines[["top", "right"]].set_visible(False)
            a.set_ylim(bottom=0)
    h, l = ax[0, 0].get_legend_handles_labels()
    if h:
        fig.legend(h[::-1], l[::-1], loc="outside upper center", ncol=5, frameon=False, fontsize=6, handlelength=1.2,
                   columnspacing=0.8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return any_data


# ------------------------------------------------------------------------------------------------ stress suite
def stress_block(mac, results, pattern, path_tab, summary):
    L = ["% GENERATED by make_results.py", "\\begin{tabular}{@{}l c l l@{}}", "\\toprule",
         "family & lumen & $\\Delta$ scripted [CI] & $\\Delta$ GOSPA la. [CI] \\\\"]
    counts = {b: [0, 0, 0] for b in BASELINES}             # wins, losses, families compared
    counts_best = [0, 0, 0]
    nfam = 0
    for d in DOMAINS:
        fl = sorted(glob.glob(os.path.join(results, pattern.format(d=d))))
        summary["stress"][d] = [os.path.relpath(f, ROOT) for f in fl]
        R = defaultdict(dict)                              # (family, method) -> {seed: row}
        for f in fl:
            for r in csv.DictReader(open(f)):
                ko = r.get("key_offset", "0")
                R[(r["family"], r["method"])][(int(r["seed"]), ko)] = r
        fams = [f for f in STRESS_LABEL if f.startswith(d)]
        L.append("\\midrule")
        L.append("\\multicolumn{4}{@{}l}{\\emph{%s}} \\\\" % d.upper())
        for fam in fams:
            cells = []
            lum = R.get((fam, "lumen"), {})
            means = {}
            for m in METHODS:
                v = np.array([ffloat(r["auc"]) for r in R.get((fam, m), {}).values()])
                means[m] = float(np.nanmean(v)) if v.size else None
            diffs = {}
            for b in BASELINES:
                keys = sorted(set(lum) & set(R.get((fam, b), {})))
                if len(keys) >= 2:
                    dd = np.array([ffloat(lum[k]["auc"]) - ffloat(R[(fam, b)][k]["auc"]) for k in keys])
                    dd = dd[np.isfinite(dd)]
                    diffs[b] = boot(dd) + (len(dd),)
                    counts[b][2] += 1
                    counts[b][0] += diffs[b][1] > 0
                    counts[b][1] += diffs[b][2] < 0
            have = [b for b in BASELINES if means.get(b) is not None and b in diffs]
            if have:
                best = max(have, key=lambda b: means[b])
                mu, lo, hi, n = diffs[best]
                counts_best[2] += 1
                counts_best[0] += lo > 0
                counts_best[1] += hi < 0
                key = "Stress" + "".join(w.capitalize() for w in fam.split("_"))
                mac.set(key + "Best", MLABEL[best], f"stress {d}")
                mac.set(key + "DiffBest", fmt(mu, "3", True), f"stress {d}")
                mac.set(key + "DiffBestCI", fmt_ci(lo, hi), f"stress {d}")
                nfam += 1

            def cell(b):
                if b not in diffs:
                    return "--"
                mu, lo, hi, n = diffs[b]
                s = "%s %s" % (fmt(mu, "3", True), fmt_ci(lo, hi))
                return "\\textbf{%s}" % s if lo > 0 else ("\\underline{%s}" % s if hi < 0 else s)
            row = [STRESS_LABEL[fam]] + [fmt(means[m], "3") or "--" for m in ("lumen",)] + \
                  [cell("stack"), cell("hernandez")]
            L.append(" & ".join(row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path_tab, "w").write("\n".join(L) + "\n")
    src = "stress tables"
    ok = nfam > 0
    mac.set("StressNFam", str(nfam) if ok else None, src)
    for b in BASELINES:
        w, l_, n = counts[b]
        mac.set(f"StressWins{MNAME[b]}", str(w) if n else None, src)
        mac.set(f"StressLoss{MNAME[b]}", str(l_) if n else None, src)
    mac.set("StressWinsBest", str(counts_best[0]) if counts_best[2] else None, src)
    mac.set("StressLossBest", str(counts_best[1]) if counts_best[2] else None, src)
    mac.set("StressNSeeds", None, src)
    nseeds = set()
    for d in DOMAINS:
        for f in glob.glob(os.path.join(results, pattern.format(d=d))):
            nseeds |= {r["seed"] for r in csv.DictReader(open(f))}
    if nseeds:
        mac.set("StressNSeeds", str(len(nseeds)), src)


# ------------------------------------------------------------------------------------------------ teams
def camel(s):
    words = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
             "8": "Eight", "9": "Nine"}
    s = re.sub(r"\d", lambda m: "_" + words[m.group(0)] + "_", s)
    return "".join(w.capitalize() for w in re.split(r"[^A-Za-z]+", s) if w)


def teams_block(mac, results, pattern, path_tab, summary):
    fl = sorted(glob.glob(os.path.join(results, pattern)))
    summary["teams"] = [os.path.relpath(f, ROOT) for f in fl]
    rows = []
    for f in fl:
        rows += list(csv.DictReader(open(f)))
    L = ["% GENERATED by make_results.py", "\\begin{tabular}{@{}l c c r l@{}}", "\\toprule",
         "mode & AUC & ID-F1 & kbit & $\\Delta$AUC vs indep. [CI] \\\\"]
    if not rows:
        L += ["\\midrule", "\\multicolumn{5}{c}{\\PH{team results missing}} \\\\", "\\bottomrule", "\\end{tabular}"]
        open(path_tab, "w").write("\n".join(L) + "\n")
        mac.set("TeamNSeeds", None, "teams missing")
        return
    cfgk = lambda r: (r["roster"], r["chan"], r.get("n_sweeps", ""), r.get("kappa", ""), r.get("share_every", ""))
    G = defaultdict(lambda: defaultdict(dict))             # cfg -> mode -> seed -> row
    for r in rows:
        G[cfgk(r)][r["mode"]][int(r["seed"])] = r
    indep_any = defaultdict(dict)                          # roster -> seed -> indep row (fallback reference)
    for r in rows:
        if r["mode"] == "indep":
            indep_any[r["roster"]][int(r["seed"])] = r
    seeds_all = set()
    order = ["indep", "share", "sector", "voi", "joint"]
    for cfg in sorted(G):
        roster, chan = cfg[0], cfg[1]
        L.append("\\midrule")
        first = True
        ref = G[cfg].get("indep") or indep_any.get(roster, {})
        for mode in sorted(G[cfg], key=lambda x: order.index(x) if x in order else 99):
            S = G[cfg][mode]
            seeds_all |= set(S)
            mean = lambda c: float(np.nanmean([ffloat(r.get(c)) for r in S.values()]))
            key = "Team" + camel(roster) + camel(mode) + camel(chan)
            if cfg[2:] != G and len([c for c in G if c[:2] == cfg[:2]]) > 1:   # several configs of one roster/chan
                key += camel("sw%s k%s p%s" % cfg[2:])
            src = ";".join(os.path.basename(f) for f in fl)
            mac.set(key + "AUC", fmt(mean("auc"), "3"), src)
            mac.set(key + "IDF", fmt(mean("IDF1"), "3"), src)
            mac.set(key + "MapCov", fmt(mean("map_cov"), "2"), src)
            mac.set(key + "Kbit", fmt(mean("bits") / 1000.0, "1"), src)
            dcell = "--"
            if mode != "indep":
                ks = sorted(set(S) & set(ref))
                if len(ks) >= 2:
                    dd = np.array([ffloat(S[k]["auc"]) - ffloat(ref[k]["auc"]) for k in ks])
                    dd = dd[np.isfinite(dd)]
                    mu, lo, hi = boot(dd)
                    mac.set(key + "Diff", fmt(mu, "3", True), src)
                    mac.set(key + "DiffCI", fmt_ci(lo, hi), src)
                    mac.set(key + "Ratio", fmt(mean("auc") / max(np.nanmean([ffloat(ref[k]["auc"]) for k in ks]), 1e-9), "1"), src)
                    dcell = "%s %s" % (mac.tex(key + "Diff"), mac.tex(key + "DiffCI"))
                    if lo > 0:
                        dcell = "\\textbf{%s}" % dcell
            if first:
                L.append("\\multicolumn{5}{@{}l}{\\emph{%s, %s}} \\\\" % (ROSTER_LABEL.get(roster, roster.replace("_", " ")),
                                                                    CHAN_LABEL.get(chan, chan.replace("_", " "))))
            first = False
            L.append(" & ".join([MODE_LABEL.get(mode, mode), mac.tex(key + "AUC"), mac.tex(key + "IDF"),
                                 mac.tex(key + "Kbit"), dcell]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path_tab, "w").write("\n".join(L) + "\n")
    mac.set("TeamNSeeds", str(len(seeds_all)), "teams")
    summary["team_macros"] = sorted(k for k in mac.vals if k.startswith("Team"))


# ------------------------------------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--main", default="paper_{d}_*_k*_{d}.csv")
    ap.add_argument("--stress", default="stress_paper_{d}.csv")
    ap.add_argument("--teams", default="team_paper*.csv")
    ap.add_argument("--tr", default=None, help="trace dir (default <results>/tr)")
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--method_tag", default=None, help="git tag of the method (\\MethodTag)")
    a = ap.parse_args()
    tr_dir = a.tr or os.path.join(a.results, "tr")
    mac = Macros()
    summary = dict(inputs=dict(results=os.path.relpath(a.results, ROOT), main=a.main, stress=a.stress, teams=a.teams), main={}, curves={},
                   stress={}, teams=[])
    for k, (v, s) in {**SETUP, **EXTERNAL, **DEV}.items():
        mac.set(k, v, s)
    mac.set("MethodTag", ("\\texttt{%s}" % a.method_tag.replace("_", "\\_")) if a.method_tag else None, "--method_tag")
    main_block(mac, a.results, a.main, summary, tr_dir)
    # one seed range for the paper (both domains share the seed list in the final runs)
    rng = {mac.get(f"{DNAME[d]}SeedRange") for d in DOMAINS} - {None}
    mac.set("PaperSeeds", rng.pop() if len(rng) == 1 else None, "AsvSeedRange == RovSeedRange")
    write_main_table(mac, os.path.join(a.out, "tab_main.tex"))
    fig = os.path.join(a.out, "figs", "anytime_curves.pdf")
    if not anytime_figure(a.results, a.main, tr_dir, fig, summary) and os.path.exists(fig):
        os.remove(fig)                     # no data at all: main.tex shows its red placeholder box instead
    e_ok = all(v.get("energy") for d in summary["curves"].values() for v in d.values()) and any(summary["curves"].values())
    mac.set("CurvesEnergyNote", "" if e_ok else "\\PH{energy-axis curves need results/tr traces}", "curves")
    stress_block(mac, a.results, a.stress, os.path.join(a.out, "tab_stress.tex"), summary)
    teams_block(mac, a.results, a.teams, os.path.join(a.out, "tab_teams.tex"), summary)
    mac.write(os.path.join(a.out, "results_macros.tex"))
    summary["macros"] = {k: dict(value=mac.vals[k], source=mac.src[k]) for k in sorted(mac.vals)}
    json.dump(summary, open(os.path.join(a.out, "results_summary.json"), "w"), indent=1)
    miss = sorted(k for k, v in mac.vals.items() if v is None)
    print(f"macros {len(mac.vals)}, placeholders {len(miss)}")
    groups = defaultdict(list)
    for k in miss:
        groups[re.match(r"[A-Z][a-z]+", k).group(0)].append(k)
    for g, ks in sorted(groups.items()):
        print(f"  missing {g}: {len(ks)} ({', '.join(ks[:6])}{' ...' if len(ks) > 6 else ''})")


if __name__ == "__main__":
    main()
