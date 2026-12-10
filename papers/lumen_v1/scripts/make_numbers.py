#!/usr/bin/env python3
"""Number macros for the lumen paper from one snapshot of tools/final/analyze.py outputs.

    python papers/lumen_v1/scripts/make_numbers.py papers/lumen_v1/data/<name> [--out papers/lumen_v1/numbers.tex]
                                                   [--keys papers/lumen_v1/data/KEYS.md]

Writes numbers.tex: one line per value, `\\expandafter\\def\\csname nv@<key>\\endcsname{<value>}` (i.e. \\nv@<key>),
read in the text through \\nv{<key>} (numdefs.tex; an undefined key prints a red [key]). KEYS.md lists every key with
its value and source (file : JSON path / CSV row). Keys use only letters, digits, dots and hyphens: data names are
sanitised (`_`, `+`, `/`, spaces -> `-`; in regime cell values `.` -> `p`). Key scheme: see KEYS.md header.
Standard library only (numpy not needed).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)

DEC = {"auc": 3, "auc_e": 3, "HOTA": 3, "IDF1": 3, "q_end": 3, "auc_any_blind": 3, "map_cov": 3,
       "GOSPA": 2, "gospa_ms": 2, "gospa_end": 2, "gospa_blind": 2, "gospa_ms_blind": 2,
       "energy_wh": 1, "E": 1, "bits": 0}
AX_SHORT = {"ambient_lux": "lux", "vis_m": "vis", "c530": "c530"}

SCHEME = r"""
Key scheme (`<dom>` = asv | rov; `<arm>` = lumen | hernandez | stack | frontier | lawn | ...; `<met>` = analysis metric
name with `_` -> `-`, e.g. auc, auc-e, HOTA, IDF1, GOSPA, gospa-ms, energy-wh, q-end). Differences are signed so that
positive = lumen (or the upper rung / the mode / the variant) better, as in analyze.py. Decimals: auc/HOTA/IDF1/q_end/
map_cov 3, GOSPA family 2, energy 1. Signed values are written `$+$0.022` / `$-$0.004`; CIs `[$+$0.013, $+$0.031]`;
means and their CIs unsigned `0.080 [0.066, 0.097]`. Percent values carry no % sign. A NaN value is `--`.

- grid: `<dom>.nseeds`, `.nstreams`, `.npairs` (planned seed x stream rows), `.narms`; plan: `<dom>.seedlo`,
  `.seedhi` (inclusive), `.seedrange` (`5000--5255`), `.streams`; `nseeds-total`, `npairs-total`, `boot`,
  `missing-rows` (in dev outputs the grid keys are the seen grid and the plan keys are the committed PLAN's)
- paired lumen vs arm: `<dom>.<arm>.<met>.diff` (plain, `$-$` for negatives), `.sdiff` (always signed), `.lo`, `.hi`,
  `.ci`, `.wins` (`27/32`), `.nwins`, `.losses`, `.n` (seeds), `.imputed` (lumen+arm imputed rows), `.diffcc`, `.cicc`,
  `.ncc` (complete case), `.notrun` (yes/no)
- per-arm means (analysis.json ladder.means = fig_ladder + fig_home_gospa): `<dom>.<arm>.<met>.mean`, `.meanci`
  (`[lo, hi]`), `.meanfull` (`m [lo, hi]`), `.nimputed`
- ladder steps: `<dom>.step.<lower>-to-<upper>.<met>.diff|sdiff|ci|wins|n`
- illustrative episode: `<dom>.<arm>.illus.seed|stream|gain`
- failures: `<dom>.<arm>.fail.planned|present|missing|nan-auc|nan-any|outside`; `<dom>.fail.missing` (all arms)
- felt units: `<dom>.<arm>.correct-end` (2 dp), `.correct-end-ci`, `.found-end`, `.truth-end`, `.episodes`,
  `.missing-traces`, `.tracks-first-matched`, `.first-wrong`, `.frac-first-wrong` (percent int), `.wrong-resolved`,
  `.frac-wrong-resolved` (percent int), `.resolve-s-median`, `.resolve-s-p90`, `.ttcc-s-median` (s, 0 dp)
- minutes earlier: `<dom>.<who>-vs-<ref>.min-earlier` (mean curve, first touch; `never` if not reached),
  `.min-earlier-ci`, `.min-earlier-sus`, `.min-earlier-sus-ci`, `.boot-never`, `.boot-never-sus`, `.pairs`,
  `.pairs-reached`, `.pairs-never`, `.pairs-ref-zero`, `.min-before-end` (median), `.min-before-ref` (signed),
  `.mission-min`, `.ref-end-q`, `.who-end-q` (who/ref: lumen-vs-<arm> and <arm>-vs-lumen)
- auc_e budgets: `<dom>.<arm>.auc-e-x<f>.diff|sdiff|ci|wins|n|lumen|lumenci|base|baseci` with f = 0p5, 1, 2;
  `<dom>.ebudget-x<f>` (Wh)
- stress: `<dom>.stress.<family>.<arm>.<met>.mean|meanci|missing|n` and (arm != lumen) `.diff|sdiff|ci|wins`;
  `<dom>.stress.nfamilies` (family without its `<dom>_` prefix: asv_fog_dark -> fog-dark)
- team: `team.<roster>.<chan>.<mode>.<met>.mean|meanci`, `.missing`, `.n`, and (mode != indep)
  `team.<roster>.<chan>.<mode>.<met>.vs-indep.diff|sdiff|ci|wins` (chan empty -> `default`)
- ablation: `<dom>.abl.<method>.<variant>.<met>.mean|meanci` (met in auc, HOTA, IDF1, E) and (variant != full)
  `.vs-full.diff|sdiff|ci|wins|n` (variant - full, positive = variant better); `<dom>.abl.<method>.<variant>.n`,
  `.missing`, `<dom>.abl.<method>.full` (the full variant's key name)
- regime: `<dom>.reg.<cell>.<method>.<met>.mean|meanci|present|planned` and (method != lumen) `.diff|sdiff|ci|wins|n`
  with `<cell>` = axis-value pairs, e.g. `vis-1000-lux-0p001`, `c530-0p15-lux-0p1`; `<dom>.reg.ncells`
"""


def san(s):
    s = re.sub(r"[^A-Za-z0-9.\-]+", "-", str(s)).strip("-")
    return s or "none"


def mk(m):
    return san(m)          # metric name -> key part (auc_e -> auc-e)


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def num(x, nd):
    """plain number, negative with a typographic minus."""
    if not fin(x):
        return "--"
    s = f"{x:.{nd}f}"
    if s.startswith("-"):
        s = s[1:]
        return "$-$" + s if float(s) != 0 else s
    return s


def sgn(x, nd):
    if not fin(x):
        return "--"
    s = f"{abs(x):.{nd}f}"
    if float(s) == 0:
        return s                           # rounds to zero: no sign
    return ("$+$" if x > 0 else "$-$") + s


def ci_s(lo, hi, nd):
    if not (fin(lo) and fin(hi)):
        return "--"
    return f"[{sgn(lo, nd)}, {sgn(hi, nd)}]"


def ci_u(lo, hi, nd):
    if not (fin(lo) and fin(hi)):
        return "--"
    return f"[{num(lo, nd)}, {num(hi, nd)}]"


def pct(x):
    return "--" if not fin(x) else str(int(round(100 * x)))


def integer(x):
    if isinstance(x, bool):
        return "yes" if x else "no"
    return str(int(x)) if fin(x) else "--"


class Keys:
    def __init__(self):
        self.d = {}
        self.order = []
        self.clash = []

    def put(self, key, val, src):
        if not re.fullmatch(r"[A-Za-z0-9.\-]+", key):
            raise ValueError(f"bad key {key!r}")
        if key in self.d:
            if self.d[key][0] != val:
                self.clash.append((key, self.d[key], (val, src)))
            return
        self.d[key] = (val, src)
        self.order.append(key)


def read_csv(p):
    try:
        with open(p, newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def paired_keys(K, pre, r, nd, src, n=None):
    """r: analyze.py paired() dict (diff, lo, hi, wins, n_seeds, ...)."""
    K.put(pre + ".diff", num(r.get("diff"), nd), src + ".diff")
    K.put(pre + ".sdiff", sgn(r.get("diff"), nd), src + ".diff")
    K.put(pre + ".lo", sgn(r.get("lo"), nd), src + ".lo")
    K.put(pre + ".hi", sgn(r.get("hi"), nd), src + ".hi")
    K.put(pre + ".ci", ci_s(r.get("lo"), r.get("hi"), nd), src + ".lo/.hi")
    nn = r.get("n_seeds", n)
    if "wins" in r and nn is not None:
        K.put(pre + ".wins", f"{integer(r['wins'])}/{integer(nn)}", src + ".wins/.n_seeds")
        K.put(pre + ".nwins", integer(r["wins"]), src + ".wins")
    if nn is not None:
        K.put(pre + ".n", integer(nn), src + ".n_seeds")
    if "losses" in r:
        K.put(pre + ".losses", integer(r["losses"]), src + ".losses")
    if "imputed_lumen" in r:
        K.put(pre + ".imputed", integer(r["imputed_lumen"] + r.get("imputed_arm", 0)), src + ".imputed_lumen+imputed_arm")
    if "diff_cc" in r:
        K.put(pre + ".diffcc", num(r["diff_cc"], nd), src + ".diff_cc")
        K.put(pre + ".cicc", ci_s(r.get("lo_cc"), r.get("hi_cc"), nd), src + ".lo_cc/.hi_cc")
        K.put(pre + ".ncc", integer(r.get("n_seeds_cc")), src + ".n_seeds_cc")
    if "not_run" in r:
        K.put(pre + ".notrun", integer(bool(r["not_run"])), src + ".not_run")


def flat_paired(rec, prefix):
    """team/ablation records: {prefix: d, prefix_lo, prefix_hi, prefix_wins} -> paired dict."""
    return dict(diff=rec.get(prefix), lo=rec.get(prefix + "_lo"), hi=rec.get(prefix + "_hi"),
                wins=rec.get(prefix + "_wins"))


def mean_keys(K, pre, m, lo, hi, nd, src):
    K.put(pre + ".mean", num(m, nd), src)
    K.put(pre + ".meanci", ci_u(lo, hi, nd), src + " lo/hi")
    K.put(pre + ".meanfull", num(m, nd) + (" " + ci_u(lo, hi, nd) if fin(lo) and fin(hi) else ""), src + " mean/lo/hi")


def cell_key(cname):
    parts = []
    for kv in cname.split(","):
        if "=" not in kv:
            parts.append(san(kv))
            continue
        ax, v = (x.strip() for x in kv.split("=", 1))
        parts += [AX_SHORT.get(ax, san(ax)), v.replace(".", "p").replace("+", "").replace("-", "m")]
    return san("-".join(parts))


def build(data_dir):
    K = Keys()
    A = json.load(open(os.path.join(data_dir, "analysis.json")))
    J = "analysis.json:"
    dev = bool(A.get("dev"))
    plan = A.get("plan", {})
    K.put("boot", integer(A.get("boot")), J + "boot")
    K.put("missing-rows", integer(A.get("missing_rows")), J + "missing_rows")

    # ---------------- grid / plan
    tot_s = tot_p = 0
    doms = sorted(set(A.get("failures", {})) | set(A.get("paired", {})))
    for dom in doms:
        fails = A.get("failures", {}).get(dom, {})
        npairs = max((v.get("planned", 0) for v in fails.values()), default=0)
        ns_seen = max((r.get("n_seeds", 0) for arm in A.get("paired", {}).get(dom, {}).values() for r in arm.values()),
                      default=0)
        pl = plan.get("single", {}).get(dom)
        if pl and not dev:
            s0, s1 = pl["seeds"]
            nseeds, nstreams, src = s1 - s0, len(pl["streams"]), J + f"plan.single.{dom}"
            npairs = nseeds * nstreams
        else:
            nseeds = ns_seen
            nstreams = npairs // nseeds if nseeds else 0
            src = J + f"failures.{dom}.*.planned / paired.{dom}.*.*.n_seeds (dev: seen grid)"
        K.put(f"{dom}.nseeds", integer(nseeds), src)
        K.put(f"{dom}.nstreams", integer(nstreams), src)
        K.put(f"{dom}.npairs", integer(npairs), src)
        K.put(f"{dom}.narms", integer(len(fails)), J + f"failures.{dom}")
        tot_s += nseeds
        tot_p += npairs
        if pl:
            s0, s1 = pl["seeds"]
            K.put(f"{dom}.seedlo", str(s0), J + f"plan.single.{dom}.seeds[0]")
            K.put(f"{dom}.seedhi", str(s1 - 1), J + f"plan.single.{dom}.seeds[1]-1")
            K.put(f"{dom}.seedrange", f"{s0}--{s1 - 1}", J + f"plan.single.{dom}.seeds")
            K.put(f"{dom}.streams", ", ".join(str(x) for x in pl["streams"]), J + f"plan.single.{dom}.streams")
    K.put("nseeds-total", integer(tot_s), "sum of <dom>.nseeds")
    K.put("npairs-total", integer(tot_p), "sum of <dom>.npairs")

    # ---------------- paired contrasts
    for dom, arms in A.get("paired", {}).items():
        for arm, mets in arms.items():
            for met, r in mets.items():
                paired_keys(K, f"{dom}.{san(arm)}.{mk(met)}", r, DEC.get(met, 3), J + f"paired.{dom}.{arm}.{met}")

    # ---------------- per-arm means and ladder steps
    for dom, lad in A.get("ladder", {}).items():
        for arm, mets in lad.get("means", {}).items():
            for met, r in mets.items():
                pre, src = f"{dom}.{san(arm)}.{mk(met)}", J + f"ladder.{dom}.means.{arm}.{met}"
                mean_keys(K, pre, r.get("mean"), r.get("lo"), r.get("hi"), DEC.get(met, 3), src)
                K.put(pre + ".nimputed", integer(r.get("n_imputed")), src + ".n_imputed")
        for step, mets in lad.get("steps", {}).items():
            lo_a, hi_a = step.split("->")
            for met, r in mets.items():
                paired_keys(K, f"{dom}.step.{san(lo_a)}-to-{san(hi_a)}.{mk(met)}", r, DEC.get(met, 3),
                            J + f"ladder.{dom}.steps.{step}.{met}")

    # ---------------- illustrative episodes
    for dom, arms in A.get("illustrative", {}).items():
        for arm, r in arms.items():
            src = J + f"illustrative.{dom}.{arm}"
            K.put(f"{dom}.{san(arm)}.illus.seed", str(r.get("seed")), src + ".seed")
            st = str(r.get("stream", ""))[1:]
            K.put(f"{dom}.{san(arm)}.illus.stream", st if st.isdigit() else "default", src + ".stream")
            K.put(f"{dom}.{san(arm)}.illus.gain", sgn(r.get("episode_gain"), 3), src + ".episode_gain")

    # ---------------- failures
    for dom, arms in A.get("failures", {}).items():
        tot = 0
        for arm, r in arms.items():
            src = J + f"failures.{dom}.{arm}"
            for f, k in (("planned", "planned"), ("present", "present"), ("missing", "missing"),
                         ("nan_auc", "nan-auc"), ("nan_any", "nan-any"), ("outside_plan", "outside")):
                K.put(f"{dom}.{san(arm)}.fail.{k}", integer(r.get(f)), src + "." + f)
            tot += r.get("missing", 0)
        K.put(f"{dom}.fail.missing", integer(tot), J + f"failures.{dom}.*.missing (sum)")

    # ---------------- felt units
    for dom, dd in A.get("felt", {}).items():
        for arm, r in dd.items():
            if arm.startswith("_"):
                continue
            pre, src = f"{dom}.{san(arm)}", J + f"felt.{dom}.{arm}"
            K.put(pre + ".correct-end", num(r.get("correct_end"), 2), src + ".correct_end")
            K.put(pre + ".correct-end-ci", ci_u(r.get("correct_end_lo"), r.get("correct_end_hi"), 2),
                  src + ".correct_end_lo/hi")
            K.put(pre + ".found-end", num(r.get("found_end"), 2), src + ".found_end")
            K.put(pre + ".truth-end", num(r.get("truth_end"), 1), src + ".truth_end")
            for f, k in (("episodes", "episodes"), ("missing_traces", "missing-traces"),
                         ("tracks_matched_at_first_report", "tracks-first-matched"),
                         ("first_report_wrong_class", "first-wrong"), ("wrong_resolved", "wrong-resolved")):
                K.put(f"{pre}.{k}", integer(r.get(f)), f"{src}.{f}")
            K.put(pre + ".frac-first-wrong", pct(r.get("frac_first_wrong")), src + ".frac_first_wrong (x100)")
            K.put(pre + ".frac-wrong-resolved", pct(r.get("frac_wrong_resolved")), src + ".frac_wrong_resolved (x100)")
            for f in ("resolve_s_median", "resolve_s_p90", "ttcc_s_median"):
                K.put(f"{pre}.{mk(f)}", num(r.get(f), 0), f"{src}.{f}")
        for key in ("_minutes_earlier", "_minutes_earlier_reverse"):
            for arm, r in dd.get(key, {}).items():
                pre, src = f"{dom}.{san(r['who'])}-vs-{san(r['ref'])}", J + f"felt.{dom}.{key}.{arm}"
                never = lambda x: num(x, 1) if fin(x) else "never"
                K.put(pre + ".min-earlier", never(r.get("min_earlier_meancurve")), src + ".min_earlier_meancurve")
                K.put(pre + ".min-earlier-ci", ci_u(r.get("lo"), r.get("hi"), 1), src + ".lo/hi")
                K.put(pre + ".min-earlier-sus", never(r.get("min_earlier_sustained")), src + ".min_earlier_sustained")
                K.put(pre + ".min-earlier-sus-ci", ci_u(r.get("sus_lo"), r.get("sus_hi"), 1), src + ".sus_lo/hi")
                for f, k in (("boot_never", "boot-never"), ("boot_never_sustained", "boot-never-sus"),
                             ("pairs", "pairs"), ("seeds", "seeds"), ("pairs_reached", "pairs-reached"),
                             ("pairs_never", "pairs-never"), ("pairs_ref_zero", "pairs-ref-zero")):
                    K.put(f"{pre}.{k}", integer(r.get(f)), f"{src}.{f}")
                K.put(pre + ".min-before-end", num(r.get("min_before_end_median"), 1), src + ".min_before_end_median")
                K.put(pre + ".min-before-ref", sgn(r.get("min_before_ref_median"), 1), src + ".min_before_ref_median")
                K.put(pre + ".mission-min", num(r.get("mission_min"), 0), src + ".mission_min")
                K.put(pre + ".ref-end-q", num(r.get("ref_end_q"), 3), src + ".ref_end_q")
                K.put(pre + ".who-end-q", num(r.get("who_end_q"), 3), src + ".who_end_q")
        for arm, bud in dd.get("_auc_e_budget", {}).items():
            for kk, r in bud.items():
                f = kk.split("_x", 1)[1].replace(".", "p")
                pre, src = f"{dom}.{san(arm)}.auc-e-x{f}", J + f"felt.{dom}._auc_e_budget.{arm}.{kk}"
                paired_keys(K, pre, r, 3, src)
                K.put(pre + ".lumen", num(r.get("lumen"), 3), src + ".lumen")
                K.put(pre + ".lumenci", ci_u(r.get("lumen_lo"), r.get("lumen_hi"), 3), src + ".lumen_lo/hi")
                K.put(pre + ".base", num(r.get("baseline"), 3), src + ".baseline")
                K.put(pre + ".baseci", ci_u(r.get("baseline_lo"), r.get("baseline_hi"), 3), src + ".baseline_lo/hi")
                K.put(f"{dom}.ebudget-x{f}", num(r.get("budget_wh"), 0), src + ".budget_wh")

    # ---------------- stress
    for dom, fams in A.get("stress", {}).items():
        K.put(f"{dom}.stress.nfamilies", integer(len(fams)), J + f"stress.{dom}")
        for fam, arms in fams.items():
            for arm, mets in arms.items():
                for met, r in mets.items():
                    fk = fam[len(dom) + 1:] if fam.startswith(dom + "_") else fam      # asv_fog_dark -> fog-dark
                    nd, pre = DEC.get(met, 3), f"{dom}.stress.{san(fk)}.{san(arm)}.{mk(met)}"
                    src = J + f"stress.{dom}.{fam}.{arm}.{met}"
                    mean_keys(K, pre, r.get("mean"), r.get("lo"), r.get("hi"), nd, src)
                    K.put(pre + ".missing", integer(r.get("missing")), src + ".missing")
                    K.put(pre + ".n", integer(r.get("n")), src + ".n")
                    if "diff" in r:
                        paired_keys(K, pre, dict(diff=r["diff"], lo=r.get("diff_lo"), hi=r.get("diff_hi"),
                                                 wins=r.get("wins")), nd, src, n=r.get("n"))

    # ---------------- team
    TEAM_M = ("auc", "auc_e", "HOTA", "IDF1", "GOSPA", "energy_wh", "bits")
    for rc, modes in A.get("team", {}).items():
        ros, _, chan = rc.partition("/")
        for mode, r in modes.items():
            pre0, src0 = f"team.{san(ros)}.{san(chan) if chan else 'default'}.{san(mode)}", J + f"team.{rc}.{mode}"
            K.put(pre0 + ".n", integer(r.get("n")), src0 + ".n")
            K.put(pre0 + ".missing", integer(r.get("missing")), src0 + ".missing")
            for met in TEAM_M:
                if met not in r:
                    continue
                nd = DEC.get(met, 3)
                mean_keys(K, f"{pre0}.{mk(met)}", r[met], r.get(met + "_lo"), r.get(met + "_hi"), nd, f"{src0}.{met}")
                for kk in [k for k in r if k.startswith(met + "_vs_") and k.count("_vs_") == 1
                           and not k.endswith(("_lo", "_hi", "_wins"))]:
                    ref = kk.split("_vs_", 1)[1]
                    paired_keys(K, f"{pre0}.{mk(met)}.vs-{san(ref)}", flat_paired(r, kk), nd, f"{src0}.{kk}",
                                n=r.get("n"))

    # ---------------- ablation
    for dom, meths in A.get("ablation", {}).items():
        for meth, vars_ in meths.items():
            for var, r in vars_.items():
                pre0, src0 = f"{dom}.abl.{san(meth)}.{san(var)}", J + f"ablation.{dom}.{meth}.{var}"
                K.put(f"{dom}.abl.{san(meth)}.full", san(r.get("full", "")), src0 + ".full")
                K.put(pre0 + ".n", integer(r.get("n_seeds")), src0 + ".n_seeds")
                K.put(pre0 + ".missing", integer(r.get("missing")), src0 + ".missing")
                for met in ("auc", "HOTA", "IDF1", "E"):
                    if met not in r:
                        continue
                    nd = DEC.get(met, 3)
                    mean_keys(K, f"{pre0}.{mk(met)}", r[met], r.get(met + "_lo"), r.get(met + "_hi"), nd, f"{src0}.{met}")
                    if met + "_vs_full" in r:
                        paired_keys(K, f"{pre0}.{mk(met)}.vs-full", flat_paired(r, met + "_vs_full"), nd,
                                    f"{src0}.{met}_vs_full", n=r.get("n_seeds"))

    # ---------------- regime
    for dom, cells in A.get("regime", {}).items():
        K.put(f"{dom}.reg.ncells", integer(len(cells)), J + f"regime.{dom} (cells with rows)")
        for cname, meths in cells.items():
            ck = cell_key(cname)
            for meth, mets in meths.items():
                for met, r in mets.items():
                    nd, pre = DEC.get(met, 3), f"{dom}.reg.{ck}.{san(meth)}.{mk(met)}"
                    src = J + f"regime.{dom}.[{cname}].{meth}.{met}"
                    mean_keys(K, pre, r.get("mean"), r.get("lo"), r.get("hi"), nd, src)
                    K.put(pre + ".present", integer(r.get("present")), src + ".present")
                    K.put(pre + ".planned", integer(r.get("planned")), src + ".planned")
                    if "diff" in r:
                        paired_keys(K, pre, dict(diff=r["diff"], lo=r.get("diff_lo"), hi=r.get("diff_hi"),
                                                 wins=r.get("wins"), n_seeds=r.get("n_seeds")), nd, src)

    # ---------------- cross-check against the figure CSVs (fig_paired must agree with analysis.json)
    for row in read_csv(os.path.join(data_dir, "fig_paired.csv")):
        k = f"{row['domain']}.{san(row['arm'])}.{mk(row['metric'])}.diff"
        try:
            v = float(row["diff"])
        except ValueError:
            continue
        if k in K.d and K.d[k][0] != num(v, DEC.get(row["metric"], 3)):
            print(f"WARNING fig_paired.csv disagrees with analysis.json on {k}: {K.d[k][0]} vs {v}")
    return K, A


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--out", default=os.path.join(PAPER, "numbers.tex"))
    ap.add_argument("--keys", default=os.path.join(PAPER, "data", "KEYS.md"))
    a = ap.parse_args()
    dd = os.path.abspath(a.data_dir)
    if not os.path.isfile(os.path.join(dd, "analysis.json")):
        print(f"ERROR: {dd}/analysis.json not found")
        return 1
    K, A = build(dd)
    for key, old, new in K.clash:
        print(f"WARNING key clash after sanitising: {key}: kept {old[0]!r} ({old[1]}), dropped {new[0]!r} ({new[1]})")
    rel = os.path.relpath(dd, PAPER)
    hdr = [f"% numbers.tex -- GENERATED by scripts/make_numbers.py from {rel}; do not edit.",
           f"% {len(K.order)} keys; dev={A.get('dev')}; see data/KEYS.md. Read with \\nv{{key}} (numdefs.tex)."]
    body = [f"\\expandafter\\def\\csname nv@{k}\\endcsname{{{K.d[k][0]}}}" for k in K.order]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(hdr + body) + "\n")
    md = [f"# Number keys ({len(K.order)})", "", f"Generated by `scripts/make_numbers.py` from `{rel}` "
          f"(analysis dev={A.get('dev')}). Use `\\nv{{<key>}}` in LaTeX; an undefined key prints red `[key]`.",
          SCHEME, "| key | value | source |", "|---|---|---|"]
    md += [f"| `{k}` | {K.d[k][0].replace('|', '/')} | {K.d[k][1].replace('|', '/')} |" for k in K.order]
    os.makedirs(os.path.dirname(os.path.abspath(a.keys)), exist_ok=True)
    with open(a.keys, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {a.out} ({len(K.order)} keys) and {a.keys}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
