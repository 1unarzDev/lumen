"""GATE-F2 metrics: per-band Kendall tau between tiers, key contrasts, radiance error vs optical depth."""
from __future__ import annotations

import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy.stats import kendalltau

from . import f0ref
from .cells import BANDS, CONFIG_NAMES, LATERAL

POWER_SCALES = [1.0, 0.1, 0.01]
SEP_CONFIGS = CONFIG_NAMES[:5]           # colo, lat0.5 .. lat3 (separation sweep)


def load_rows(dirs) -> list:
    rows = []
    for d in dirs:
        files = sorted(glob.glob(os.path.join(d, "*.jsonl"))) if os.path.isdir(d) else [d]
        for f in files:
            with open(f) as fh:
                rows += [json.loads(l) for l in fh if l.strip()]
    seen, out = set(), []
    for r in rows:
        k = (r["id"], r["config"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


_CAMP = {}


def _camp(band):
    if band not in _CAMP:
        from ..photometry import f0 as ph
        from .cells import band_inputs
        m, cam, light, tg, dom = band_inputs(band)
        _CAMP[band] = ph.camera_params(cam, dom.sim.get("ambient_e", 0.0))
    return _CAMP[band]


def tier_metrics(row: dict, tier: str, power_scale: float = 1.0) -> dict:
    camp = _camp(row["band"])
    if tier == "f0n":                      # F0 native split (env convention)
        n, b = row["f0"]["N_sig_native"] * power_scale, row["f0"]["B_native"] * power_scale
        npx = (row["geom"]["size"] * camp[3] / max(row["r"], 0.1)) ** 2
    else:
        q = row[tier]
        n, b, npx = f0ref.electrons(q["L_sig"], q["L_veil"], row["geom"], camp, power_scale)
    return f0ref.detect(n, b, camp, npx)


def _tau(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(kendalltau(a, b).statistic)


def _scenes(rows):
    sc = defaultdict(dict)
    for r in rows:
        sc[r["id"]][r["config"]] = r
    return sc


def analyze(rows: list, ref: str = "f2", tiers=("f0", "f0n", "f0_ss", "f2_ss")) -> dict:
    scenes = _scenes(rows)
    res = {}
    for band in BANDS:
        ids = [i for i in scenes if scenes[i] and next(iter(scenes[i].values()))["band"] == band]
        if not ids:
            continue
        B = {"n_scenes": 0, "n_retro": 0}
        main = [i for i in ids if next(iter(scenes[i].values()))["kind"] == "main"]
        retro = [i for i in ids if next(iter(scenes[i].values()))["kind"] == "retro"]
        B["n_scenes"], B["n_retro"] = len(main), len(retro)
        for tier in tiers:
            if not all(tier in r for i in main for r in scenes[i].values()):
                continue
            for metric in ("snr", "contrast"):
                taus, top1 = [], []
                for i in main:
                    cfg = [c for c in CONFIG_NAMES if c in scenes[i]]
                    a = [tier_metrics(scenes[i][c], tier)[metric] for c in cfg]
                    b = [tier_metrics(scenes[i][c], ref)[metric] for c in cfg]
                    taus.append(_tau(a, b))
                    top1.append(int(np.argmax(a) == np.argmax(b)))
                t = np.array(taus)
                t = t[np.isfinite(t)]
                B[f"tau_{metric}_{tier}"] = {"mean": float(t.mean()) if t.size else None,
                                             "median": float(np.median(t)) if t.size else None,
                                             "frac_ge_0.7": float((t >= 0.7).mean()) if t.size else None,
                                             "min": float(t.min()) if t.size else None,
                                             "top1": float(np.mean(top1))}
        # key contrasts (F0 image convention and native vs F2)
        for tier in ("f0", "f0n"):
            for metric in ("snr", "contrast"):
                kc = _key_contrasts(scenes, main, tier, ref, metric)
                B[f"key_{metric}_{tier}"] = kc
            if retro:
                B[f"retro_{tier}"] = _retro(scenes, retro, tier, ref)
        B["err"] = _errors(scenes, ids, ref)
        B["noise"] = {"median_rse_sig": float(np.median([r[ref]["rse_sig"] for i in ids for r in scenes[i].values()])),
                      "frac_rse_sig_gt_0.03": float(np.mean([r[ref]["rse_sig"] > 0.031 for i in ids
                                                             for r in scenes[i].values()])),
                      "median_rse_veil": float(np.median([r[ref]["rse_veil"] for i in ids
                                                          for r in scenes[i].values()])),
                      "sec_per_scene": float(np.mean([sum(r[ref]["sec"] + r.get("f2_ss", {}).get("sec", 0.0)
                                                          for r in scenes[i].values()) for i in ids]))}
        res[band] = B
    return res


def _sstar(sc, tier, metric, ps=1.0):
    v = [tier_metrics(sc[c], tier, ps)[metric] for c in SEP_CONFIGS]
    return int(np.argmax(v)), v


def _key_contrasts(scenes, ids, tier, ref, metric):
    sign_agree, pair_agree, s_exact, s_near, k11_f0, k11_f2, k11_agree, fwd_agree = [], [], [], [], [], [], [], []
    gains_f0, gains_f2 = [], []
    for i in ids:
        sc = scenes[i]
        if not all(c in sc for c in SEP_CONFIGS):
            continue
        k0, v0 = _sstar(sc, tier, metric)
        k2, v2 = _sstar(sc, ref, metric)
        g0, g2 = max(v0[1:]) / max(v0[0], 1e-300), max(v2[1:]) / max(v2[0], 1e-300)
        gains_f0.append(g0)
        gains_f2.append(g2)
        sign_agree.append(int((g0 > 1) == (g2 > 1)))
        pair_agree += [int((v0[j] > v0[0]) == (v2[j] > v2[0])) for j in range(1, 5)]
        s_exact.append(int(k0 == k2))
        s_near.append(int(abs(k0 - k2) <= 1))
        ks0 = {_sstar(sc, tier, metric, p)[0] for p in POWER_SCALES}
        ks2 = {_sstar(sc, ref, metric, p)[0] for p in POWER_SCALES}
        k11_f0.append(int(len(ks0) == 1))
        k11_f2.append(int(len(ks2) == 1))
        k11_agree.append(int((len(ks0) == 1) == (len(ks2) == 1)))
        if "fwd" in sc:
            f0b = tier_metrics(sc["fwd"], tier)[metric] > max(v0)
            f2b = tier_metrics(sc["fwd"], ref)[metric] > max(v2)
            fwd_agree.append(int(f0b == f2b))
    if not sign_agree:
        return {}
    return {"sep_gain_sign_agree": float(np.mean(sign_agree)),
            "frac_sep_wins_f0": float(np.mean(np.array(gains_f0) > 1)),
            "frac_sep_wins_f2": float(np.mean(np.array(gains_f2) > 1)),
            "median_gain_f0": float(np.median(gains_f0)), "median_gain_f2": float(np.median(gains_f2)),
            "pairwise_vs_colo_agree": float(np.mean(pair_agree)),
            "sstar_exact": float(np.mean(s_exact)), "sstar_within1": float(np.mean(s_near)),
            "k11_invariant_f0": float(np.mean(k11_f0)), "k11_invariant_f2": float(np.mean(k11_f2)),
            "k11_flag_agree": float(np.mean(k11_agree)),
            "fwd_beats_best_sep_agree": float(np.mean(fwd_agree)) if fwd_agree else None}


def _retro(scenes, ids, tier, ref):
    out = []
    for i in ids:
        sc = scenes[i]
        v0 = {c: tier_metrics(sc[c], tier)["snr"] for c in sc}
        v2 = {c: tier_metrics(sc[c], ref)["snr"] for c in sc}
        sep = [c for c in sc if c.startswith("lat")]
        s0 = v0["coax"] > max(v0[c] for c in sep)
        s2 = v2["coax"] > max(v2[c] for c in sep)
        out.append((s0, s2, _tau(list(v0.values()), list(v2.values()))))
    a = np.array(out, dtype=float)
    return {"n": len(out), "coax_wins_f0": float(a[:, 0].mean()), "coax_wins_f2": float(a[:, 1].mean()),
            "sign_agree": float((a[:, 0] == a[:, 1]).mean()), "tau_snr_mean": float(np.nanmean(a[:, 2]))}


TAU_BINS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.5]


def _errors(scenes, ids, ref):
    """log10(F2/F0) of signal and veil radiance by camera-target optical depth bin; separate for 'fwd'."""
    acc = defaultdict(lambda: defaultdict(list))
    for i in ids:
        for c, r in scenes[i].items():
            t = r["tau"]
            k = int(np.clip(np.searchsorted(TAU_BINS, t, side="right") - 1, 0, len(TAU_BINS) - 2))
            grp = "fwd" if c == "fwd" else ("retro" if r["kind"] == "retro" else "sep")
            key = f"{grp}:{TAU_BINS[k]}-{TAU_BINS[k + 1]}"
            f2, f0 = r[ref], r["f0"]
            for q in ("L_sig", "L_veil"):
                if f2[q] > 0 and f0[q] > 0:
                    acc[key][q].append(math.log10(f2[q] / f0[q]))
            if "f2_ss" in r and r["f2_ss"]["L_sig"] > 0:
                acc[key]["ms_sig"].append(math.log10(f2["L_sig"] / r["f2_ss"]["L_sig"]))
                if r["f2_ss"]["L_veil"] > 0:
                    acc[key]["ms_veil"].append(math.log10(f2["L_veil"] / r["f2_ss"]["L_veil"]))
            if "f0_ss" in r and "f2_ss" in r and r["f0_ss"]["L_veil"] > 0 and r["f2_ss"]["L_veil"] > 0:
                acc[key]["ss_veil_check"].append(math.log10(r["f2_ss"]["L_veil"] / r["f0_ss"]["L_veil"]))
                acc[key]["ss_sig_check"].append(math.log10(r["f2_ss"]["L_sig"] / r["f0_ss"]["L_sig"]))
    out = {}
    for key, d in sorted(acc.items()):
        out[key] = {q: {"n": len(v), "ratio_median": float(10 ** np.median(v)),
                        "ratio_p10": float(10 ** np.percentile(v, 10)),
                        "ratio_p90": float(10 ** np.percentile(v, 90))} for q, v in d.items()}
    return out


def format_report(res: dict) -> str:
    L = []
    for band, B in res.items():
        L.append(f"== {band}: {B['n_scenes']} scenes (+{B['n_retro']} retro); noise {B['noise']}")
        for k, v in B.items():
            if k.startswith("tau_"):
                L.append(f"  {k}: mean {v['mean']:.2f} median {v['median']:.2f} >=0.7 {v['frac_ge_0.7']:.2f} "
                         f"min {v['min']:.2f} top1 {v['top1']:.2f}")
            elif k.startswith("key_") or k.startswith("retro_"):
                L.append(f"  {k}: " + ", ".join(f"{a}={b:.2f}" if isinstance(b, float) else f"{a}={b}"
                                                for a, b in v.items()))
        for key, d in B["err"].items():
            L.append(f"  err {key}: " + "; ".join(
                f"{q} {v['ratio_median']:.2f} [{v['ratio_p10']:.2f},{v['ratio_p90']:.2f}] n{v['n']}"
                for q, v in d.items()))
    return "\n".join(L)
