"""Re-time MVE-0 eval plans from measured cluster wall time (tune_base / tune_arms / gate results).

  measure : per-episode wall_s from mve0_rows*.csv (each row carries the episode's own wall_s) + per-job overhead
            (lum_run_s - sum(wall_s): scene builds and occlusion indices) -> mve0_est_measured.json
            keys: by_cell_arm (cell_id|arm -> mean s/episode), cell_factor (cell's measured/old-estimate ratio, used
            for arms never run in tune: joint_*, oracle), overhead (per map class: s per episode, s per distinct scene
            per job), by_arm_map (drop-in format for mve0.est_episode, measured means + per-episode overhead).
  rescale : eval plan (mve0 plan --stage eval [--estimate-only]) -> same plan with est_s from the measured model,
            units re-split by seed slice and re-packed so every job's estimate is within [min, max] minutes.
            run_job already runs eval units on their explicit `seeds` list, so seed slicing needs no runner change.
  report  : calibration tables (stdout + retime/calibration.json).

usage:
  python tools/retime.py measure --runs DIR [DIR ...] [--gate DIR ...] --out lumen/experiments/mve0_est_measured.json
  python tools/retime.py rescale --plan P4_raw.json --est lumen/experiments/mve0_est_measured.json --out P4.json
  python tools/retime.py report --est lumen/experiments/mve0_est_measured.json [--plan P4_rescaled.json]
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_EST = os.path.join(HERE, "..", "lumen", "experiments", "mve0_est.json")
COLS = ("cell_id", "tune_group", "arm", "band", "panel", "map_m", "h", "occ", "gen", "config_id", "seed", "wall_s",
        "stage")
UNMEASURED_SAFETY = 1.25       # arms predicted from the cell factor (never run in tune) get this extra margin
FROZEN_SAFETY = 1.15           # frozen-config means rest on 16 / M episodes per cell (heavy tail): small margin
MIN_FROZEN_N = 4               # fewer frozen-config episodes in a cell -> use the group's frozen-config mean


def load_tuned(roots):
    """group|arm -> best tuned record over every tuned_job*.json (min score, as mve0.load_tuned)."""
    out = {}
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "tuned_job*.json"), recursive=True)):
            for k, v in json.load(open(p)).items():
                if k not in out or v["score"] < out[k]["score"]:
                    out[k] = v
    return out


def mc_of(map_m, h) -> str:
    return f"{int(float(map_m))}x{float(h):.1f}"


def job_dirs(roots):
    """(job dir, metrics.json or None, rows csv) for every job with rows (in-progress jobs have no metrics)."""
    seen = set()
    for root in roots:
        for rp in sorted(glob.glob(os.path.join(root, "**", "mve0_rows_job*.csv"), recursive=True)):
            d = os.path.dirname(rp)
            if os.path.basename(d) == "artifacts":
                d = os.path.dirname(d)
            if d in seen:
                continue
            seen.add(d)
            mp = os.path.join(d, "metrics.json")
            yield d, (mp if os.path.exists(mp) else None), rp


def load(roots):
    """-> episode rows (dicts with COLS) and per-job records."""
    eps, jobs = [], []
    for d, mpath, rpath in job_dirs(roots):
        m = json.load(open(mpath)) if mpath else {}
        jr = []
        with open(rpath) as f:
            for r in csv.DictReader(f):
                jr.append({k: r.get(k) for k in COLS})
        for r in jr:
            r["wall_s"] = float(r["wall_s"])
            r["mc"] = mc_of(r["map_m"], r["h"])
        eps += jr
        run = m.get("lum_run_s") or m.get("mve0_wall_s")
        if run is None:
            continue
        mcs = collections.Counter(r["mc"] for r in jr)
        scenes = collections.Counter(r["mc"] for r in {(r["cell_id"], r["seed"], r["mc"]): r for r in jr}.values())
        jobs.append(dict(job=os.path.basename(d), run_s=float(run), est_s=float(m.get("mve0_est_s") or 0),
                         sum_wall=sum(r["wall_s"] for r in jr), n_eps=dict(mcs), n_scenes=dict(scenes),
                         units=int(m.get("mve0_units") or 0), arms=sorted({r["arm"] for r in jr}),
                         keys=sorted({(r["arm"], r["panel"], r["mc"], r["band"]) for r in jr})))
    return eps, jobs


def fit_overhead(jobs, mcs):
    """overhead_s = sum_mc a_mc * n_eps_mc + b_mc * n_scenes_mc (least squares, clipped >= 0)."""
    X, y = [], []
    for j in jobs:
        X.append([j["n_eps"].get(m, 0) for m in mcs] + [j["n_scenes"].get(m, 0) for m in mcs])
        y.append(max(j["run_s"] - j["sum_wall"], 0.0))
    X, y = np.array(X, float), np.array(y, float)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    coef = np.clip(coef, 0, None)
    # refit the free coefficients after clipping (simple one-pass)
    keep = coef > 0
    if keep.any():
        c2 = np.linalg.lstsq(X[:, keep], y, rcond=None)[0]
        coef[keep] = np.clip(c2, 0, None)
    n = len(mcs)
    return {m: dict(per_episode_s=float(coef[i]), per_scene_s=float(coef[n + i])) for i, m in enumerate(mcs)}


def measure(a):
    eps, jobs = load(a.runs + (a.gate or []))
    old = json.load(open(OLD_EST))["by_arm_map"]
    mcs = sorted({r["mc"] for r in eps})
    ov = fit_overhead(jobs, mcs)
    ov_fit = json.loads(json.dumps(ov))
    # eval units run >= 30 seeds of one cell, more than the scene cache holds (4 scenes of 80 m / 40 m h0.5, 16 of
    # 40 m h1.0), so every eval episode rebuilds its scene; tune of 40 m h1.0 hit the cache, so floor its per-episode
    # build cost at the 80 m cost scaled by grid cells (1600 / 6400)
    if "40x1.0" in ov and "80x1.0" in ov:
        ov["40x1.0"]["per_episode_s"] = max(ov["40x1.0"]["per_episode_s"], 0.25 * ov["80x1.0"]["per_episode_s"])
    by_ca, cell_info, by_amap = collections.defaultdict(list), {}, collections.defaultdict(list)
    for r in eps:
        by_ca[(r["cell_id"], r["arm"])].append(r["wall_s"])
        by_amap[f"{r['arm']}|{r['mc']}"].append(r["wall_s"])
        cell_info[r["cell_id"]] = dict(panel=r["panel"], band=r["band"], mc=r["mc"], gen=r["gen"], occ=r["occ"],
                                       group=r["tune_group"])
    # frozen config: eval runs each arm with its tuned config only; tune ran all configs, whose cost differs
    # up to 10x (e.g. cue_index kappa 0.5 vs 4). Config 0 of a freed arm is skipped in tune (= base config):
    # use the cell's frozen headlamp_frontier rows x the arm/headlamp all-config cost ratio.
    tuned = load_tuned(a.runs)
    fz_cell, fz_group = collections.defaultdict(list), collections.defaultdict(list)
    for r in eps:
        t = tuned.get(f"{r['tune_group']}|{r['arm']}")
        if t is not None and int(r["config_id"]) == int(t["config_id"]):
            fz_cell[(r["cell_id"], r["arm"])].append(r["wall_s"])
            fz_group[(r["tune_group"], r["arm"])].append(r["wall_s"])
    for k, t in tuned.items():
        g, arm = k.rsplit("|", 1)
        if arm != "headlamp_frontier" and int(t["config_id"]) == 0:
            # base config under the arm's policy: headlamp frozen rows x the arm's per-episode cost ratio in the cell
            gr = []
            for c, i in cell_info.items():
                if i["group"] == g and (c, "headlamp_frontier") in fz_cell and (c, arm) in by_ca:
                    f = float(np.mean(by_ca[(c, arm)]) / max(np.mean(by_ca[(c, "headlamp_frontier")]), 1e-6))
                    fz_cell[(c, arm)] = [w * f for w in fz_cell[(c, "headlamp_frontier")]]
                    gr += fz_cell[(c, arm)]
            fz_group[(g, arm)] = gr
    frozen = {}
    for (c, arm) in by_ca:
        v = fz_cell.get((c, arm), [])
        src = "cell"
        if len(v) < MIN_FROZEN_N:
            v, src = fz_group.get((cell_info[c]["group"], arm), []), "group"
        if v:
            frozen[f"{c}|{arm}"] = dict(mean=float(np.mean(v)), n=len(v), src=src)
    cell_arm = {}
    for (c, arm), v in by_ca.items():
        v = np.array(v)
        cell_arm[f"{c}|{arm}"] = dict(mean=float(v.mean()), p90=float(np.percentile(v, 90)), max=float(v.max()),
                                      n=int(v.size))
    # cell factor: geometric mean of measured / old-estimate over the arms measured in the cell
    logs = collections.defaultdict(list)
    for (c, arm), v in by_ca.items():
        k = f"{arm}|{cell_info[c]['mc']}"
        if k in old:
            fm = frozen.get(f"{c}|{arm}", {}).get("mean", float(np.mean(v)))
            logs[c].append(math.log(fm / old[k]))
    cell_factor = {c: float(math.exp(np.mean(v))) for c, v in logs.items()}
    # leave-one-arm-out check of the cell-factor predictor (how well it predicts an arm the cell never ran)
    loo = []
    for (c, arm), v in by_ca.items():
        k = f"{arm}|{cell_info[c]['mc']}"
        others = [math.log(np.mean(by_ca[(c, b)]) / old[f"{b}|{cell_info[c]['mc']}"]) for (cc, b) in by_ca
                  if cc == c and b != arm and f"{b}|{cell_info[c]['mc']}" in old]
        if k in old and others:
            loo.append(np.mean(v) / (old[k] * math.exp(np.mean(others))))
    mc_factor = {}
    for m in mcs:
        fs = [f for c, f in cell_factor.items() if cell_info[c]["mc"] == m]
        mc_factor[m] = float(np.median(fs)) if fs else 1.0
    by_arm_map = {k: float(np.mean(v)) + ov[k.split("|")[1]]["per_episode_s"] + ov[k.split("|")[1]]["per_scene_s"]
                  for k, v in by_amap.items()}
    for k, v in old.items():            # arms not measured: old estimate x median cell factor of the map class
        if k not in by_arm_map:
            m = k.split("|")[1]
            by_arm_map[k] = float(v * mc_factor.get(m, 1.0) * UNMEASURED_SAFETY) + ov.get(m, {}).get(
                "per_episode_s", 0) + ov.get(m, {}).get("per_scene_s", 0)
    out = dict(by_arm_map=by_arm_map, n_by_arm_map={k: len(v) for k, v in by_amap.items()},
               map_factor=json.load(open(OLD_EST)).get("map_factor", {}),
               by_cell_arm=cell_arm, by_cell_arm_frozen=frozen, frozen_safety=FROZEN_SAFETY,
               n_tuned_records=len(tuned), cell_factor=cell_factor, mc_factor=mc_factor, cell_info=cell_info,
               overhead=ov, overhead_fit=ov_fit, old_by_arm_map=old, unmeasured_safety=UNMEASURED_SAFETY,
               loo_ratio_pct={str(p): float(np.percentile(loo, p)) for p in (10, 25, 50, 75, 90, 99)} if loo else {},
               jobs=[{k: v for k, v in j.items() if k != "keys"} for j in jobs],
               job_keys={j["job"]: [list(k) for k in j["keys"]] for j in jobs},
               source=[os.path.abspath(r) for r in a.runs + (a.gate or [])],
               assumption="by_arm_map/by_cell_arm: mean measured cluster episode wall_s (all tune configs); "
                          "overhead fit: job lum_run_s - sum(wall_s) = per-episode scene build + per-distinct-scene "
                          "occlusion indices, by map class; by_arm_map includes both overhead terms per episode "
                          "(conservative drop-in for mve0.est_episode)",
               created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    # backtest: model prediction of every measured job vs its real wall time
    bt = []
    for j in jobs:
        bt.append(j["run_s"] / max(predict_job_from_rows(j, dict(overhead=ov_fit)), 1.0))
    out["backtest_run_over_model_pct"] = {str(p): float(np.percentile(bt, p)) for p in (1, 10, 50, 90, 99, 100)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(dict(n_episodes=len(eps), n_jobs=len(jobs), n_cell_arm=len(cell_arm), overhead=ov,
                          mc_factor=mc_factor, loo_ratio_pct=out["loo_ratio_pct"],
                          backtest_run_over_model_pct=out["backtest_run_over_model_pct"]), indent=1))


def predict_job_from_rows(j, est):
    """In-sample model of a measured job: sum of its episodes' wall (exact) + fitted overhead."""
    s = j["sum_wall"]
    for m, n in j["n_eps"].items():
        s += n * est["overhead"][m]["per_episode_s"]
    for m, n in j["n_scenes"].items():
        s += n * est["overhead"][m]["per_scene_s"]
    return s


# ----------------------------------------------------------------------------------------------------------
def ep_wall(est, cell_id, cell, arm):
    """(mean wall s per episode, source) for (cell, arm), excluding overhead."""
    k = f"{cell_id}|{arm}"
    if k in est.get("by_cell_arm_frozen", {}):
        return est["by_cell_arm_frozen"][k]["mean"] * est["frozen_safety"], "frozen_" + est["by_cell_arm_frozen"][k]["src"]
    if k in est["by_cell_arm"]:
        return est["by_cell_arm"][k]["mean"], "cell_arm"
    m = mc_of(cell["map_m"], cell["h"])
    old = est["old_by_arm_map"].get(f"{arm}|{m}")
    jr = est["by_cell_arm"].get(f"{cell_id}|joint_rh")
    if arm.startswith("joint_minus_") and jr and old and est["old_by_arm_map"].get(f"joint_rh|{m}"):
        # gate stage measured joint_rh with frozen params in this cell: leave-one-out arms scale from it
        return jr["mean"] * old / est["old_by_arm_map"][f"joint_rh|{m}"] * est["unmeasured_safety"], "joint_rh_scaled"
    if old is None:
        return est["by_arm_map"].get(f"{arm}|{m}", 30.0), "arm_map"
    f = est["cell_factor"].get(cell_id, est["mc_factor"].get(m, 1.0))
    return old * f * est["unmeasured_safety"], "cell_factor" if cell_id in est["cell_factor"] else "mc_factor"


def job_seconds(units, cells, est):
    s, scenes = 0.0, set()
    for u in units:
        c = cells[u["cell_id"]]
        m = mc_of(c["map_m"], c["h"])
        s += len(u["seeds"]) * (u["_per"] + est["overhead"][m]["per_episode_s"])
        for sd in u["seeds"]:
            scenes.add((u["cell_id"], sd, m))
    for (_, _, m) in scenes:
        s += est["overhead"][m]["per_scene_s"]
    return s


def rescale(a):
    plan = json.load(open(a.plan))
    est = json.load(open(a.est))
    cells = plan["cells"]
    target, cap, floor = a.target_min * 60, a.max_min * 60, a.min_min * 60
    seeds_meta = plan["jobs"][0]["seeds"] if plan["jobs"] else {}
    # merge back to whole (cell, arm) units, then re-split on the measured model
    whole = collections.OrderedDict()
    for j in plan["jobs"]:
        for u in j["units"]:
            assert u["stage"] == "eval", "rescale handles eval plans only"
            k = (u["cell_id"], u["arm"])
            if k not in whole:
                whole[k] = dict(u, seeds=[])
            whole[k]["seeds"] += list(u["seeds"])
    units, src = [], collections.Counter()
    for (cid, arm), u in whole.items():
        per, s = ep_wall(est, cid, cells[cid], arm)
        src[s] += 1
        seeds = sorted(set(u["seeds"]))
        tot = job_seconds([dict(u, seeds=seeds, _per=per)], cells, est)
        k = max(1, int(math.ceil(tot / target)))
        sl = int(math.ceil(len(seeds) / k))
        for i in range(0, len(seeds), sl):
            uu = dict(u, seeds=seeds[i:i + sl], key=f"{cid}|{arm}|{i}", _per=per, _src=s)
            uu["est_s"] = job_seconds([uu], cells, est)
            units.append(uu)
    # pack: cell-major (same-cell units share scenes / occlusion indices), sequential fill to target, never > cap
    units.sort(key=lambda u: (u["cell_id"], int(u["key"].rsplit("|", 1)[1]), u["arm"]))
    jobs, cur = [], []
    for u in units:
        if cur and job_seconds(cur + [u], cells, est) > target:
            jobs.append(cur)
            cur = []
        cur.append(u)
    if cur:
        jobs.append(cur)
    # merge short jobs into a neighbour when the result stays within cap
    merged = []
    for j in jobs:
        if merged and (job_seconds(j, cells, est) < floor or job_seconds(merged[-1], cells, est) < floor) \
                and job_seconds(merged[-1] + j, cells, est) <= cap:
            merged[-1] = merged[-1] + j
        else:
            merged.append(j)
    out_jobs = []
    for i, j in enumerate(merged):
        es = job_seconds(j, cells, est)
        out_jobs.append(dict(units=[{k: v for k, v in u.items() if not k.startswith("_")} for u in j],
                             est_s=es, job=i, seeds=seeds_meta))
    plan["jobs"] = out_jobs
    ests = np.array([j["est_s"] for j in out_jobs])
    meta = plan["meta"]
    meta["retime"] = dict(est_file=os.path.abspath(a.est), target_min=a.target_min, max_min=a.max_min,
                          min_min=a.min_min, unit_sources=dict(src), orig_n_jobs=meta.get("n_jobs"),
                          orig_est_cpu_h=meta.get("est_cpu_h"), orig_max_job_s=meta.get("max_job_s"),
                          created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    meta.update(n_units=len(units), n_jobs=len(out_jobs), est_cpu_h=float(ests.sum() / 3600),
                max_job_s=float(ests.max()), min_job_s=float(ests.min()),
                n_episodes=sum(len(u["seeds"]) for u in units),
                est_source=os.path.abspath(a.est))
    json.dump(plan, open(a.out, "w"), default=str)
    print(json.dumps(dict(meta["retime"], n_jobs=len(out_jobs), n_units=len(units), est_cpu_h=meta["est_cpu_h"],
                          job_min_pct={str(p): float(np.percentile(ests, p) / 60) for p in (0, 1, 10, 50, 90, 99, 100)},
                          n_over_cap=int((ests > cap).sum()), n_under_floor=int((ests < floor).sum())), indent=1))


# ----------------------------------------------------------------------------------------------------------
def report(a):
    est = json.load(open(a.est))
    old = est["old_by_arm_map"]
    ci = est["cell_info"]
    # (arm, panel, map, band) measured vs old estimate
    agg = collections.defaultdict(lambda: [0.0, 0])
    for k, v in est["by_cell_arm"].items():
        c, arm = k.split("|", 1)
        i = ci[c]
        g = (arm, i["panel"], i["mc"], i["band"])
        agg[g][0] += v["mean"] * v["n"]
        agg[g][1] += v["n"]
    tab = []
    for (arm, panel, m, band), (s, n) in agg.items():
        meas = s / n + est["overhead"][m]["per_episode_s"]
        o = old.get(f"{arm}|{m}")
        if o:
            tab.append(dict(arm=arm, panel=panel, map=m, band=band, measured_s=meas, old_est_s=o, ratio=meas / o,
                            n=n))
    tab.sort(key=lambda r: -r["ratio"])
    r = np.array([t["ratio"] for t in tab])
    jr = np.array([j["run_s"] / j["est_s"] for j in est["jobs"] if j["est_s"] > 0])
    rep = dict(top15=tab[:15], bottom5=tab[-5:],
               ratio_arm_panel_map_band_pct={str(p): float(np.percentile(r, p)) for p in (0, 10, 25, 50, 75, 90, 100)},
               n_groups=len(tab), n_ratio_gt2=int((r > 2).sum()), n_ratio_gt5=int((r > 5).sum()),
               tune_job_run_over_est_pct={str(p): float(np.percentile(jr, p)) for p in (1, 10, 50, 90, 99, 100)},
               tune_jobs_gt2x=int((jr > 2).sum()), tune_jobs_gt5x=int((jr > 5).sum()), n_tune_jobs=len(jr),
               overhead=est["overhead"], loo_ratio_pct=est["loo_ratio_pct"],
               backtest_run_over_model_pct=est["backtest_run_over_model_pct"])
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
    print(f"{'arm':20s} {'panel':16s} {'map':7s} {'band':7s} {'meas_s':>7s} {'old_s':>6s} {'ratio':>6s} {'n':>5s}")
    for t in tab[:15]:
        print(f"{t['arm']:20s} {t['panel']:16s} {t['map']:7s} {t['band']:7s} {t['measured_s']:7.1f} "
              f"{t['old_est_s']:6.1f} {t['ratio']:6.2f} {t['n']:5d}")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("top15", "bottom5")}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--runs", nargs="+", required=True)
    m.add_argument("--gate", nargs="*", default=[])
    m.add_argument("--out", required=True)
    r = sub.add_parser("rescale")
    r.add_argument("--plan", required=True)
    r.add_argument("--est", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--target-min", type=float, default=20.0)
    r.add_argument("--max-min", type=float, default=30.0)
    r.add_argument("--min-min", type=float, default=5.0)
    p = sub.add_parser("report")
    p.add_argument("--est", required=True)
    p.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    a.runs = list(getattr(a, "runs", None) or [])
    {"measure": measure, "rescale": rescale, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
