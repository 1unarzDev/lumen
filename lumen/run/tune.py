"""Behaviour-knob tuning with an equal budget per method (CLAUDE.md: baselines get the same tuning effort).

Each method gets the same number of evaluations (its default + n random configurations from its own knob grid) on
tuning seeds that are disjoint from the dev-table seeds. Score = mean anytime class-aware HOTA AUC.

    python -m lumen.run.tune --domain asv --seeds 100:116 --n 8 --methods frontier,stack,lawn,hernandez,lumen
Writes results/tune_<domain>.csv (every evaluation) and results/tuned_<domain>.json (best knobs per method), which
compare.py uses with --tuned. Reporting thresholds are tuned separately, post hoc, by tune_report.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from ..belief.pmb import BeliefCfg
from ..world import gen
from . import batch as B
from . import compare as CP
from . import suites
from .runner import make_runner

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_SPEED = (0.4, 0.6, 0.8, 1.0)
_LEVEL = (0.25, 0.5, 1.0)
# segment cap: both planners picked the grid edge (ASV 15 s; ROV lumen 45 s, hernandez 150 s) at the world-tag
# re-tune, so the axis is widened on both sides for every method that has it (2026-12-07)
_SEG = (8.0, 15.0, 30.0, 45.0)
# rollout motion model, tuned for both rollout planners alike (fairness worker 2026-12-07: roll_predict costs hernandez
# ROV auc -0.013 but helps it on the ASV; variance-only roll_motion gives hernandez ASV +0.013 and lumen ROV -0.009)
_ROLL = dict(roll_predict=(0.0, 1.0), roll_motion=(0.0, 1.0), roll_mean=(0.0,))
GRIDS = {
    "frontier": dict(speed=_SPEED, lamp_level=_LEVEL, min_frontier=(2.0, 4.0, 8.0)),
    "stack": dict(speed=_SPEED, lamp_level=_LEVEL, min_frontier=(2.0, 4.0, 8.0), id_conf=(0.6, 0.8, 0.9),
                  approach_r=(4.0, 6.0, 8.0, 12.0, 16.0, 24.0),   # UF 6 m by day; night identification ~16 m at id_ratio 1.5
                  # field-practice completeness (RESEARCH_detect_far_identify_near.md): one try per contact (UF-MIL),
                  # dwell at the standoff (UF 5 / 8 / 10 s), look-range cap (UF 25 / 30 m, GT 25 m; 1e9 = none)
                  giveup=(0.0, 1.0), dwell_s=(3.0, 5.0, 8.0, 10.0), look_r_max=(15.0, 25.0, 30.0, 50.0, 1e9), id_alt=(0.0,)),
    "lawn": dict(speed=_SPEED, lamp_level=_LEVEL, lane_spacing=(10.0, 15.0, 20.0, 30.0, 40.0)),
    # the published Hernandez method fixes c = d0 and the headlamp; its search knobs are tuned like lumen's
    # fixed_level: the lamp level index the published method holds (no light control), tuned like the other
    # baselines' lamp_level (LEVELS 0.25 / 0.5 / 1.0); before 2026-12-07 fixed at full power (plan audit)
    "hernandez": dict(speed=_SPEED, seg_max_s=_SEG, commit=(0.0, 0.15, 0.3), temp=(0.25, 0.5, 1.0),
                      fixed_level=(1.0, 2.0, 3.0), **_ROLL),
    # lumen: behaviour knobs only. Its mechanisms (exec_gaze, exec_motion, roll_predict, id_mix, hold_keep, e_price)
    # are fixed on in compare.method, and its default config ({}) is its best dev setting (LUMEN_DEFAULTS)
    "lumen": dict(speed=_SPEED, seg_max_s=_SEG, commit=(0.0, 0.15, 0.3), temp=(0.25, 0.5, 1.0),
                  report_tau=(0.0, 0.05, 0.1, 0.2), **_ROLL),
}


ALT = (1.0, 1.75, 2.5, 3.5)       # ROV altitude knob (methods without altitude reasoning fly a fixed, tuned altitude)


ROV_OVERRIDE = {"approach_r": (1.0, 1.5, 2.5, 4.0, 6.0), "lane_spacing": (3.0, 4.0, 6.0, 8.0), "min_frontier": (1.0, 2.0, 4.0),
                "seg_max_s": (30.0, 45.0, 90.0, 150.0, 240.0),
                # ROV stack: look-range cap around the 10-11 m sonar search range (Duke, SubjuGator; ASSUMED centre) and
                # an identification altitude (Duke ~0.3 m, SubjuGator 0.75 m in clear pools; 0 = no descent)
                "look_r_max": (5.0, 10.0, 15.0, 1e9), "id_alt": (0.0, 0.75, 1.0, 1.5)}


def configs(method, n, rng, domain="asv"):
    grid = dict(GRIDS[method])
    if domain == "rov":
        grid.update({k: v for k, v in ROV_OVERRIDE.items() if k in grid})
        if method != "lumen":
            grid["altitude"] = ALT
    out, seen = [{}], {()}
    tries = 0
    while len(out) < n + 1 and tries < 1000:
        tries += 1
        c = {k: float(v[rng.integers(len(v))]) for k, v in grid.items()}
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def evaluate(domain, method, knobs, seeds, t_max, chunk=16):
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    suite = suites.real_suite(domain)
    robot = suites.real_robot(domain)
    bc = BeliefCfg()
    pol, params, pinit = CP.method(method, domain, suite, bc, cfg, robot, t_max)
    params = CP.apply_knobs(params, knobs)
    run = make_runner(cfg, bc, CP.episode_cfg(method, domain, t_max, knobs), suite, pol, params, pinit)
    scores = []
    for c0 in range(0, len(seeds), chunk):
        sd = seeds[c0:c0 + chunk]
        worlds = gen.stack([gen.make_world(cfg, s, t_max=t_max) for s in sd])
        keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(sd) + 1000)
        _, _, trs = run(worlds, robot, keys)
        for e in range(len(sd)):
            tr = jax.tree.map(lambda a: a[e], trs)
            scores.append(B.score(tr, B.D0[domain], domain) | {"E": float(tr.energy[-1])})
    return {k: float(np.mean([s[k] for s in scores])) for k in ("auc", "auc_e", "HOTA", "IDF1", "E")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="asv")
    ap.add_argument("--seeds", default="100:116")
    ap.add_argument("--t", type=float, default=300.0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--methods", default="frontier,stack,lawn,hernandez,lumen")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--tag", default="", help="output suffix: results/tune_<domain>[_tag].csv, tuned_<domain>[_tag].json")
    ap.add_argument("--cfg", default="", help="i:j: evaluate only configs[i:j] of each method (split one method's equal budget "
                    "across processes; merge with tools/final/merge_tuned.py)")
    ap.add_argument("--warm", default="", help="comma list of tuned json files (first hit per method wins; default "
                    "results/tuned_<domain>.json): config 0 of EVERY method is its previous best knobs, not only lumen's "
                    "(whose {} = LUMEN_DEFAULTS = its previous best); pre-tag review 2026-12-07")
    ap.add_argument("--objective", default="mix", choices=("auc", "mix"),
                    help="mix = (auc + auc_e) / 2, the two headline areas (picture vs time and vs energy)")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    obj = (lambda sc: sc["auc"]) if a.objective == "auc" else (lambda sc: 0.5 * (sc["auc"] + sc["auc_e"]))
    s0, s1 = map(int, a.seeds.split(":"))
    seeds = list(range(s0, s1))
    __import__("lumen.run.seedguard", fromlist=["x"]).check(seeds, "tune")
    out_csv = os.path.join(ROOT, "results", f"tune_{a.domain}{sfx}.csv")
    out_js = os.path.join(ROOT, "results", f"tuned_{a.domain}{sfx}.json")
    best = json.load(open(out_js)) if os.path.exists(out_js) else {}
    warm = {}
    for wf in reversed((a.warm or os.path.join(ROOT, "results", f"tuned_{a.domain}.json")).split(",")):
        if os.path.exists(wf):
            warm.update({k: v.get("knobs", {}) for k, v in json.load(open(wf)).items() if isinstance(v, dict)})
    print("warm starts (config 0):", warm, flush=True)
    new = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["method", "knobs", "auc", "auc_e", "obj", "HOTA", "IDF1", "E", "seeds", "t", "secs"])
        for m in a.methods.split(","):
            rng = np.random.default_rng(12345 + sum(map(ord, m)))
            res = []
            cl = configs(m, a.n, rng, a.domain)
            if m in warm:
                cl[0] = dict(warm[m])
            if a.cfg:
                i0, i1 = map(int, a.cfg.split(":"))
                cl = cl[i0:i1]
            for knobs in cl:
                t0 = time.time()
                sc = evaluate(a.domain, m, knobs, seeds, a.t, a.chunk)
                res.append((obj(sc), knobs))
                w.writerow([m, json.dumps(knobs), round(sc["auc"], 4), round(sc["auc_e"], 4), round(obj(sc), 4), round(sc["HOTA"], 4), round(sc["IDF1"], 4),
                            round(sc["E"], 2), a.seeds, a.t, round(time.time() - t0)])
                fh.flush()
                print(f"{a.domain} {m:10s} auc {sc['auc']:.3f} HOTA {sc['HOTA']:.3f} E {sc['E']:.1f} {knobs}", flush=True)
            b_auc, b_knobs = max(res, key=lambda x: x[0])
            best[m] = dict(knobs=b_knobs, obj=b_auc, objective=a.objective, seeds=a.seeds, n_eval=len(res),
                           **__import__("lumen.belief.model", fromlist=["x"]).model_env())   # robot-model switches
            json.dump(best, open(out_js, "w"), indent=1)


if __name__ == "__main__":
    main()
