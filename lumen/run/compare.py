"""Dev comparison: methods x worlds -> results/<tag>_<domain>.csv (+ curves .npz) and trace plots.

    python -m lumen.run.compare --domain asv --seeds 0:16 --t 600 --tag dev --methods lumen,frontier,stack,lawn
Methods share sensing, belief and picture (SYSTEM.md D10). `--phys stub` uses the scaffolding sensor models.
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

from ..baselines import field_practice as FP
from ..belief import model as M
from ..belief.pmb import BeliefCfg
from ..plan import scheduler as SC
from ..world import gen
from . import batch as B
from ..metrics import mapq as MQ
from .episode import EpisodeCfg, make_episode, _device_w
from .runner import make_runner

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def suite_for(domain, phys):
    if phys == "stub":
        return B.stub_suite(domain)
    from . import suites
    return suites.real_suite(domain)


# lumen's knob defaults = its tuned dev setting (results/tuned_<domain>.json, seeds 100-115; ROV report_tau 0.05)
LUMEN_DEFAULTS = {"asv": dict(speed=1.0, seg_max_s=15.0, commit=0.0, temp=0.25, report_tau=0.0),
                  "rov": dict(speed=0.8, seg_max_s=45.0, commit=0.0, temp=1.0, report_tau=0.05)}
# energy priced always at auc_e's equal weight (x10, 32 seeds x 2 keys: ASV auc_e +0.007, -0.8 Wh vs without; ROV
# auc / auc_e n.s., -2.2 Wh). nav_q lost on the ROV (R11 vs R10: auc -0.005, IDF1 -0.024, coverage -0.031; pricing
# drift per metre shortens paths), so it is off; GNSS hulls are unaffected either way
LUMEN_E_PRICE = {"asv": 1.0, "rov": 1.0}
LUMEN_NAV_Q = {"asv": False, "rov": False}
# shared scheduler infrastructure every SchedParams method gets (rollout = execution, command-path fixes); a method's
# objective-specific flags (lumen: id_mix, e_price, nav_q) stay with that method
SCHED_SHARED = dict(exec_gaze=True, exec_motion=True, roll_predict=True, hold_keep=True)


# derived arms: (base method whose tuned knobs it takes, knobs forced on top). lumen_lightoff (L6) = lumen with the same
# tuned knobs and its lamps held at level 0 (tables.LEVELS[0] = 0.0) for the whole mission: the planner's light choice
# is removed and the lamp draws no power. Rows are labelled lumen_lightoff, never lumen.
DERIVED = {"lumen_lightoff": ("lumen", {"fixed_level": 0})}


def knobs_for(tuned_knobs, name):
    """The knobs an arm runs with: a derived arm takes its base's tuned knobs, then its own overrides (e.g. --knobs),
    then its forced knobs; any other arm its own entry."""
    if name not in DERIVED:
        return dict(tuned_knobs.get(name, {}))
    base, forced = DERIVED[name]
    return {**tuned_knobs.get(base, {}), **tuned_knobs.get(name, {}), **forced}


def method(name, domain, suite, bc, cfg, robot, t_max):
    if name in DERIVED:
        base, forced = DERIVED[name]
        pol, params, pinit = method(base, domain, suite, bc, cfg, robot, t_max)
        return pol, apply_knobs(params, forced), pinit
    # the lookahead horizon scales with platform speed: an ROV at 0.43 m/s reaches ~13 m in a 30 s segment, so distant
    # unexplored intensity never enters the rollout and both schedulers parked (LOG 2026-12-06); same for both methods
    seg = 90.0 if domain == "rov" else 30.0
    if name == "lumen":
        pw = robot.hull.hotel_w + _device_w(suite, robot)
        pol = SC.make_policy(suite, bc, cfg, pw, t_max)
        # smooth reporting in Q-hat helps where localisation is poor (ROV seeds 0-7: 0.030 hard -> 0.052 at tau 0.1) and
        # hurts where lidar localises well (ASV seeds 0-15: 0.175 hard, 0.168 at 0.03); LOG 2026-12-06. Tuned per domain.
        # method sprint 2026-12-06: the index form on the time + energy clock with speed options (score_form 1,
        # speed_opts) and report_match lost / tied at 32 seeds x 2 keys (X1: auc -0.017, X5: -0.018, X2: 0.000), so
        # they are off by default; e_ref / pic_* are set so a knob switches them on consistently (LOG)
        # method tag (2026-12-07): the planner = filter mechanisms are on (exec_gaze, exec_motion, roll_predict,
        # id_mix; hold_keep acts on the ASV only) and energy is priced always (e_price, auc_e's equal weight); paired
        # 32 seeds x 2 keys in LOG. Knob defaults = the tuned dev
        # setting per domain, so the re-tune's default config is lumen's best known one (tune.configs)
        kn = LUMEN_DEFAULTS[domain]
        return pol, SC.SchedParams(d0=B.D0[domain], seg_max_s=kn["seg_max_s"], report_tau=kn["report_tau"],
                                   speed=kn["speed"], commit=kn["commit"], temp=kn["temp"],
                                   report_match=False, pic_r=bc.report_r, pic_rq=bc.report_rq, score_form=0,
                                   w_energy=1.0, e_ref=B.E_BUDGET[domain], speed_opts=(),
                                   exec_gaze=True, exec_motion=True, roll_predict=True, id_mix=True,
                                   hold_keep=True, e_price=LUMEN_E_PRICE[domain], nav_q=LUMEN_NAV_Q[domain]), \
            (lambda w: SC.init_state(w.home))
    if name == "hernandez":
        # strongest published non-myopic search+track scheduler (Hernandez, Garcia-Fernandez, Maskell, TAES 2023):
        # expected mean-square GOSPA over the same macro-action lookahead; class-blind; headlamp always on (no light
        # control in the published method)
        # The shared rollout / command infrastructure is on as for lumen (SCHED_SHARED): the rollout predicts what
        # the robot executes (exec_gaze, exec_motion, roll_predict) and an ASV hold keeps its heading (hold_keep, a
        # command-path bug fix). These are not lumen's objective; hernandez keeps its own (obj 1, expected GOSPA).
        # Not shared: id_mix (identity weighting; GOSPA reads no identity evidence, so it is a no-op here) and e_price
        # (lumen's energy objective). Fairness review 2026-12-07 (LOG)
        pw = robot.hull.hotel_w + _device_w(suite, robot)
        pol = SC.make_policy(suite, bc, cfg, pw, t_max)
        return pol, SC.SchedParams(d0=B.D0[domain], obj=1, fixed_level=3, gospa_c=B.D0[domain], seg_max_s=seg,
                                   **SCHED_SHARED), \
            (lambda w: SC.init_state(w.home))
    if name == "still":
        # trivially wrong policy for the metric-validity check (DATA_LOOP §2.3): same suite, robot, belief and picture
        # as every method; holds at home, lamps full, gaze one revolution per 60 s. Must score clearly below stack
        return FP.still, FP.FPParams(lamp_level=1.0, spin_s=60.0), None
    fp = {"frontier": FP.frontier_headlamp, "stack": FP.scripted_stack, "lawn": FP.lawnmower}[name]
    pi = FP.stack_init if name == "stack" else None       # stack keeps its tried-contact memory (giveup)
    if domain == "rov":
        # ROV field practice scales to its sensing: visual inspection from ~1-2 m in turbid water, lane spacing ~2x the
        # detection range (IAMSAR: track spacing ~ sweep width), small frontier distance (SOURCES baselines.rov)
        return fp, FP.FPParams(approach_r=1.5, lane_spacing=6.0, min_frontier=2.0), pi
    return fp, FP.FPParams(), pi


SPEED_OPTS = (0.4, 0.7, 1.0)    # lumen's speed choices (fraction of v_max); SOURCES: swept (see LOG 2026-12-06)
EC_KNOBS = ("altitude", "alt_auto", "alt_mode")      # knobs that live in EpisodeCfg rather than the method's params
BC_KNOBS = ("report_mode", "rep_d0")     # knobs that live in the method's BeliefCfg (its picture-reporting rule)


def belief_cfg(bc, domain, knobs=None):
    """Per-method BeliefCfg: the reporting rule is part of the method (SYSTEM D11). report_mode 1 (belief/report.py)
    uses the platform's HOTA d0 for q_loc unless rep_d0 is given."""
    kw = {k: v for k, v in (knobs or {}).items() if k in BC_KNOBS}
    if kw.get("report_mode", 0) == 1:
        kw.setdefault("rep_d0", B.D0[domain])
    import dataclasses
    return dataclasses.replace(bc, **{k: (int(v) if k == "report_mode" else float(v)) for k, v in kw.items()})


def episode_cfg(method, domain, t_max, knobs=None):
    """Per-method episode config: lumen chooses ROV altitude from its tables; every other method flies a fixed
    altitude (a tuned knob, field practice)."""
    kw = {k: v for k, v in (knobs or {}).items() if k in EC_KNOBS}
    base = DERIVED[method][0] if method in DERIVED else method
    kw.setdefault("alt_auto", base == "lumen" and domain == "rov")
    # altitude options scored by cue-to-identify coverage (detection area weighted by the camera's best identifying
    # look at that altitude): stress 64 pairs +0.019 [+0.011, +0.028], dev 0-31 x 2 +0.008 [+0.002, +0.015], 45/64
    # pairs identical (diagnosis worker, 2026-12-07); detection-area coverage chose 1.75 m in c >= 1.5 water, where
    # the camera cannot identify, and lumen stopped approaching its contacts
    if kw["alt_auto"]:
        kw.setdefault("alt_mode", 2)
    return EpisodeCfg(t_max=t_max, **kw)


INT_KNOBS = ("fixed_level",)      # index knobs (tune.configs draws floats)


def apply_knobs(params, knobs):
    return params._replace(**{k: (tuple(v) if isinstance(v, list) else int(v) if k in INT_KNOBS else v)
                              for k, v in (knobs or {}).items() if k not in EC_KNOBS and k not in BC_KNOBS})


def load_tuned(domain, tag="", methods=()):
    """Tuned knobs {method: knobs}. With a tag (every final run) the file and every requested base method must exist:
    a box without results/tuned_<domain>_<tag>.json, or a method missing from it, must fail, not run defaults."""
    path = os.path.join(ROOT, "results", f"tuned_{domain}{'_' + tag if tag else ''}.json")
    if not os.path.exists(path):
        if tag:
            raise SystemExit(f"tuned knobs {path} not found (tag {tag!r})")
        return {}
    knobs = {m: v["knobs"] for m, v in json.load(open(path)).items()}
    if tag:
        need = {"lumen" if m.startswith("lumen") else m for m in methods} - {"still"}
        miss = sorted(need - set(knobs))
        if miss:
            raise SystemExit(f"{path} has no tuned knobs for {miss}")
    return knobs


def require_tuned(domain, tuned_tag, methods, fresh):
    """Tuned knobs for a runner. Under --fresh the tag is required, its file must exist and hold every non-derived arm
    (load_tuned silently returns {} for a missing file, and tag '' reads the stale results/tuned_<domain>.json)."""
    if not fresh:
        return load_tuned(domain, tuned_tag)
    if not tuned_tag:
        raise SystemExit("--fresh runs need --tuned_tag (results/tuned_<domain>_<tag>.json, the method-tag re-tune)")
    path = os.path.join(ROOT, "results", f"tuned_{domain}_{tuned_tag}.json")
    if not os.path.exists(path):
        raise SystemExit(f"--fresh: {path} not found")
    tk = load_tuned(domain, tuned_tag)
    miss = [m for m in methods if (DERIVED[m][0] if m in DERIVED else m) not in tk and m != "still"]
    if miss:
        raise SystemExit(f"--fresh: {path} has no tuned knobs for {miss}")
    return tk


def write_rows(out, rows):
    """Rewrite out with every row so far (union of keys), atomically: a crash leaves the last complete chunk."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = out + ".part"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)


def run(domain, seeds, t_max, methods, tag, phys="real", plots=2, chunk=16, robot_kw=None, world_kw=None, tuned=False, knobs_json="",
        key_offset=1000, tuned_tag=""):
    cfg = gen.ASV_CFG if domain == "asv" else gen.ROV_CFG
    suite = suite_for(domain, phys)
    robot = B.default_robot(domain, **(robot_kw or {})) if phys == "stub" else __import__("lumen.run.suites", fromlist=["x"]).real_robot(domain, **(robot_kw or {}))
    bc = BeliefCfg()
    tuned_knobs = load_tuned(domain, tuned_tag, methods) if tuned else {}
    for m, kv in (json.loads(knobs_json) if knobs_json else {}).items():      # explicit overrides (A/B of a flag)
        tuned_knobs[m] = {**tuned_knobs.get(m, {}), **kv}
    rows, curves = [], {}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", f"{tag}_{domain}.csv")
    bc0 = bc
    for mname in methods:
        knobs = knobs_for(tuned_knobs, mname)      # derived arms (lumen_lightoff) take their base's tuned knobs
        bc = belief_cfg(bc0, domain, knobs)
        pol, params, pinit = method(mname, domain, suite, bc, cfg, robot, t_max)
        params = apply_knobs(params, knobs)
        ec = episode_cfg(mname, domain, t_max, knobs)
        if knobs:
            print(f"{mname}: tuned knobs {knobs}", flush=True)
        if phys == "stub":
            runf = make_episode(cfg, bc, ec, suite, pol, params, pinit)
            fj = jax.jit(jax.vmap(runf, in_axes=(0, None, 0)))
            f = lambda w, r, k: fj(w, r, k)
        else:
            f = make_runner(cfg, bc, ec, suite, pol, params, pinit)      # split-jit (cached pieces)
        cq = []
        t0 = time.time()
        for c0 in range(0, len(seeds), chunk):
            sd = seeds[c0:c0 + chunk]
            worlds = gen.stack([gen.make_world(cfg, s, t_max=t_max, **(world_kw or {})) for s in sd])
            keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(sd) + key_offset)
            b, rs, trs = f(worlds, robot, keys)
            trs = jax.tree.map(np.asarray, trs)
            os.makedirs(os.path.join(ROOT, "results", "tr"), exist_ok=True)
            # one trace file per chunk, named by the chunk's first seed (split seed ranges under one tag cannot
            # overwrite each other); every run writes them (tools/final/analyze.py felt units read them)
            np.savez_compressed(os.path.join(ROOT, "results", "tr", f"{tag}_{domain}_{mname}_c{sd[0]}.npz"),
                                seeds=np.asarray(sd), key_offset=np.asarray(key_offset), **trs._asdict())
            occ_b = np.asarray(b.occ)
            for e, s in enumerate(sd):
                tr = jax.tree.map(lambda a: a[e], trs)
                sc = B.score(tr, B.D0[domain], domain)
                sc.update(MQ.map_quality(occ_b[e], np.asarray(worlds.geom.occ[e]), np.asarray(worlds.home[e]), cfg.h))
                cq.append(sc["curve_q"])
                rows.append(dict(method=mname, domain=domain, seed=s, key_offset=key_offset,
                                 knobs=json.dumps(knobs, sort_keys=True), **{k: v for k, v in sc.items()
                                                                        if not k.startswith(("curve", "e_grid"))},
                                 **M.model_env()))
                if e < plots and c0 == 0:
                    from ..viz.trace_plot import plot_env
                    w = gen.make_world(cfg, s, t_max=t_max, **(world_kw or {}))
                    be = jax.tree.map(lambda a: np.asarray(a[e]), b)
                    os.makedirs(os.path.join(ROOT, "results", "traces"), exist_ok=True)
                    plot_env(w, be, tr, cfg, os.path.join(ROOT, "results", "traces", f"{tag}_{domain}_{mname}_s{s}.png"),
                             f"{mname} s{s} auc={sc['auc']:.3f}")
            write_rows(out, rows)          # after every chunk (crash-safe; same final file)
        curves[mname] = np.array(cq)
        el = time.time() - t0
        sub = [r for r in rows if r["method"] == mname]
        print(f"{domain} {mname:9s} auc {np.mean([r['auc'] for r in sub]):.3f} auc_any {np.mean([r['auc_any'] for r in sub]):.3f} "
              f"HOTA {np.mean([r['HOTA'] for r in sub]):.3f} IDF1 {np.mean([r['IDF1'] for r in sub]):.3f} "
              f"E {np.mean([r['energy_wh'] for r in sub]):.1f}Wh  ({el:.0f}s)", flush=True)
    write_rows(out, rows)
    np.savez(os.path.join(ROOT, "results", f"{tag}_{domain}_curves.npz"), **curves)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="asv")
    ap.add_argument("--seeds", default="0:8")
    ap.add_argument("--fresh", action="store_true", help="fresh-window run (seed guard: lumen/run/seedguard.py)")
    ap.add_argument("--t", type=float, default=600.0)
    ap.add_argument("--methods", default="lumen,frontier,stack,lawn")
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--phys", default="real", choices=("real", "stub"),
                    help="real = datasheet sensor models (every paper number); stub = scaffolding models (tests only)")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--tuned", action="store_true", help="use results/tuned_<domain>.json knobs")
    ap.add_argument("--tuned_tag", default="", help="with --tuned: read results/tuned_<domain>_<tag>.json")
    ap.add_argument("--knobs", default="", help='JSON {method: {param: value}} overriding defaults/tuned knobs')
    ap.add_argument("--robot", default="", help='JSON robot overrides, e.g. {"battery_wh": 40}')
    ap.add_argument("--world", default="", help='JSON world overrides passed to gen.make_world')
    ap.add_argument("--key_offset", type=int, default=1000, help="random stream: keys = seed + key_offset (paired A/B "
                    "on >= 2 streams; per-seed SD across streams 0.04-0.05, LOG 2026-12-06)")
    a = ap.parse_args()
    s0, s1 = map(int, a.seeds.split(":"))
    __import__("lumen.run.seedguard", fromlist=["x"]).check(range(s0, s1), "single", a.fresh)
    if a.fresh and a.phys != "real":
        raise SystemExit("--fresh runs use the real sensor models (--phys real)")
    run(a.domain, list(range(s0, s1)), a.t, a.methods.split(","), a.tag, a.phys, chunk=a.chunk, tuned=a.tuned,
        tuned_tag=a.tuned_tag, knobs_json=a.knobs,
        robot_kw=json.loads(a.robot) if a.robot else None, world_kw=json.loads(a.world) if a.world else None,
        key_offset=a.key_offset)
