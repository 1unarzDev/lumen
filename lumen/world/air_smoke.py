"""AIRDOM / AIRFIX smoke test: build every air generator, measure the occlusion-index spans over the documented levels,
and run planners on one thermal panel + the 4 LC anchor per smoke scene through the Env.

    python -m lumen.world.air_smoke                 # smoke episodes (2 seeds) + diagnostics
    python -m lumen.world.air_smoke --sweep         # + occlusion-index sweep over AIR_LEVELS (2 seeds per level)
    python -m lumen.world.air_smoke --json out.json

AIRFIX (2026-12-02): drone scenes run on the full 200 m x 2 m world_hint map (Nav memory fix) in ALTITUDE mode
(Env(altitude=...): nadir sensors, slant canopy transmission, fly grid over canopy); the default planner flies at a
fixed altitude tuned per (scene, band, panel) on separate tune seeds over the legal levels (`tune_alt`), and the
free_alt arm chooses altitude per macro decision. Thermal teams use the planner's thermal search (kind T) and the
multi-source contact tracker; thermal clutter is warm-only and persistent; the thermal range defaults to the
pd_floor range (no thermal.r_max_m override any more). Swarm scenes are 2-D (no canopy), as before.

Per episode: TTF (s; inf if not all targets confirmed by t_max), found fraction, robot-steps/s (N x env steps per
wall second, planner included), peak RSS, thermal/radar cue counts, contacts the planner built from them, the fraction
of steps each robot kind moved, and (drone) the time-weighted mean altitude. Domain overrides as mve0.cell_domain:
camera evaluation radius max(15 m, 2.5 x headlamp r50) in scattering bands; radar via the Env sonar slot.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import time

import numpy as np

from ..params import load_domain
from ..photometry.calib import headlamp_range
from ..planners import make_policy
from ..sim.env import Env, TeamSpec
from .air import AIR_DOMAIN, AIR_LEVELS, air_indices, make_air_scene
from .air_panels import env_codes_caps, panel_row, radar_as_sonar_overrides

SMOKE = [  # (generator, scene kwargs, band, panels, arms)
    ("canopy_forest", {"canopy_cover": 0.6}, "fog", ["2 T + 2 LC", "4 LC"], ["headlamp_frontier", "free_alt"]),
    ("burn_area", {"n_rocks": 15, "residual_cover": 0.1}, "smoke", ["2 T + 2 LC", "4 LC"],
     ["headlamp_frontier", "free_alt"]),
    ("building_floor", {"room_m": 5.0, "furniture": 2, "h": 0.5, "size_m": 40.0}, "smoke",
     ["2 L + 1 TC + 1 R", "2 T + 2 LC", "4 LC"], ["headlamp_frontier", "cue_index"]),
    ("rubble", {"rubble_frac": 0.2, "h": 0.5, "size_m": 40.0}, "smoke",
     ["2 L + 1 TC + 1 R", "2 T + 2 LC", "4 LC"], ["headlamp_frontier", "cue_index"]),
]
TUNE_SEEDS = (100, 101)


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def air_domain(name: str, band: str, radar: bool):
    over = radar_as_sonar_overrides(name) if radar else {}
    base = load_domain(name, overrides=over) if over else load_domain(name)
    over.setdefault("modalities", {})
    if base.medium(band)["sigma"] > 0:
        over.setdefault("sim", {})["r_cam_max_m"] = float(max(15.0, 2.5 * headlamp_range(base, band)))
    return load_domain(name, overrides=over)


_SCENES: dict = {}


def _scene(gen, seed, scene_kw):
    key = (gen, seed, tuple(sorted(scene_kw.items())))
    sc = _SCENES.get(key)
    if sc is None:
        _SCENES.clear()                      # one scene at a time (memory)
        sc = _SCENES[key] = make_air_scene(gen, seed, **scene_kw)
        _ = sc.grid.los
    return sc


def run_episode(gen, scene_kw, band, panel, seed, arm="headlamp_frontier", t_max=None, alt_m=None):
    dom_name = AIR_DOMAIN[gen]
    codes, caps = env_codes_caps(panel)
    d = air_domain(dom_name, band, radar="R" in codes)
    t0 = time.perf_counter()
    sc = _scene(gen, seed, scene_kw)
    t_scene = time.perf_counter() - t0
    t_max = float(t_max or d.data.get("world_hint", {}).get("t_max_s", 1800))
    alt_mode = dom_name == "drone"
    env = Env(sc, TeamSpec.from_codes(codes, d, caps), d, band=band, seed=seed, t_max=t_max,
              altitude=(alt_m or 30.0) if alt_mode else None)
    pol = make_policy(arm, {"alt_m": alt_m} if (alt_mode and alt_m) else {}, seed)
    t1 = time.perf_counter()
    pol.reset(env)
    moved = np.zeros(env.N)
    alt_sum = np.zeros(env.N)
    steps = 0
    while not env.done:
        prev = env.cells.copy()
        env.step(pol.act(env))
        moved += np.any(env.cells != prev, axis=1)
        if alt_mode:
            alt_sum += env.alt
        steps += 1
    wall = time.perf_counter() - t1
    src = [c.get("source", "?") for c in env.cues]
    kinds = {}
    for k, c in enumerate(codes):
        kinds.setdefault(c, []).append(moved[k] / max(steps, 1))
    tr = getattr(pol, "tracker", None)
    ttf = float(env.ttf)
    out = dict(gen=gen, band=band, panel=panel, arm=arm, seed=seed,
               ttf=ttf if math.isfinite(ttf) else float("inf"), found=float(env.confirmed.mean()),
               t_end=float(env.t), steps=steps, robot_steps_per_s=round(env.N * steps / wall, 1),
               wall_s=round(wall, 2), scene_s=round(t_scene, 2), rss_mb=round(rss_mb(), 1), n_cues=len(env.cues),
               cues_by_source={s: src.count(s) for s in set(src)},
               n_contacts=(tr.n_made if tr is not None else 0),
               moved_frac={k: round(float(np.mean(v)), 3) for k, v in kinds.items()},
               shape=list(sc.occ.shape), h=sc.h, oi_f0=round(sc.occlusion_index, 3), vis_mode=int(env.vis_mode),
               cost=panel_row(AIR_DOMAIN[gen], panel))
    if alt_mode:
        out.update(alt_m=alt_m, alt_levels=list(env.alt_levels),
                   mean_alt={k: round(float(np.mean([alt_sum[i] / max(steps, 1) for i, c in enumerate(codes)
                                                     if c == k])), 1) for k in set(codes)})
    return out


def _score(rows, t_max):
    """Mean TTF with unfinished episodes at 2 x t_max (tuning score; lower is better)."""
    return float(np.mean([r["ttf"] if math.isfinite(r["ttf"]) else 2.0 * t_max for r in rows]))


def tune_alt(gen, kw, band, panel, seeds=TUNE_SEEDS):
    """Fixed altitude for the default planner: best tuning score over the legal levels on the tune seeds."""
    d = load_domain("drone")
    t_max = float(d.data["world_hint"]["t_max_s"])
    sc = _scene(gen, seeds[0], kw)
    levels = Env(sc, TeamSpec.from_codes(["LC"], d), d, band=band, seed=0, altitude=30.0).alt_levels
    res = {}
    for H in levels:
        rows = [run_episode(gen, kw, band, panel, s, "headlamp_frontier", alt_m=H) for s in seeds]
        res[H] = _score(rows, t_max)
    best = min(res, key=lambda H: (res[H], H))
    return best, res


def index_sweep(seeds=(0, 1)) -> list:
    out = []
    for gen, levels in AIR_LEVELS.items():
        for lab, kw in levels:
            for s in seeds:
                sc = make_air_scene(gen, s, **kw)
                oi = air_indices(sc)
                out.append(dict(gen=gen, level=lab, seed=s, **{k: round(v, 3) for k, v in oi.items()}))
                del sc
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--no-episodes", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--only", default=None, help="comma list of generators")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    res = {"episodes": [], "tuning": [], "sweep": []}
    only = set(a.only.split(",")) if a.only else None
    if not a.no_episodes:
        for gen, kw, band, panels, arms in SMOKE:
            if only and gen not in only:
                continue
            for panel in panels:
                alt = None
                if AIR_DOMAIN[gen] == "drone":
                    alt, sc_ = tune_alt(gen, kw, band, panel)
                    row = dict(gen=gen, band=band, panel=panel, alt_m=alt, score_by_alt=sc_)
                    print(json.dumps(row), flush=True)
                    res["tuning"].append(row)
                for arm in arms:
                    for s in a.seeds:
                        r = run_episode(gen, kw, band, panel, s, arm, alt_m=alt)
                        print(json.dumps({k: v for k, v in r.items() if k != "cost"}), flush=True)
                        res["episodes"].append(r)
                        if a.json:
                            with open(a.json, "w") as fh:
                                json.dump(res, fh, indent=1, default=str)
    if a.sweep:
        res["sweep"] = index_sweep()
        for r in res["sweep"]:
            print(json.dumps(r), flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1, default=str)
    return res


if __name__ == "__main__":
    main()
