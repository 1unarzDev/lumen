"""GEN-SENSORS smoke test: every profile with free_aim / cue_route on 2 TRAIN seeds (>= 21000).
Water: murky, wreck_field w4, 40 m map, panel '1 S + 2 LC' (S carries the profile) plus a 3 LC reference.
Swarm: building_floor r5, smoke, thermal profiles on '2 T + 2 LC', radar on '2 R + 2 LC', 4 LC reference.

    python -m lumen.sensors.smoke --out docs/experiments/GEN-SENSORS/smoke.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import resource
import time

from .profiles import PROFILES, cell_domain, profile_env_kw

SEEDS = (21000, 21001)
ARMS = ("free_aim", "cue_route")


def water_cell(panel, profile=None):
    return dict(domain="water", block="GS", band="murky", gen="wreck_field", occ="w4",
                scene_kw={"n_wrecks": 4, "n_debris": 8}, map_m=40.0, h=1.0, clutter=0.5, panel=panel,
                target_class="dark", n_targets=2, cue_err=1.0, contrast_th=0.36, flux_range_m=None, env_kw={},
                sensor_profile=profile)


def swarm_cell(panel, profile=None):
    from ..experiments import wave3air as w
    c = w.make_cell("swarm", "building_floor", "r5", "smoke", panel)
    c["sensor_profile"] = profile
    return c


def run(cell, arm, seed):
    from ..sim.env import Env, TeamSpec
    from ..planners import make_policy
    from ..experiments import wave3air as w
    d = cell_domain(cell)
    kw = profile_env_kw(cell.get("sensor_profile"))
    if cell["domain"] == "water":
        from ..experiments import mve0
        codes = mve0.parse_panel(cell["panel"])
        caps = mve0.panel_caps(codes)
        sc = mve0.get_scene(cell, seed, d)
        t_max = 1800.0
    else:
        from ..world.air_panels import env_codes_caps
        codes, caps = env_codes_caps(cell["panel"])
        sc = w.get_scene(cell, seed)
        t_max = w.t_max_for(cell)
    env = Env(sc, TeamSpec.from_codes(codes, d, caps), d, band=cell["band"], seed=int(seed), t_max=t_max, **kw)
    pol = make_policy(arm, w.arm_params(arm), int(seed))
    t0 = time.perf_counter()
    pol.reset(env)
    while not env.done:
        env.step(pol.act(env))
    wall = time.perf_counter() - t0
    srcs = [c.get("source") for c in env.cues]
    ttf = float(env.ttf)
    return dict(domain=cell["domain"], band=cell["band"], scene=f"{cell['gen']}|{cell.get('occ', cell.get('level'))}",
                panel=cell["panel"], profile=cell.get("sensor_profile") or "", arm=arm, seed=seed,
                ttf_c=min(ttf, t_max) if math.isfinite(ttf) else t_max, found_by_T=int(bool(env.confirmed.all())),
                found_frac=float(env.confirmed.mean()), n_cues=len(srcs), n_sonar_slot_cues=srcs.count("sonar"),
                n_thermal_cues=srcs.count("thermal"), t_end=float(env.t), wall_s=round(wall, 2),
                robot_steps_per_s=round(env.N * env.t / env.dt / max(wall, 1e-9), 1),
                tracker=type(getattr(pol, "tracker", None)).__name__, env_kw=str(kw or ""),
                rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))


def units():
    out = [(water_cell("3 LC"), None)]
    for n, pr in PROFILES.items():
        if "water" in pr["domains"]:
            out.append((water_cell("1 S + 2 LC", n), n))
    out.append((swarm_cell("4 LC"), None))
    out.append((swarm_cell("2 T + 2 LC", "thermal_lepton35"), "thermal_lepton35"))
    out.append((swarm_cell("2 T + 2 LC", "thermal_boson640"), "thermal_boson640"))
    out.append((swarm_cell("2 R + 2 LC", "radar_iwr6843aop"), "radar_iwr6843aop"))
    out.append((swarm_cell("2 R + 2 LC"), None))          # legacy radar slot (pos_err 0.05) for comparison
    return [c for c, _ in out]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    rows = []
    with open(a.out, "w", newline="") as fh:
        wr = None
        for cell in units():
            if a.only and a.only not in (cell.get("sensor_profile") or cell["panel"]):
                continue
            for arm in ARMS:
                for s in SEEDS:
                    r = run(cell, arm, s)
                    print(r, flush=True)
                    if wr is None:
                        wr = csv.DictWriter(fh, fieldnames=list(r))
                        wr.writeheader()
                    wr.writerow(r)
                    fh.flush()
                    rows.append(r)
    return rows


if __name__ == "__main__":
    main()
