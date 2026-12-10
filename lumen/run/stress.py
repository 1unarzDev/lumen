"""Adversary stress suite (ENGINEERING_LOOP §2.9 / §5): named scenario families built to break the system.

    python -m lumen.run.stress --domain asv --families all --seeds 0:2 \
        --methods lumen,hernandez,stack,frontier,lawn --t 600 --out results/stress_smoke_asv.csv

Every family is built ONLY from what the tagged world (paper-world-v1) already exposes: gen.make_world keyword
overrides (vis_m, ambient_lux, lit, sea_state, rain_mm_h, c530, sens, med_bias), WorldCfg fields (extent), robot
overrides of suites.real_robot (battery_wh, mount bias) and a deterministic seed filter over the generator's own
draws (target count, movers, births, current, wind, fog bank, plumes). No physics and no method is changed. Each
stressed value sits inside a range that docs/SOURCES.md or docs/REALITY.md supports; `Family.ranges` names the row
and tests/test_stress.py checks the built worlds against it.

Seeds: stress seed s of family F maps to generator seed  base(F) + 1000 s + j  (base(F) = 1e7 x (1 + crc32(F) % 100),
j = the first offset whose world passes F's filter, j = 0 for unfiltered families). Generator seeds never overlap
the dev range, so dev seeds 0-1 used for the smoke run are still distinct worlds from the dev suite.
Runner keys = generator seed + key_offset (as compare.py). Rows: one per (family, method, seed).
Families that share a WorldCfg and a robot run in one vmapped batch; the last chunk is padded to --chunk envs so
every piece compiles once per batch size. Cost (RTX 3090 box, 12 cores, 600 s missions, 2026-12-07 smoke): the GPU
capability-table graph compiles once per (domain, batch size): 38 min ROV, 49 min ASV (persistent cache afterwards);
a 16-env chunk then runs in 30-50 s (baselines, hernandez) to ~70 s (lumen), plus ~80 s truth-step compile per new
group (robot or cfg override) per method.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import time
import zlib
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..world import gen
from ..world import catalog as C
from ..world.state import MOT_DRIFT, MOT_SWIM

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ------------------------------------------------------------------------------------------- sourced extreme values
# Fog: densest chamber point of the STF lidar fit, V_MOR 20 m -> Koschmieder V_K = 1.306 x 20 = 26 m (SOURCES
# "visibility convention" and "fog per-point survival s(V)" rows: fit over V_MOR 20-100 m).
VIS_DENSE_FOG = 26.0
# Fog visibility with the peak fog false-cluster rate of the VLP-16 model (SOURCES "fog false-cluster rule": 3.1 /
# 6.8 / 13.5 / 23.8 / 0 clusters per look at V_K 15 / 30 / 44 / 100 / 200 m).
VIS_PEAK_CLUTTER = 100.0
VIS_FOG = 50.0                 # generator's "fog" level (SOURCES "fog visibility scenarios")
VIS_CLEAR = 20000.0            # generator's "clear" level (same row)
LUX_OVERCAST_MOONLESS = 1e-4   # SOURCES "ambient presets" (Schlyter §10): overcast moonless 1e-4 lx
SEA_STATE_ROUGH = 3            # SOURCES "ASV roll/pitch per sea state" (1.2 / 0.8 deg per SS, SWEPT x0.5-2) and the
                               # W9 sea-clutter table (SS 0-4); generator draws 0-2
RAIN_HEAVY = 8.0               # mm/h: generator's top rain level; SOURCES "Lidar FA slots per look" derived at 8 mm/h
C_HARBOUR = 2.19               # 1/m: Petzold harbour (SOURCES water c(530) bands; REALITY §1 upper end)
C_COASTAL = 0.398              # 1/m: Petzold coastal (same row)
C_CROSSOVER = 0.8              # 1/m: interpolated band (SOURCES "intermediate bands", SWEPT 0.15-2.2)
C_TURBID = 1.5                 # 1/m: interpolated band (same row)
C_TOL = 1.01                   # tolerance on the c <= 2.19 cap (far Gaussian plume tails)
# Robot's turbidity calibration offset: exp(-0.5) = 0.61 is 1 sigma at the top of the SWEPT sigma range 0-0.5
# (SOURCES sense.med_bias / gen.MED_BIAS_SIG) and 2 sigma under the robot's own assumed sigma C_SIG 0.25.
MED_BIAS_LOW = float(np.exp(-0.5))
# World's true sensor vs the robot's nominal model at the worst corner of each sourced range (SOURCES "Robot sensor
# model vs the world's true sensor": cam N50 x[0.67, 1.5], p_max xU[0.88, 1.12], k_struct x[0.80, 1.26], thermal N50
# x[0.63, 1.53], thermal sigma_clutter x[0.70, 1.40], sonar disc_q x[0.3, 3]). Worst = every sensor worse than its
# calibration says.
SENS_WORST = tuple(float(v) for v in (gen.SENS_HI[0], gen.SENS_LO[1], gen.SENS_HI[2], gen.SENS_HI[3], gen.SENS_HI[4],
                                      gen.SENS_HI[5]))
BATTERY_ASV_LOW = 250.0        # Wh: SOURCES "ASV battery" SWEPT 250-1000
# Extrinsic misalignment (owner #11). WEAKLY SOURCED: SOURCES has no extrinsic-residual row; 2 deg is the small-ASV
# dynamic tilt (+/-2 deg, 10-90 %) and the 10-90 % spread of the Barbados static mount-pitch fit (13.0-17.1 deg) in
# the "ASV roll/pitch per sea state" rows. Proposed SOURCES row in the note.
MISALIGN_DEG = 2.0
# Larger lake: the generator's lake is 0.45 x the box; 280 m box -> radius ~126 m, i.e. every lake target can sit
# beyond the VLP-16's 100 m spec range from home and far beyond the camera's night identification range (REALITY §1
# "distance as a degradation"). Extent is a scenario-design choice like the generator's own 200 m (no SOURCES row).
ASV_FAR_N = 280


@dataclass(frozen=True)
class Family:
    name: str
    domain: str
    attack: str
    world_ov: dict = field(default_factory=dict)       # gen.make_world keyword overrides
    robot_kw: dict = field(default_factory=dict)       # suites.real_robot overrides (fixed per family)
    cfg_ov: dict = field(default_factory=dict)         # WorldCfg field replacements
    cond: Optional[Callable] = None                    # seed filter on the built world (generator's own draws)
    cond_txt: str = ""
    ranges: dict = field(default_factory=dict)         # param -> (lo, hi, source row)

    @property
    def base(self):
        return 10_000_000 * (1 + zlib.crc32(self.name.encode()) % 100)

    def cfg(self, base_cfg=None):
        b = base_cfg or (gen.ASV_CFG if self.domain == "asv" else gen.ROV_CFG)
        return dataclasses.replace(b, **self.cfg_ov) if self.cfg_ov else b

    def gen_seed(self, seed, cfg=None, max_tries=1000):
        """Generator seed for stress seed `seed` (first offset passing the filter)."""
        cfg = cfg or self.cfg()
        rov = self.domain == "rov"
        for j in range(max_tries if (self.cond is not None or rov) else 1):
            g = self.base + 1000 * int(seed) + j
            if self.cond is None and not rov:
                return g
            w = gen.make_world(cfg, g, **self.world_ov)
            if (self.cond is None or self.cond(w)) and (not rov or c_in_range(w)):
                return g
        raise RuntimeError(f"{self.name}: no generator seed passes the filter for stress seed {seed}")

    def __call__(self, cfg, seed, t_max=900.0):
        """(cfg, seed) -> World, built only from overrides of the tagged generator."""
        g = self.gen_seed(seed, cfg)
        return gen.make_world(cfg, g, t_max=t_max, **self.world_ov)

    def params(self):
        """Flat family parameters for the CSV row."""
        out = {f"w_{k}": (json.dumps(list(v)) if isinstance(v, (list, tuple)) else v) for k, v in self.world_ov.items()}
        out.update({f"r_{k}": (json.dumps(list(v)) if isinstance(v, (list, tuple)) else v)
                    for k, v in self.robot_kw.items()})
        out.update({f"c_{k}": v for k, v in self.cfg_ov.items()})
        out["filter"] = self.cond_txt
        return out


# ------------------------------------------------------------------------------------------------- world summaries
def n_targets(w):
    return int(np.asarray(w.targets.used).sum())


def n_late(w):
    T = w.targets
    return int((np.asarray(T.used) & (np.asarray(T.t_birth) > 0)).sum())


def movers(w, shape):
    T = w.targets
    m = np.asarray(T.used) & (np.asarray(T.phys.shape) == shape) & (np.asarray(T.motion) == MOT_SWIM)
    return np.asarray(T.speed)[m]


def n_drifters(w):
    T = w.targets
    return int((np.asarray(T.used) & (np.asarray(T.motion) == MOT_DRIFT)).sum())


def current(w):
    return float(np.linalg.norm(np.asarray(w.medium.current)))


def wind(w):
    return float(np.linalg.norm(np.asarray(w.medium.wind)))


def fog_bank(w):
    v = np.asarray(w.medium.vis_m)
    return float(v.min()) < 100.0 and float(v.max()) > 1000.0


def c_in_range(w):
    """ROV: the generator's plumes (base x U(0.5, 2) Gaussians) must not push any cell above the sourced harbour upper
    end c 2.19 /m (REALITY §1, SOURCES water c(530) bands); 1 % tolerance for far Gaussian tails. Applied to every ROV
    family, so a base of 2.19 means plume-free harbour water."""
    return float(np.asarray(w.medium.c530).max()) <= C_HARBOUR * C_TOL


def plume_ratio(w):
    c = np.asarray(w.medium.c530)
    return float(c.max() / max(c.min(), 1e-6))


def summary(w):
    """World facts written to every row (generator draws the family filtered on)."""
    T = w.targets
    return dict(n_tgt=n_targets(w), n_late=n_late(w), n_people=len(movers(w, C.PERSON)),
                n_vehicle=len(movers(w, C.VEHICLE)), n_drift=n_drifters(w), current=round(current(w), 3),
                wind=round(wind(w), 2), vis_min=float(np.asarray(w.medium.vis_m).min()),
                c_med=float(np.median(np.asarray(w.medium.c530))), c_max=float(np.asarray(w.medium.c530).max()),
                ambient=float(w.medium.ambient_lux), sea_state=float(w.medium.sea_state),
                rain=float(w.medium.rain_mm_h), med_bias=float(w.med_bias),
                sens=json.dumps([round(float(x), 3) for x in np.asarray(w.sens)]),
                max_speed=float(np.asarray(T.speed)[np.asarray(T.used) & (np.asarray(T.motion) == MOT_SWIM)].max(initial=0.0)))


# ------------------------------------------------------------------------------------------------------- families
R_FOG = "SOURCES 'fog per-point survival s(V)' + 'visibility convention' (STF chamber V_MOR 20-100 m = V_K 26-131 m)"
R_FOGV = "SOURCES 'fog visibility scenarios' (20 000 / 1 000 / 200 / 50 m + 40 m bank)"
R_FOGFA = "SOURCES 'fog false-cluster rule' (V_K 15-200 m tested; peak 23.8 clusters/look at 100 m)"
R_AMB = "SOURCES 'ambient presets' (overcast moonless 1e-4 lx) / 'ambient: moonless clear night' (0.6-1.1 mlx)"
R_SS = "SOURCES 'ASV roll/pitch per sea state' + 'sea state -> wind' (W9 sea-clutter table SS 0-4)"
R_RAIN = "SOURCES 'Lidar FA slots per look' (derived at rain 8 mm/h) / generator rain levels {0, 2, 8}"
R_C = "SOURCES 'water c(530) bands' 0.151-2.19 /m; REALITY §1 c 0.40-2.19 /m"
R_SENS = "SOURCES 'Robot sensor model vs the world's true sensor' (worst corner of each range)"
R_MED = "SOURCES sense.med_bias / gen.MED_BIAS_SIG: sigma 0.25 SWEPT 0-0.5 (0.61 = exp(-0.5))"
R_BATT = "SOURCES 'ASV battery' 500 Wh SWEPT 250-1000"
R_MIS = "WEAK: SOURCES 'ASV roll/pitch per sea state' small-ASV dynamic tilt +/-2 deg; no extrinsic-residual row"
R_CUR = "generator draws: ASV current 0-0.2 m/s, wind 0-8 m/s (debris leeway 0.02 x wind, SOURCES 'debris leeway')"
R_SPD = "SOURCES 'motion: swimmer speed' 0.05-0.3 (ASV), 0.2-0.5 (diver), vessel 0.5-1.5 m/s"
R_CNT = "SOURCES 'target count per world' ASV ~10-25, ROV ~6-20 (generator draws 10-26 / 6-17)"
R_BIRTH = "SOURCES 'births': half of debris/people appear at U(0, 0.5-0.6 T)"
R_EXT = "REALITY §1 'distance as a degradation'; VLP-16 100 m spec range (SOURCES 'VLP-16 range'); extent ASSUMED"


def _f_fast_asv(w):
    v = movers(w, C.VEHICLE)
    p = movers(w, C.PERSON)
    return len(v) >= 1 and v.max() >= 1.0 and len(p) >= 2 and p.mean() >= 0.15 and current(w) >= 0.1 and wind(w) >= 5.0


def _f_fast_rov(w):
    d = movers(w, C.PERSON)
    v = movers(w, C.VEHICLE)
    return len(d) >= 1 and d.max() >= 0.4 and len(v) >= 1 and v.max() >= 0.5 and current(w) >= 0.08


ASV = [
    Family("asv_fog_dark", "asv",
           "lidar memory collapses (chamber per-point survival ~0.02 at V_MOR 20 m) while the lamp back-dazzles in fog: "
           "does light-as-attention learn that more light is worse and fall back to short, slow looks?",
           world_ov=dict(vis_m=VIS_DENSE_FOG, ambient_lux=LUX_OVERCAST_MOONLESS, lit=False),
           ranges=dict(vis_m=(VIS_DENSE_FOG, VIS_DENSE_FOG, R_FOG), ambient_lux=(1e-4, 1.1e-3, R_AMB))),
    Family("asv_fog_patchy", "asv",
           "the believed medium is one scalar EMA at the boat's own position, so capability tables built in clear air "
           "over-promise inside a 40 m fog bank (and under-promise outside it after the boat crosses the bank)",
           world_ov=dict(vis_m=VIS_CLEAR), cond=fog_bank, cond_txt="fog bank present (vis 40 m band)",
           ranges=dict(vis_m=(40.0, VIS_CLEAR, R_FOGV))),
    Family("asv_dark_far", "asv",
           "moonless, unlit, 126 m lake: identity exists only inside the lamp's short night range, lidar rings miss "
           "small buoys beyond ~30 m, so every far contact costs a long trip; tests the travel-vs-identify trade",
           world_ov=dict(vis_m=VIS_CLEAR, ambient_lux=LUX_OVERCAST_MOONLESS, lit=False),
           cfg_ov=dict(nx=ASV_FAR_N, ny=ASV_FAR_N),
           ranges=dict(ambient_lux=(1e-4, 1.1e-3, R_AMB), extent_m=(ASV_FAR_N, ASV_FAR_N, R_EXT))),
    Family("asv_fast", "asv",
           "class motion spreads (debris 0.1, person 0.4, vehicle 0.5 m/s) under-predict a 1.0-1.5 m/s vessel, drifting "
           "debris at current + leeway x wind (up to ~0.36 m/s) and current-pushed swimmers: gating losses, id switches",
           cond=_f_fast_asv, cond_txt="vessel >= 1.0 m/s, >= 2 swimmers mean >= 0.15 m/s, current >= 0.1, wind >= 5",
           ranges=dict(current=(0.1, 0.2, R_CUR), wind=(5.0, 8.0, R_CUR), max_speed=(0.05, 1.5, R_SPD))),
    Family("asv_crowded", "asv",
           "22+ true targets plus the peak fog false-cluster rate, sea-state-3 roll and heavy rain: 48 Bernoulli slots, "
           "greedy association and the learned site density all under load",
           world_ov=dict(vis_m=VIS_PEAK_CLUTTER, sea_state=SEA_STATE_ROUGH, rain_mm_h=RAIN_HEAVY),
           cond=lambda w: n_targets(w) >= 22, cond_txt="n_targets >= 22",
           ranges=dict(vis_m=(40.0, VIS_PEAK_CLUTTER, R_FOGFA), sea_state=(3, 3, R_SS),
                       rain_mm_h=(8.0, 8.0, R_RAIN), n_tgt=(22, 26, R_CNT))),
    Family("asv_sparse_late", "asv",
           "few targets and several late births: the online site-density posterior can conclude 'empty' early and stop "
           "exploring, while late-born debris/people (some diving) need revisits of explored water",
           cond=lambda w: n_targets(w) <= 13 and n_late(w) >= 2, cond_txt="n_targets <= 13 and >= 2 late births",
           ranges=dict(n_tgt=(10, 13, R_CNT), n_late=(2, 26, R_BIRTH))),
    Family("asv_sens_worst", "asv",
           "every true sensor at the worst corner of its calibration range: the nominal capability tables over-promise, "
           "so modelled misses erase real tracks and stand-offs are chosen too far for identification",
           world_ov=dict(sens=SENS_WORST),
           ranges=dict(sens=(SENS_WORST, SENS_WORST, R_SENS))),
    Family("asv_misalign", "asv",
           "owner #11: camera yawed +2 deg, lidar yawed -2 deg and pitched -2 deg (unknown to the robot): lidar and "
           "camera fixes of one buoy disagree by ~4 deg (2 m at 30 m), rings shift toward the water; association and "
           "picture localisation degrade with range",
           robot_kw=dict(cam_bias_deg=(MISALIGN_DEG, 0.0), lidar_bias_deg=(-MISALIGN_DEG, -MISALIGN_DEG)),
           ranges=dict(bias_deg=(-MISALIGN_DEG, MISALIGN_DEG, R_MIS))),
    Family("asv_kitchen_sink", "asv",
           "combination: fog 50 m, overcast moonless unlit, sea state 3, rain 8 mm/h, worst-corner sensors, 250 Wh "
           "battery, 18+ targets",
           world_ov=dict(vis_m=VIS_FOG, ambient_lux=LUX_OVERCAST_MOONLESS, lit=False, sea_state=SEA_STATE_ROUGH,
                         rain_mm_h=RAIN_HEAVY, sens=SENS_WORST),
           robot_kw=dict(battery_wh=BATTERY_ASV_LOW),
           cond=lambda w: n_targets(w) >= 18, cond_txt="n_targets >= 18",
           ranges=dict(vis_m=(40.0, VIS_FOG, R_FOGV), ambient_lux=(1e-4, 1.1e-3, R_AMB), sea_state=(3, 3, R_SS),
                       rain_mm_h=(8.0, 8.0, R_RAIN), sens=(SENS_WORST, SENS_WORST, R_SENS),
                       battery_wh=(250.0, 1000.0, R_BATT), n_tgt=(18, 26, R_CNT))),
]

ROV = [
    Family("rov_harbour", "rov",
           "Petzold harbour water (c 2.19 /m, visibility ~0.5 m) at overcast-moonless ambient: camera identity only "
           "within ~1 m, lamps mostly veil; sonar must cue every look and the tables sit at their edge",
           world_ov=dict(c530=C_HARBOUR, ambient_lux=LUX_OVERCAST_MOONLESS),
           ranges=dict(c530=(C_HARBOUR, C_HARBOUR, R_C), ambient_lux=(1e-4, 1.1e-3, R_AMB))),
    Family("rov_plume_patchy", "rov",
           "coastal water with a strong turbidity plume (>= 2x base): the believed turbidity is one scalar from the "
           "camera's 5 m view path, so tables are wrong on the other side of the plume edge",
           world_ov=dict(c530=C_COASTAL), cond=lambda w: plume_ratio(w) >= 2.0, cond_txt="plume peak >= 2x base c",
           ranges=dict(c530=(C_COASTAL, C_HARBOUR, R_C))),
    Family("rov_medcal_low", "rov",
           "the robot's turbidity reading is 39 % low (out of its own assumed sigma 0.25 at 2 sigma) at the camera/sonar "
           "crossover c 0.8: tables over-promise camera range, stand-offs too far, misses erase tracks",
           world_ov=dict(c530=C_CROSSOVER, med_bias=MED_BIAS_LOW),
           ranges=dict(c530=(C_CROSSOVER, C_CROSSOVER, R_C), med_bias=(MED_BIAS_LOW, 1 / MED_BIAS_LOW, R_MED))),
    Family("rov_sens_worst", "rov",
           "sonar discrete clutter 3x the modelled rate and the camera worse than its calibration in turbid water: false "
           "sonar contacts lure camera trips; nominal tables over-promise",
           world_ov=dict(c530=C_TURBID, sens=SENS_WORST),
           ranges=dict(c530=(C_TURBID, C_TURBID, R_C), sens=(SENS_WORST, SENS_WORST, R_SENS))),
    Family("rov_fast", "rov",
           "a 0.4-0.5 m/s diver plus a 0.5-0.7 m/s vehicle in current against a 0.72 m/s ROV: it cannot chase, the "
           "belief spreads (diver 0.4, vehicle 0.5) under-predict current-pushed movers, identity needs a close look",
           cond=_f_fast_rov, cond_txt="diver >= 0.4 m/s, vehicle >= 0.5 m/s, current >= 0.08",
           ranges=dict(max_speed=(0.2, 0.7, R_SPD), current=(0.08, 0.15, "generator draws: ROV current 0-0.15 m/s"))),
    Family("rov_crowded", "rov",
           "15+ targets in turbid water: every sonar contact needs a slow close camera look, so the identity backlog, "
           "slot budget and association are under load",
           world_ov=dict(c530=C_TURBID), cond=lambda w: n_targets(w) >= 15, cond_txt="n_targets >= 15",
           ranges=dict(c530=(C_TURBID, C_TURBID, R_C), n_tgt=(15, 17, R_CNT))),
    Family("rov_sparse_late", "rov",
           "few targets and a late-born diver: the learned site density can park the robot before the diver appears",
           world_ov=dict(c530=C_COASTAL), cond=lambda w: n_targets(w) <= 8 and n_late(w) >= 1,
           cond_txt="n_targets <= 8 and >= 1 late birth",
           ranges=dict(c530=(C_COASTAL, C_COASTAL, R_C), n_tgt=(6, 8, R_CNT), n_late=(1, 17, R_BIRTH))),
    Family("rov_kitchen_sink", "rov",
           "combination: harbour water, overcast moonless, worst-corner sensors, turbidity reading 39 % low, 13+ targets",
           world_ov=dict(c530=C_HARBOUR, ambient_lux=LUX_OVERCAST_MOONLESS, sens=SENS_WORST, med_bias=MED_BIAS_LOW),
           cond=lambda w: n_targets(w) >= 13, cond_txt="n_targets >= 13",
           ranges=dict(c530=(C_HARBOUR, C_HARBOUR, R_C), ambient_lux=(1e-4, 1.1e-3, R_AMB),
                       sens=(SENS_WORST, SENS_WORST, R_SENS), med_bias=(MED_BIAS_LOW, 1 / MED_BIAS_LOW, R_MED),
                       n_tgt=(13, 17, R_CNT))),
]

FAMILIES = {"asv": {f.name: f for f in ASV}, "rov": {f.name: f for f in ROV}}


def families(domain, names="all"):
    fam = FAMILIES[domain]
    if names == "all":
        return list(fam.values())
    return [fam[n] for n in names.split(",")]


# ------------------------------------------------------------------------------------------------------------ run
def run(domain, fams, seeds, methods, t_max, out, tuned=True, tuned_tag="", chunk=16, pad=True, key_offset=1000,
        save_traces=True, log=print, knobs_json=""):
    import jax
    import jax.numpy as jnp

    from ..belief import model as M
    from ..belief.pmb import BeliefCfg
    from ..metrics import mapq as MQ
    from . import batch as B
    from . import compare as CP
    from . import suites
    from .runner import make_runner

    suite = suites.real_suite(domain)
    tuned_knobs = CP.load_tuned(domain, tuned_tag) if tuned else {}
    for m, kv in (json.loads(knobs_json) if knobs_json else {}).items():      # explicit overrides (A/B of a flag)
        tuned_knobs[m] = {**tuned_knobs.get(m, {}), **kv}
    # groups that can share one vmapped batch: same WorldCfg and same robot (the runner shares the robot over a batch)
    groups = {}
    for f in fams:
        key = (json.dumps(f.cfg_ov, sort_keys=True), json.dumps(f.robot_kw, sort_keys=True))
        groups.setdefault(key, []).append(f)
    # build worlds once (host numpy), shared by every method
    jobs = {}
    t0 = time.time()
    for key, fl in groups.items():
        cfg = fl[0].cfg()
        items = []
        for f in fl:
            for s in seeds:
                g = f.gen_seed(s, cfg)
                w = gen.make_world(cfg, g, t_max=t_max, **f.world_ov)
                items.append((f, s, g, w))
        jobs[key] = (cfg, items)
    log(f"built {sum(len(v[1]) for v in jobs.values())} worlds in {time.time() - t0:.1f}s, {len(groups)} groups")
    rows = []
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tr_dir = os.path.join(ROOT, "results", "tr")
    tag = os.path.splitext(os.path.basename(out))[0]
    bc0 = BeliefCfg()
    for mname in methods:
        knobs = CP.knobs_for(tuned_knobs, mname)        # derived arms (lumen_lightoff) take their base's knobs
        bc = CP.belief_cfg(bc0, domain, knobs)
        ec = CP.episode_cfg(mname, domain, t_max, knobs)
        if knobs:
            log(f"{mname}: tuned knobs {knobs}")
        for gi, (key, (cfg, items)) in enumerate(jobs.items()):
            robot_kw = json.loads(key[1])
            robot_kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in robot_kw.items()}
            robot = suites.real_robot(domain, **robot_kw)
            pol, params, pinit = CP.method(mname, domain, suite, bc, cfg, robot, t_max)
            params = CP.apply_knobs(params, knobs)
            f_run = make_runner(cfg, bc, ec, suite, pol, params, pinit)
            for c0 in range(0, len(items), chunk):
                part = items[c0:c0 + chunk]
                n_real = len(part)
                if pad and n_real < chunk and len(items) > 0:
                    part = part + [part[-1]] * (chunk - n_real)      # fixed batch shape: one compile per piece
                t1 = time.time()
                worlds = gen.stack([it[3] for it in part])
                keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray([it[2] + key_offset for it in part], jnp.int32))
                b, rs, trs = f_run(worlds, robot, keys)
                trs = jax.tree.map(np.asarray, trs)
                occ_b = np.asarray(b.occ)
                el = time.time() - t1
                if save_traces:
                    os.makedirs(tr_dir, exist_ok=True)
                    np.savez_compressed(os.path.join(tr_dir, f"{tag}_{mname}_g{gi}_c{c0}.npz"),
                                        fam=np.asarray([it[0].name for it in part[:n_real]]),
                                        seeds=np.asarray([it[1] for it in part[:n_real]]),
                                        gen_seeds=np.asarray([it[2] for it in part[:n_real]]),
                                        **{k: v[:n_real] for k, v in trs._asdict().items()})
                for e in range(n_real):
                    f, s, g, w = part[e]
                    tr = jax.tree.map(lambda a: a[e], trs)
                    sc = B.score(tr, B.D0[domain], domain)
                    sc.update(MQ.map_quality(occ_b[e], np.asarray(w.geom.occ), np.asarray(w.home), cfg.h))
                    row = dict(family=f.name, method=mname, domain=domain, seed=s, gen_seed=g, t_max=t_max,
                               **{k: v for k, v in sc.items() if not k.startswith(("curve", "e_grid"))},
                               wall_s=round(el / n_real, 2), **summary(w), **f.params(), **M.model_env())
                    rows.append(row)
                log(f"{domain} {mname:9s} group {gi} chunk {c0}: {n_real} envs in {el:.0f}s  "
                    + " ".join(f"{part[e][0].name}:{rows[-n_real + e]['auc']:.3f}" for e in range(n_real)))
                _write(rows, out)
    _write(rows, out)
    return rows


def _write(rows, out):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def table(rows):
    """Mean auc / auc_e per family x method (text)."""
    fams = list(dict.fromkeys(r["family"] for r in rows))
    meths = list(dict.fromkeys(r["method"] for r in rows))
    lines = ["family".ljust(20) + "".join(f"{m:>20s}" for m in meths)]
    for f in fams:
        cells = []
        for m in meths:
            sub = [r for r in rows if r["family"] == f and r["method"] == m]
            cells.append(f"{np.mean([r['auc'] for r in sub]):.3f}/{np.mean([r['auc_e'] for r in sub]):.3f}"
                         if sub else "-")
        lines.append(f.ljust(20) + "".join(f"{c:>20s}" for c in cells))
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="asv")
    ap.add_argument("--families", default="all", help="comma list of family names, or all")
    ap.add_argument("--seeds", default="0:2", help="stress seeds A:B (mapped to generator seeds per family)")
    ap.add_argument("--fresh", action="store_true", help="fresh-window run (seed guard: lumen/run/seedguard.py)")
    ap.add_argument("--methods", default="lumen,hernandez,stack,frontier,lawn")
    ap.add_argument("--t", type=float, default=600.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--no_pad", action="store_true", help="do not pad the last chunk to --chunk envs")
    ap.add_argument("--no_tuned", action="store_true", help="method defaults instead of results/tuned_<domain>.json")
    ap.add_argument("--tuned_tag", default="")
    ap.add_argument("--key_offset", type=int, default=1000)
    ap.add_argument("--no_traces", action="store_true")
    ap.add_argument("--knobs", default="", help='JSON {method: {param: value}} overriding defaults/tuned knobs')
    ap.add_argument("--list", action="store_true", help="print families, attacks and generator seeds, then exit")
    a = ap.parse_args()
    s0, s1 = map(int, a.seeds.split(":"))
    __import__("lumen.run.seedguard", fromlist=["x"]).check(range(s0, s1), "stress", a.fresh)
    if a.fresh:         # fresh runs: tuned knobs of the method-tag re-tune only (tag "" reads the stale tuned_<d>.json)
        if a.no_tuned:
            raise SystemExit("--fresh runs use the tuned knobs (drop --no_tuned)")
        __import__("lumen.run.compare", fromlist=["x"]).require_tuned(a.domain, a.tuned_tag, a.methods.split(","), True)
    fl = families(a.domain, a.families)
    if a.list:
        for f in fl:
            print(f"{f.name}: {f.attack}\n   overrides {f.params()}\n   gen seeds "
                  f"{[f.gen_seed(s) for s in range(s0, s1)]}")
        raise SystemExit
    out = a.out or os.path.join(ROOT, "results", f"stress_{a.domain}.csv")
    rows = run(a.domain, fl, list(range(s0, s1)), a.methods.split(","), a.t, out, tuned=not a.no_tuned,
               tuned_tag=a.tuned_tag, chunk=a.chunk, pad=not a.no_pad, key_offset=a.key_offset,
               save_traces=not a.no_traces, log=lambda s: print(s, flush=True), knobs_json=a.knobs)
    print(table(rows))
    print(f"wrote {out}")
