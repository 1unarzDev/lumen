"""Detect / identify ranges per sensor and condition from lumen's capability tables at the method tag (group B).

Runs the tagged code exported to /data/lumen/paper_viz/srcB (git archive paper-method-v1-code), never ~/lumen:
    systemd-run --user --scope -p MemoryMax=6G env XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu \
        ~/lumen/.venv/bin/python papers/lumen_v1/viz/extract_ranges.py
Writes
    /data/lumen/paper_viz/ranges/curves.csv   P(detect) and P(identify) vs range, on-axis, per domain/sensor/cond/lamp
    papers/lumen_v1/viz/ranges.json           range at P = 0.5 (detect, identify) per domain/sensor/cond/lamp

Same function as lumen.viz.atlas (plan.tables.build on the real suite and robot, canonical pose, ball target, on-axis,
wave phases averaged), with two sampling changes for a smooth figure: a 160-point range grid (tables use 24) and the
on-axis column only (a = 0). The rotation-rate axis is skipped: its W = 0 slice IS the table (tables.py), so this is
the no-turn table. "identify" = P(detect) x P(shape) x P(colour), as in the atlas.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
SRC = os.environ.get("LUMEN_SRC", "/data/lumen/paper_viz/srcB")
sys.path.insert(0, SRC)
OUT = "/data/lumen/paper_viz/ranges"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from lumen.belief.model import MediumEst  # noqa: E402
from lumen.platform import robot as R  # noqa: E402
from lumen.plan import tables as TB  # noqa: E402
from lumen.run import suites  # noqa: E402
from lumen.world import catalog as C  # noqa: E402

NR_FINE = int(os.environ.get("NR_FINE", "160"))
TB.NR, TB.NA = NR_FINE, 1                 # finer range sampling, on-axis column only (sampling, not the model)
TB.W_GRID = np.array([0.0], np.float32)   # the W = 0 slice (= the table without the rate axis)

# (name, c530 /m, 1/visibility 1/m, ambient lux). ASV: regime grid (vis x lux); ROV: regime grid (c530 x lux).
ASV_VIS = [("20 km", 20000.0), ("1 km", 1000.0), ("200 m", 200.0), ("50 m", 50.0)]
ASV_LUX = [3.0, 0.1, 0.001]
ROV_C = [0.15, 0.4, 0.8, 1.5, 2.2]
ROV_LUX = [0.1, 0.001]
CONDS = {
    "asv": [dict(cond=f"vis {vn}, {lx:g} lx", vis_m=v, ambient_lux=lx, c530=0.0, inv_vis=1.0 / v)
            for vn, v in ASV_VIS for lx in ASV_LUX],
    "rov": [dict(cond=f"c {c:g}/m, {lx:g} lx", c530=c, ambient_lux=lx, inv_vis=1e-5) for c in ROV_C for lx in ROV_LUX],
}


def p_cross(r, p, thr=0.5):
    """(r_near, r_far): the span where p >= thr (linear interpolation at both ends); (nan, nan) if never."""
    ok = p >= thr
    if not ok.any():
        return float("nan"), float("nan")
    i_far = np.nonzero(ok)[0][-1]
    i_near = np.nonzero(ok)[0][0]
    if i_far + 1 < len(r):
        r0, r1, p0, p1 = r[i_far], r[i_far + 1], p[i_far], p[i_far + 1]
        rf = r0 + (thr - p0) * (r1 - r0) / (p1 - p0) if p1 != p0 else r0
    else:
        rf = r[-1]
    if i_near > 0:
        r0, r1, p0, p1 = r[i_near - 1], r[i_near], p[i_near - 1], p[i_near]
        rn = r0 + (thr - p0) * (r1 - r0) / (p1 - p0) if p1 != p0 else r1
    else:
        rn = r[0]
    return float(rn), float(rf)


SUMMARY_KEYS = {  # name -> (domain, sensor, cond, lamp); ball target. For Fig. 1 overlays / Fig. 5 headers / text.
    "asv_lidar_clear": ("asv", "lidar", "vis 20 km, 0.001 lx", 0.0),
    "asv_lidar_fog50": ("asv", "lidar", "vis 50 m, 0.001 lx", 0.0),
    "asv_cam_lamp_clear_night": ("asv", "cam", "vis 20 km, 0.001 lx", 1.0),
    "asv_cam_lamp_fog50_night": ("asv", "cam", "vis 50 m, 0.001 lx", 1.0),
    "asv_cam_nolamp_moon": ("asv", "cam", "vis 20 km, 0.1 lx", 0.0),
    "asv_cam_nolamp_dark": ("asv", "cam", "vis 20 km, 0.001 lx", 0.0),
    "rov_sonar": ("rov", "sonar", "c 0.4/m, 0.001 lx", 0.0),
    "rov_cam_lamps_c0.15": ("rov", "cam", "c 0.15/m, 0.001 lx", 1.0),
    "rov_cam_lamps_c0.4": ("rov", "cam", "c 0.4/m, 0.001 lx", 1.0),
    "rov_cam_lamps_c0.8": ("rov", "cam", "c 0.8/m, 0.001 lx", 1.0),
    "rov_cam_lamps_c1.5": ("rov", "cam", "c 1.5/m, 0.001 lx", 1.0),
    "rov_cam_lamps_c2.2": ("rov", "cam", "c 2.2/m, 0.001 lx", 1.0),
}


def summary(rows):
    """Ball-target ranges at P = 0.5 (m; NaN = never reaches 0.5): {name: {detect_near, detect_far, identify_far}}."""
    out = {}
    for name, (d, sn, cond, lev) in SUMMARY_KEYS.items():
        for r in rows:
            if (r["domain"], r["sensor"], r["cond"], r.get("shape")) == (d, sn, cond, "ball") and abs(r["lamp"] - lev) < 1e-6:
                out[name] = dict(cond=cond, lamp=lev, detect_near=round(r["detect_near"], 2),
                                 detect_far=round(r["detect_far"], 2), identify_far=round(r["identify_far"], 2))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    curves, ranges = [], {"source": "lumen capability tables (plan.tables.build) at git tag paper-method-v1-code",
                          "target": "per catalog shape (figures use ball = 0.45 m ball), on-axis, canonical pose, wave phases averaged",
                          "threshold": 0.5, "lamp_levels": [float(x) for x in np.asarray(TB.LEVELS)],
                          "identify": "P(detect) x P(shape) x P(colour)", "nr_fine": NR_FINE, "rows": []}
    for domain in ("asv", "rov"):
        suite = suites.real_suite(domain)
        robot = suites.real_robot(domain)
        is_asv = domain == "asv"
        rs = R.init_state(robot.hull, jnp.array([0.0, 0.0, 0.0 if is_asv else -6.0]))
        for slot in suite:
            hh, hv, rmin, rmax = slot.module.fov(slot.spec)
            r_max = float(min(float(rmax), 120.0))
            t0 = time.time()
            f = jax.jit(lambda c, iv, amb: TB.build(slot, robot, rs, MediumEst(c, iv, amb), 0.0 if is_asv else 1.0,
                                                     is_asv, jnp.asarray(r_max), jnp.minimum(hh, jnp.pi)))
            for k, cd in enumerate(CONDS[domain]):
                tab = f(jnp.asarray(cd["c530"], jnp.float32), jnp.asarray(cd["inv_vis"], jnp.float32),
                        jnp.asarray(cd["ambient_lux"], jnp.float32))
                r = np.asarray(tab.r_grid)
                for li, lev in enumerate(np.asarray(TB.LEVELS)):
                    if slot.name != "cam" and li > 0:
                        continue
                    for k_s, shape in enumerate(C.SHAPES):
                        pd = np.asarray(tab.pd[k_s, :, 0, li])
                        pdb = np.asarray((tab.pd if tab.pd_beam is None else tab.pd_beam)[k_s, :, 0, li])
                        psh = np.asarray(tab.p_shape[k_s, :, 0, li])
                        pco = np.asarray(tab.p_colour[k_s, :, 0, li])
                        pid = pd * psh * pco
                        pidb = pdb * psh * pco
                        for j in range(len(r)):
                            curves.append(dict(domain=domain, sensor=slot.name, shape=shape, cond=cd["cond"],
                                               c530=cd["c530"], vis_m=cd.get("vis_m", ""),
                                               ambient_lux=cd["ambient_lux"], lamp=float(lev), r=float(r[j]),
                                               pd=float(pd[j]), pid=float(pid[j]), pd_beam=float(pdb[j]),
                                               pid_beam=float(pidb[j]), p_shape=float(psh[j]),
                                               p_colour=float(pco[j])))
                        dn, df = p_cross(r, pd)
                        inn, idf = p_cross(r, pid)
                        _, hdf = p_cross(r, pd, 0.5 * float(pd.max())) if pd.max() > 0 else (0, float("nan"))
                        _, bdf = p_cross(r, pdb)
                        _, bif = p_cross(r, pidb)
                        ranges["rows"].append(dict(domain=domain, sensor=slot.name, shape=shape, cond=cd["cond"],
                                                   c530=cd["c530"], vis_m=cd.get("vis_m"),
                                                   ambient_lux=cd["ambient_lux"], lamp=float(lev),
                                                   detect_near=dn, detect_far=df, identify_near=inn,
                                                   identify_far=idf, detect_far_halfmax=hdf,
                                                   beam_detect_far=bdf, beam_identify_far=bif,
                                                   pd_max=float(pd.max()), pid_max=float(pid.max()), r_max=r_max))
                print(f"{domain} {slot.name} {cd['cond']}: built ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(OUT, "curves.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curves[0].keys()))
        w.writeheader()
        w.writerows(curves)
    ranges["summary"] = summary(ranges["rows"])
    with open(os.path.join(HERE, "ranges.json"), "w") as fh:
        json.dump(ranges, fh, indent=1, allow_nan=True)
    print("wrote", os.path.join(OUT, "curves.csv"), os.path.join(HERE, "ranges.json"))


if __name__ == "__main__":
    main()
