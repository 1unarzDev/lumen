"""Dump the planner's capability tables (P_detect, P_identify vs range) at the method tag, for figure sparklines and the
Fig. 1 render-logic check. Read-only use of the exported code (git archive of the tag in /data/lumen/paper_viz/src).

    cd /data/lumen/paper_viz/src && PYTHONPATH=. JAX_PLATFORMS=cpu python <paper>/viz/tables_dump.py \
        --out /data/lumen/paper_viz/tables/tables_<tag>.csv

Mirrors lumen.viz.atlas.tables_for (same TB.build call, same robot, same believed-medium construction); one jit per
slot is reused across conditions. Rows: domain, cond, sensor, shape, lamp, r, pd, pid (= pd * p_shape * p_colour), a=0.
"""
from __future__ import annotations

import argparse
import csv
import os

import jax
import jax.numpy as jnp
import numpy as np

import lumen
from lumen.belief.model import MediumEst
from lumen.plan import tables as TB
from lumen.platform import robot as R
from lumen.run import suites
from lumen.world import catalog as C

COND = {"asv": [("night_moonless", 0.0, 1 / 20000, 0.001), ("full_moon", 0.0, 1 / 20000, 0.1),
                ("fog_200m", 0.0, 1 / 200, 0.001), ("fog_50m", 0.0, 1 / 50, 0.001)],
        "rov": [("c0.4", 0.398, 1e-5, 0.001), ("c0.8", 0.8, 1e-5, 0.001), ("c1.5", 1.5, 1e-5, 0.001)]}
SHAPES = {"ball": C.BALL, "tall": C.TALL, "can": C.CAN, "person": C.PERSON}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("lumen from", os.path.dirname(lumen.__file__), flush=True)
    rows = []
    for domain in ("asv", "rov"):
        suite = suites.real_suite(domain)
        robot = suites.real_robot(domain)
        is_asv = domain == "asv"
        rs = R.init_state(robot.hull, jnp.array([0.0, 0.0, 0.0 if is_asv else -6.0]))
        for slot in suite:
            hh, hv, rmin, rmax = slot.module.fov(slot.spec)
            f = jax.jit(lambda rs_, med_, slot=slot, rmax=rmax, hh=hh: TB.build(
                slot, robot, rs_, med_, 0.0 if is_asv else 1.0, is_asv, jnp.minimum(rmax, 150.0), jnp.minimum(hh, jnp.pi)))
            for cname, c530, iv, amb in COND[domain]:
                tab = f(rs, MediumEst(jnp.asarray(c530), jnp.asarray(iv), jnp.asarray(amb)))
                r = np.asarray(tab.r_grid)
                for sname, si in SHAPES.items():
                    if sname == "person" and not is_asv:
                        continue
                    for li, lev in enumerate(np.asarray(TB.LEVELS)):
                        pd = np.asarray(tab.pd[si, :, 0, li])
                        pid = pd * np.asarray(tab.p_shape[si, :, 0, li]) * np.asarray(tab.p_colour[si, :, 0, li])
                        pdb = np.asarray(tab.pd_beam[si, :, 0, li]) if tab.pd_beam is not None else pd
                        for k in range(len(r)):
                            rows.append(dict(domain=domain, cond=cname, sensor=slot.name, shape=sname, lamp=float(lev),
                                             r=float(r[k]), pd=float(pd[k]), pid=float(pid[k]), pd_beam=float(pdb[k])))
                print(domain, slot.name, cname, "done", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out, len(rows), flush=True)


if __name__ == "__main__":
    main()
