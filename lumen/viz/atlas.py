"""Capability atlas (M0 check): P_detect and P_identify vs range for each sensor across media and lamp levels.

    python -m lumen.viz.atlas      -> results/atlas_<domain>.png and results/atlas.csv
Uses the planner's capability tables (plan/tables.py), i.e. the same numbers the scheduler reasons with.
"""
from __future__ import annotations

import csv
import os

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..belief.model import MediumEst
from ..platform import robot as R
from ..plan import tables as TB
from ..run import suites
from ..world import catalog as C

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COND = {"asv": [("clear night 1 mlx", 0.0, 1 / 20000, 0.001), ("full moon", 0.0, 1 / 20000, 0.1),
                ("haze 1 km", 0.0, 1 / 1000, 0.001), ("fog 200 m", 0.0, 1 / 200, 0.001), ("fog 50 m", 0.0, 1 / 50, 0.001)],
        "rov": [("clear c=0.15", 0.151, 1e-5, 0.001), ("coastal c=0.4", 0.398, 1e-5, 0.001), ("murky c=0.8", 0.8, 1e-5, 0.001),
                ("very turbid c=1.5", 1.5, 1e-5, 0.001), ("harbour c=2.2", 2.19, 1e-5, 0.001)]}


def tables_for(domain, cond):
    suite = suites.real_suite(domain)
    robot = suites.real_robot(domain)
    is_asv = domain == "asv"
    z = 0.0 if is_asv else -6.0
    rs = R.init_state(robot.hull, jnp.array([0.0, 0.0, z]))
    out = {}
    for name, c530, iv, amb in cond:
        med = MediumEst(jnp.asarray(c530), jnp.asarray(iv), jnp.asarray(amb))
        tabs = {}
        for slot in suite:
            hh, hv, rmin, rmax = slot.module.fov(slot.spec)
            tabs[slot.name] = jax.jit(lambda rs_, med_: TB.build(slot, robot, rs_, med_, 0.0 if is_asv else 1.0, is_asv,
                                                                 jnp.minimum(rmax, 120.0), jnp.minimum(hh, jnp.pi)))(rs, med)
        out[name] = tabs
    return out


def main():
    rows = []
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    for domain in ("asv", "rov"):
        T = tables_for(domain, COND[domain])
        sensors = list(next(iter(T.values())).keys())
        fig, ax = plt.subplots(len(sensors), 3, figsize=(15, 4 * len(sensors)), squeeze=False)
        for si, sn in enumerate(sensors):
            for ci, (cname, tabs) in enumerate(T.items()):
                tab = tabs[sn]
                r = np.asarray(tab.r_grid)
                for li, lev in enumerate(np.asarray(TB.LEVELS)):
                    if sn != "cam" and li > 0:
                        continue
                    pd = np.asarray(tab.pd[C.BALL, :, 0, li])
                    pid = pd * np.asarray(tab.p_shape[C.BALL, :, 0, li]) * np.asarray(tab.p_colour[C.BALL, :, 0, li])
                    pp = np.asarray(tab.pd[C.PERSON, :, 0, li])
                    ls = ["-", "--", "-.", ":"][li]
                    col = f"C{ci}"
                    lbl = f"{cname}" + (f" lamp {lev:.2f}" if sn == "cam" else "")
                    ax[si, 0].plot(r, pd, ls, color=col, label=lbl if li in (0, 3) else None)
                    ax[si, 1].plot(r, pid, ls, color=col)
                    ax[si, 2].plot(r, pp, ls, color=col)
                    for k in range(len(r)):
                        rows.append(dict(domain=domain, sensor=sn, cond=cname, lamp=float(lev), r=float(r[k]),
                                         pd_ball=float(pd[k]), pid_ball=float(pid[k]), pd_person=float(pp[k])))
            ax[si, 0].set_title(f"{domain} {sn}: P(detect) ball")
            ax[si, 1].set_title(f"{domain} {sn}: P(detect & shape & colour) ball")
            ax[si, 2].set_title(f"{domain} {sn}: P(detect) person")
            for a in ax[si]:
                a.set_xlabel("range (m)")
                a.set_ylim(-0.02, 1.02)
                a.grid(alpha=0.3)
            ax[si, 0].legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(os.path.join(ROOT, "results", f"atlas_{domain}.png"), dpi=70)
        plt.close(fig)
    with open(os.path.join(ROOT, "results", "atlas.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote results/atlas_*.png, results/atlas.csv")


if __name__ == "__main__":
    main()
