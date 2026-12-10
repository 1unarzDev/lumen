"""Real sensor suites and robots (phys modules from workers 2 and 3). Sources: docs/SOURCES.md sensor rows.

ASV: VLP-16 lidar (memory), machine-vision camera (identity), one Lumen-class lamp on a servo pan/tilt (the
realistic lamp for a 1.34 m boat; SOURCES platform.asv lamp). ROV: Oculus M750d LF sonar (memory), Blue Robotics
low-light HD camera (identity), two Lumen lamps beside the camera.
The camera is a mapping slot: free space out to its lit view range (sense/measure.map_rays, SYSTEM.md D7).
"""
from __future__ import annotations

import math

import jax.numpy as jnp

from ..phys import camera, lamp, lidar, sonar, thermal
from ..platform import specs as P
from ..sense.measure import SensorSlot
from .batch import robot_from


LIDAR_CROP_ASV = 3.0    # m; hull/spray/fog-halo crop (SOURCES sensors.lidar.crop: ASSUMED, SWEPT 1-6)


def real_suite(domain, with_thermal=False):
    if domain == "asv":
        s = (SensorSlot("cam", camera, camera.ASV_BFS31S4C, "cam", "cam", True),
             SensorSlot("lidar", lidar, lidar.vlp16(), "lidar", "fixed", True, crop_r=LIDAR_CROP_ASV))
        if with_thermal:
            s = s + (SensorSlot("thermal", thermal, thermal.boson640(), "thermal", "cam", False),)
        return s
    return (SensorSlot("cam", camera, camera.UW_LOWLIGHT_HD, "cam", "cam", True),
            SensorSlot("sonar", sonar, sonar.oculus_m750d("lf", range_m=40.0), "sonar", "fixed", True))


def real_robot(domain, battery_wh=None, **kw):
    """battery_wh: optional battery override (energy-limited missions; default = the platform's real battery)."""
    L = lamp.LUMEN_R2
    hk = {} if battery_wh is None else dict(battery_wh=float(battery_wh))
    if domain == "asv":
        lay = P.layout_asv(**kw)
        return robot_from(P.hull_asv(**hk), lay, [L.flux_lm_max, 0.0], [math.degrees(L.half_air)] * 2,
                          [L.power_w_max, 0.0])
    return robot_from(P.hull_rov(**hk), P.layout_rov(**kw), [L.flux_lm_max] * 2, [math.degrees(L.half_water)] * 2,
                      [L.power_w_max] * 2)


# ---------------------------------------------------------------------------------------------------- team rosters
# Fixed, uneven hardware per robot (REALITY §1; BRIEF scope order "then fixed uneven teams"). A roster is data: a list
# of member kinds. All members of a team share one UNION suite (same sensor models per slot); a member without a
# device has that mount absent (present = 0), so its tables and truth looks give nothing for that slot and the
# vmapped code needs no per-robot branching. Prices are approximate list prices (USD) for the equal-cost comparison
# (no free hardware purchase per episode): Oculus M750d 25,365 (Charpie ROV list, 2025); every other price is
# ASSUMED (vendor list prices, rounded); the cost study reports the ratio.
MEMBERS = {
    # name: (domain, layout kwargs, priced devices)
    "rov_full": ("rov", dict(), ("hull_rov", "sonar_m750d", "cam_uw", "lamp", "lamp", "modem_m64")),
    "rov_cam2lamp": ("rov", dict(sonar=False), ("hull_rov", "cam_uw", "lamp", "lamp", "modem_m64")),
    "rov_sonar": ("rov", dict(camera=False, lamps_on=False), ("hull_rov", "sonar_m750d", "modem_m64")),
    "rov_lamp": ("rov", dict(camera=False, sonar=False), ("hull_rov", "lamp", "lamp", "modem_m64")),
    "asv_full": ("asv", dict(), ("hull_asv", "lidar_vlp16", "cam_bfs", "lamp", "radio_rfd900x")),
    "asv_lidar": ("asv", dict(camera=False, lamp=False), ("hull_asv", "lidar_vlp16", "radio_rfd900x")),
    "asv_cam": ("asv", dict(lidar=False), ("hull_asv", "cam_bfs", "lamp", "radio_rfd900x")),
}
PRICE_USD = {"hull_rov": 8000.0, "sonar_m750d": 25365.0, "cam_uw": 120.0, "lamp": 170.0, "modem_m64": 1300.0,
             "hull_asv": 6000.0, "lidar_vlp16": 4000.0, "cam_bfs": 700.0, "radio_rfd900x": 270.0}
ROSTERS = {
    "rov_single": ["rov_full"],
    "rov_uneven": ["rov_cam2lamp", "rov_sonar", "rov_sonar", "rov_lamp"],     # brief example: 1 camera robot
    "rov_cue": ["rov_full", "rov_cam2lamp", "rov_cam2lamp"],                  # one sonar cues two camera robots
    "rov_camsonar": ["rov_cam2lamp", "rov_sonar", "rov_sonar"],               # single camera + sonar cues
    "rov_cam1": ["rov_cam2lamp"],                                             # the camera robot alone
    "rov_homog2": ["rov_full", "rov_full"],
    "rov_homog3": ["rov_full", "rov_full", "rov_full"],
    "asv_single": ["asv_full"],
    "asv_uneven": ["asv_full", "asv_lidar", "asv_lidar"],                     # brief example
    "asv_cue": ["asv_full", "asv_cam", "asv_cam"],                            # one lidar cues two camera boats
    "asv_homog2": ["asv_full", "asv_full"],
    "asv_homog3": ["asv_full", "asv_full", "asv_full"],
}


def roster_cost(name):
    return sum(PRICE_USD[d] for m in ROSTERS[name] for d in MEMBERS[m][2])


def roster(name, battery_wh=None):
    """(domain, union suite, robots stacked on a leading [NR] axis, member names)."""
    import jax
    mem = ROSTERS[name]
    dom = MEMBERS[mem[0]][0]
    assert all(MEMBERS[m][0] == dom for m in mem), "one domain per roster"
    robots = [real_robot(dom, battery_wh=battery_wh, **MEMBERS[m][1]) for m in mem]
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *robots)
    return dom, real_suite(dom), stacked, list(mem)
