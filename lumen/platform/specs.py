"""Platform instances as data (SYSTEM.md D6): hulls and mount layouts. Sources: docs/SOURCES.md platform.*.

Device specs (camera, lamps, lidar, sonar, thermal) come from lumen/phys modules; a roster entry picks a hull, a
mount layout and device names. Arrangement studies (D13) vary the mount fields (offsets, pan/tilt, which devices).
"""
from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from .robot import HULL_ASV, HULL_ROV, NL, Hull, Mount

D2R = math.pi / 180.0


def _f(x):
    return jnp.asarray(x, jnp.float32)


def hull_asv(battery_wh=500.0):
    """RoboBoat-class ~30 kg ASV. v_max and yaw-rate envelope from CRANE characterized boat profile
    (Tools/Characterization/profiles/characterized.json envelope surge 2.5 m/s, yaw 1.9 rad/s); search speed set by
    the command. Battery/power ASSUMED (swept)."""
    return Hull(kind=jnp.int32(HULL_ASV), v_max=_f(2.0), v_sway=_f(0.0), v_heave=_f(0.0), a_max=_f(0.5),
                yaw_rate=_f(1.0), hotel_w=_f(40.0), prop_w=_f(400.0), battery_wh=_f(battery_wh),
                nav_kind=jnp.int32(0), nav_sigma=_f(1.5), nav_tau=_f(60.0), nav_drift=_f(0.0),
                roll_amp=_f(1.2 * D2R), pitch_amp=_f(0.8 * D2R), wave_T=_f(2.5), radius=_f(0.8))


def hull_rov(nav="dvl75", battery_wh=266.0):
    """BlueROV2 Heavy: surge 0.72, sway 0.63, heave 0.71 m/s (von Benzon et al. 2022 Table 4, via CRANE
    domains/sub/profiles/generic_rov8.json); 266 Wh pack; hotel/propulsion split from water.yaml (ASSUMED split);
    DVL-75 5 % / DVL A50 1 % of distance (water.yaml nav_sensing sources)."""
    drift = {"dvl75": 0.05, "a50": 0.01}[nav]
    return Hull(kind=jnp.int32(HULL_ROV), v_max=_f(0.72), v_sway=_f(0.63), v_heave=_f(0.71), a_max=_f(0.3),
                yaw_rate=_f(0.8), hotel_w=_f(15.0), prop_w=_f(85.0), battery_wh=_f(battery_wh),
                nav_kind=jnp.int32(1), nav_sigma=_f(0.0), nav_tau=_f(1.0), nav_drift=_f(drift),
                roll_amp=_f(0.0), pitch_amp=_f(0.0), wave_T=_f(5.0), radius=_f(0.35))


def mount(present=True, offset=(0, 0, 0), yaw0=0.0, pitch0=0.0, pan=(0.0, 0.0), tilt=(0.0, 0.0), slew=0.0,
          bias=(0.0, 0.0)):
    return Mount(present=_f(1.0 if present else 0.0), offset=_f(offset), yaw0=_f(yaw0), pitch0=_f(pitch0),
                 pan_lim=_f(pan), tilt_lim=_f(tilt), slew=_f(slew), bias=_f(bias))


ABSENT = dict(present=False)


def stack_mounts(ms):
    return Mount(*[jnp.stack([getattr(m, f) for m in ms]) for f in Mount._fields])


def layout_asv(camera_pan_tilt=False, light_pan_tilt=True, lidar_bias_deg=(0.0, 0.0), cam_bias_deg=(0.0, 0.0),
               camera=True, lidar=True, lamp=True, thermal=False):
    """ASV layout: VLP-16 on a ~1 m mast, forward camera (fixed = field practice, or on a pan/tilt unit),
    searchlight on a pan/tilt unit. Heights/slews ASSUMED (SOURCES platform.asv.layout)."""
    cam = mount(present=camera, offset=(0.5, 0.0, 0.8), pan=(-170 * D2R, 170 * D2R) if camera_pan_tilt else (0, 0),
                tilt=(-30 * D2R, 30 * D2R) if camera_pan_tilt else (0, 0), slew=1.0 if camera_pan_tilt else 0.0,
                bias=(cam_bias_deg[0] * D2R, cam_bias_deg[1] * D2R))
    lidar = mount(present=lidar, offset=(0.2, 0.0, 1.0), bias=(lidar_bias_deg[0] * D2R, lidar_bias_deg[1] * D2R))
    sonar = mount(**ABSENT)
    # LWIR core beside the camera on the same (fixed or pan/tilt) head; slot pt = 'cam' (ASSUMED, SOURCES platform.asv)
    thermal = mount(present=thermal, offset=(0.5, 0.0, 0.85), pan=(-170 * D2R, 170 * D2R) if camera_pan_tilt else (0, 0),
                    tilt=(-30 * D2R, 30 * D2R) if camera_pan_tilt else (0, 0), slew=1.0 if camera_pan_tilt else 0.0)
    # Lumen-class lamp on a hobby-servo pan/tilt (SER-2010: +-70 deg, 316-500 deg/s unloaded; 50 % load derate ASSUMED)
    lamp0 = mount(present=lamp, offset=(0.6, 0.0, 0.9), pan=(-70 * D2R, 70 * D2R) if light_pan_tilt else (0, 0),
                  tilt=(-30 * D2R, 20 * D2R) if light_pan_tilt else (0, 0), slew=2.75 if light_pan_tilt else 0.0,
                  pitch0=-2 * D2R)
    lamps = stack_mounts([lamp0, mount(**ABSENT)])
    return dict(cam=cam, lidar=lidar, sonar=sonar, thermal=thermal, lamps=lamps)


def layout_rov(boom_m=0.0, lamp_pan_tilt=False, sonar=True, camera=True, lamps_on=True, sonar_pitch_deg=-25.0):
    """BlueROV2 layout: tilt-only camera (+-90 deg), two Lumen lamps beside it on the frame (fixed, forward), or one
    on a boom of length boom_m to the side (arrangement variable), forward-looking sonar pitched down 25 deg so the
    20 deg beam's centre meets the seabed at ~5.4 m from 2.5 m altitude (its P_d 0.5 range); SWEPT -10..-35."""
    cam = mount(present=camera, offset=(0.2, 0.0, 0.0), tilt=(-90 * D2R, 90 * D2R), slew=1.0)
    l0 = mount(present=lamps_on, offset=(0.15, 0.17 + boom_m, 0.05),
               pan=(-90 * D2R, 90 * D2R) if lamp_pan_tilt else (0, 0),
               tilt=(-90 * D2R, 90 * D2R) if lamp_pan_tilt else (0, 0), slew=1.0 if lamp_pan_tilt else 0.0)
    l1 = mount(present=lamps_on, offset=(0.15, -0.17, 0.05),
               tilt=(-90 * D2R, 90 * D2R) if lamp_pan_tilt else (0, 0), slew=1.0 if lamp_pan_tilt else 0.0)
    son = mount(present=sonar, offset=(0.2, 0.0, 0.15), pitch0=sonar_pitch_deg * D2R)
    return dict(cam=cam, lidar=mount(**ABSENT), sonar=son, thermal=mount(**ABSENT), lamps=stack_mounts([l0, l1]))
