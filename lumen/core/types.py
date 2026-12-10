"""Shared types for the lumen fast tier (SYSTEM.md D1, D3).

Every type is a NamedTuple of JAX/numpy arrays so it is a pytree: functions are written for ONE sensor and ONE
target and vectorized with jax.vmap by callers. Units are SI (SYSTEM.md §3): metres, seconds, radians, lumens,
lux, cd/m^2, dB re 1 uPa @ 1 m. World frame ENU, z up, water surface z = 0.

The capability interface (D1) every sensor module in lumen/phys implements:

    capability(spec, pose: SensorPose, lights: Lights, light_vis [L], tgt_pos [3], tgt: TargetPhys,
               medium: Medium) -> Capability

`light_vis[l]` in [0, 1] is the fraction of lamp l's light that reaches the target (occlusion computed by the
caller: truth ray cast in the simulator, believed occupancy in the planner). Sensor-to-target line of sight is also
the caller's job and multiplies p_det. Non-optical sensors ignore lights. Each sensor module also provides

    clutter_density(spec, pose, medium, ctx: ClutterCtx, r [NR]) -> [NR] false alarms per m^2 of footprint per look
    max_map_range(spec, pose, medium, surface: SurfacePhys) -> scalar range at which geometry is still returned

and the module's spec NamedTuple (owned by that module) with every field traced to docs/SOURCES.md.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

Array = jnp.ndarray

# identity attributes a sensor may report (Capability.p_attr index)
ATTR_SHAPE, ATTR_COLOUR, ATTR_WARM = 0, 1, 2
N_ATTR = 3
# colour bands for optics
BAND_R, BAND_G, BAND_B = 0, 1, 2
N_BAND = 3


class Medium(NamedTuple):
    """Optical/acoustic state of the medium along one sensor-target path (path-averaged by the caller)."""
    c: Array            # [3] beam attenuation per visible band R, G, B (1/m)
    omega: Array        # [3] single-scattering albedo per band
    g: Array            # Henyey-Greenstein asymmetry (forward lobe)
    back_beta: Array    # two-term HG back-lobe weight (fog/haze glory); 0 for water
    back_g2: Array      # back-lobe asymmetry
    c_nir: Array        # extinction at the lidar wavelength (905 nm) (1/m)
    beta_pi_nir: Array  # volume backscatter coefficient at 180 deg, 905 nm (1/(m sr))
    c_lwir: Array       # LWIR (8-14 um) extinction (1/m); large in water
    alpha_ac: Array     # acoustic absorption at the sonar frequency (dB/m); used only when is_water
    ambient_lux: Array  # ambient illuminance at the scene (lux): night sky, moon, depth-attenuated daylight
    is_water: Array     # 1.0 water (n = 1.33, sonar works, thermal does not), 0.0 air


class TargetPhys(NamedTuple):
    """Physical attributes of one target (truth in the simulator; a hypothesis in the planner)."""
    width: Array        # horizontal critical dimension (m)
    height: Array       # vertical extent (m); for floating targets the part above the waterline
    rho: Array          # [3] diffuse reflectance per visible band (this is the target's colour)
    rho_nir: Array      # diffuse reflectance at 905 nm
    retro: Array        # retroreflective peak gain over Lambertian (0 = none)
    ts_db: Array        # acoustic target strength (dB re 1 m^2)
    dT_K: Array         # apparent LWIR temperature contrast vs local background (K)
    shape: Array        # int: shape/category id (attribute 0)
    colour: Array       # int: colour id (attribute 1)
    warm: Array         # int 0/1: warm-bodied (attribute 2)


class SurfacePhys(NamedTuple):
    """A geometry surface (wall, piling, shoreline, seabed) for map-evidence range."""
    rho_nir: Array      # lidar reflectance
    ts_db_m2: Array     # acoustic backscatter strength per unit area (dB re 1 m^2/m^2)


class SensorPose(NamedTuple):
    pos: Array          # [3] sensor optical/acoustic centre in world frame (m)
    R: Array            # [3, 3] world-from-sensor rotation; sensor frame: x boresight, y left, z up


class Lights(NamedTuple):
    """L lamp slots (pad with on = 0). All lamps of the scene, own and teammates'."""
    pos: Array          # [L, 3] (m)
    axis: Array         # [L, 3] unit beam axis
    half_angle: Array   # [L] half-power half angle in the medium (rad)
    flux_lm: Array      # [L] luminous flux while on (after dimming / during a strobe pulse) (lm)
    duty: Array         # [L] fraction of time on (1 = continuous); energy scales with flux * duty
    sync_id: Array      # [L] int; a strobed lamp illuminates a camera's exposure fully only if sync ids match
    on: Array           # [L] 0/1 mask


class ClutterCtx(NamedTuple):
    """Environment context for false alarms."""
    sea_state: Array        # Douglas sea state (spray, wave returns, surface glint)
    rain_mm_h: Array        # rain rate
    bottom_depth: Array     # water depth below the sensor (m), inf in open air
    bottom_sb_db: Array     # seabed backscatter strength (dB re 1 m^2/m^2)
    clutter_density: Array  # discrete target-like clutter objects per m^2 (rocks, tyres, debris)
    speed_mps: Array = 0.0  # own speed through the water (m/s): boat-generated wash near the hull (lidar).
                            #   Optional (default 0 = stationary) so positional 5-field callers keep working.


class Capability(NamedTuple):
    """What one look of one sensor can tell about one target (SYSTEM.md D1)."""
    p_det: Array        # probability this look reports a detection of the target (before LOS)
    p_attr: Array       # [N_ATTR] probability the reported attribute value is correct given a detection;
                        #   0 means the sensor reports nothing about that attribute
    sigma_r: Array      # range standard deviation (m)
    sigma_xr: Array     # horizontal cross-range standard deviation (m)
    sigma_z: Array      # vertical standard deviation (m) (large when the sensor has no elevation resolution)
    in_fov: Array       # 0/1 geometric field-of-view and range-window mask (already folded into p_det)
    snr: Array          # diagnostic: the governing signal-to-noise ratio (linear)
    n_px: Array         # diagnostic: pixels (camera/thermal) or points (lidar) or beams (sonar) on target


def no_capability() -> Capability:
    z = jnp.zeros(())
    return Capability(z, jnp.zeros(N_ATTR), jnp.full((), 1e3), jnp.full((), 1e3), jnp.full((), 1e3), z, z, z)
