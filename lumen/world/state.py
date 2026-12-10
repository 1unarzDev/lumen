"""Truth world state (SYSTEM.md D5). Planners never see these arrays (REALITY §2).

2.5-D: a 2-D raster with per-cell obstacle top height and seabed height; 3-D positions for everything that senses
or is sensed. Cell (i, j) covers x in [j h, (j+1) h), y in [i h, (i+1) h). Fixed shapes; padded target slots.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp

from ..core.types import TargetPhys

Array = jnp.ndarray

# target motion modes
MOT_MOORED, MOT_DRIFT, MOT_SWIM, MOT_STATIC = 0, 1, 2, 3


@dataclass(frozen=True)
class WorldCfg:
    """Static (Python-level) sizes; one cfg per batch."""
    domain: str            # 'asv' | 'rov'
    nx: int
    ny: int
    h: float               # cell size (m)
    nt: int                # target slots
    dt: float = 0.5        # simulation step (s), SYSTEM.md §3
    ray_samples: int = 192 # samples per ray cast (>= max range / h keeps thin obstacles)

    @property
    def extent(self):
        return self.nx * self.h, self.ny * self.h


class Geometry(NamedTuple):
    occ: Array             # [ny, nx] bool: obstacle column present (land, dock, piling, rock, wreck)
    top: Array             # [ny, nx] obstacle top z (m); meaningful where occ
    floor: Array           # [ny, nx] seabed z (m, negative); -1e3 where irrelevant (ASV open water)
    rho_nir: Array         # scalar: lidar reflectance of geometry surfaces
    sb_db: Array           # scalar: acoustic backscatter strength of geometry/seabed (dB re 1 m^2/m^2)


class MediumField(NamedTuple):
    c530: Array            # [ny, nx] water beam attenuation at 530 nm (1/m); 0 in air domains
    vis_m: Array           # [ny, nx] meteorological visibility in air (m); large underwater (unused)
    fog_kind: Array        # scalar int: 0 fog, 1 haze, 2 smoke (air)
    ambient_lux: Array     # scalar ambient illuminance at the surface (lux)
    kd: Array              # scalar diffuse attenuation of ambient light with depth (1/m)
    sea_state: Array       # scalar Douglas sea state
    rain_mm_h: Array       # scalar rain rate
    current: Array         # [2] surface/water current (m/s)
    wind: Array            # [2] wind at 10 m (m/s)
    c_stir: Array = None   # [ny, nx] thruster-stirred sediment: excess beam attenuation (1/m) ALREADY INCLUDED in
                          # c530 (world/sediment.py keeps c530 = base + c_stir); truth only. None = no stirring
    amb_cct: Array = None  # scalar ambient illuminant colour temperature (K) at the surface: moon 4100, lit
                          # harbour HPS 2050 / LED 4000 (sense/colour.py); None = moonlight


class Targets(NamedTuple):
    pos: Array             # [NT, 3]
    vel: Array             # [NT, 3]
    anchor: Array          # [NT, 3] mooring point / swim waypoint
    alive: Array           # [NT] bool: exists now (born, not departed)
    exposed: Array         # [NT] bool: above water (ASV people diving), or visible at all
    t_birth: Array         # [NT] s
    t_death: Array         # [NT] s (inf = stays)
    motion: Array          # [NT] int motion mode
    speed: Array           # [NT] swim / drift speed scale (m/s)
    hide_rate: Array       # [NT] 1/s rate of becoming unexposed (diving person, target behind waves); 0 = never
    show_rate: Array       # [NT] 1/s rate of becoming exposed again
    gid: Array             # [NT] int truth id (unique per world), -1 for empty slots
    used: Array            # [NT] bool: slot holds a target of this world (alive now or later/earlier)
    phys: TargetPhys       # leaves [NT] (rho [NT, 3])


class World(NamedTuple):
    geom: Geometry
    medium: MediumField
    targets: Targets
    t: Array               # scalar time (s)
    home: Array            # [3] launch point
    sens: Array = None     # [6] true-sensor multipliers vs the robot's nominal model (gen.SENS_*): camera N50, camera
                           # p_max, camera k_struct, thermal N50, thermal sigma_clutter, sonar disc_q. Truth only: the
                           # robot plans with the nominal spec, as a fielded robot plans with its calibration. None = 1
    med_bias: Array = None  # scalar per-mission calibration offset of the robot's camera-based turbidity reading
                            # (gen.med_bias, sense.measure.view_turbidity); truth only. None = 1
