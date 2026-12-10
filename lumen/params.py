"""Domain profiles for F0 (schema: docs/design/f0_spec.md §6).

`load_domain(name)` reads `lumen/domains/<name>.yaml` (owned by the PARAMS worker) and deep-merges it over the
built-in placeholder profile `default_domain(name)`. Every value in the placeholder is an ASSUMPTION chosen only so
the simulator runs with plausible magnitudes; YAML values (which cite sources) always win. Fields that were not
supplied by YAML are listed in `DomainProfile.assumed_fields`.

Extra keys beyond the §6 schema live under `sim:` (F0 numerical/model knobs) and are also overridable from YAML.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DOMAIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "domains")

# --------------------------------------------------------------------------------------------------------------
# Placeholder profiles. ALL VALUES ASSUMPTION unless a YAML overrides them.
# --------------------------------------------------------------------------------------------------------------
_SIM_DEFAULTS = {
    "c_inc": 1.0,            # ASSUMPTION: target facet faces the light (constant incidence factor)
    "retro_cone_deg": 2.0,   # ASSUMPTION: retro-reflection lobe half-width (observation angle)
    "ambient_e": 0.0,        # ASSUMPTION: darkness (ambient electrons/px/exposure)
    "r_cam_max_m": None,     # camera evaluation cutoff in m (None = whole map; beyond it P_d is treated as 0)
    "n_quad": 16,            # backscatter Gauss-Legendre nodes per ray segment (spec: 16-32)
    "pd_floor": 1e-7,        # cells whose no-backscatter P_d upper bound is below this get P_d = 0
    "thermal_snr_th": 3.0,   # ASSUMPTION
    "thermal_snr_s": 1.0,    # ASSUMPTION
}

_CAMERA = {"fov_deg": 70.0, "f_px": 1000.0, "pixel_um": 2.9, "read_noise_e": 2.0, "k_cam": 1.0,
           "snr_th": 5.0, "snr_s": 1.0, "n50_px": 16.0, "n_cap": 25.0, "power_w": 2.0, "cost_usd": 300.0,
           "mass_kg": 0.1}
_LIGHT = {"flux_lm_max": 2000.0, "eta_lm_per_w": 100.0, "beam_half_deg": [10.0, 20.0, 40.0, 60.0], "s0_m": 0.3,
          "power_w_max": 20.0, "cost_usd": 200.0, "mass_kg": 0.3}

_PLACEHOLDERS: dict[str, dict[str, Any]] = {
    "water": {
        "name": "water",
        "medium_bands": {
            "dark": {"sigma": 0.0, "omega": 0.9, "g": 0.92},
            "clear": {"sigma": 0.1, "omega": 0.8, "g": 0.92},
            "moderate": {"sigma": 0.2, "omega": 0.85, "g": 0.92},
            "turbid": {"sigma": 0.4, "omega": 0.9, "g": 0.92},
            "very_turbid": {"sigma": 1.0, "omega": 0.9, "g": 0.92},
        },
        "modalities": {
            "camera": dict(_CAMERA, k_cam=1.46),   # ASSUMPTION fitted: dark-target headlamp r50 = 3.5 m at sigma 0.4
            "light": dict(_LIGHT),
            "sonar": {"fov_deg": 120.0, "r_max_m": 30.0, "pd_r50_m": 20.0, "pd_slope": 3.0,
                      "p_fa_per_clutter": 0.3, "pos_err_frac": 0.05, "power_w": 15.0, "cost_usd": 4000.0,
                      "mass_kg": 1.0},
        },
        "platform": {"speed_mps": 1.0, "hotel_w": 20.0, "move_w": 40.0, "base_cost_usd": 5000.0,
                     "nav_sensing": {"cost_usd": 500.0, "power_w": 5.0}, "battery_wh": 500.0},
        "targets": {"albedo_by_class": {"dark": 0.1, "light": 0.5, "retro": 0.1}, "retro_gain": 50.0,
                    "size_m": 0.5},
        "clutter_density_per_100m2": [0.0, 0.5, 2.0],
        "calib": {},
        "sources": {"all": "ASSUMPTION (placeholder in lumen/params.py; replace with lumen/domains/water.yaml)"},
    },
    "drone": {
        "name": "drone",
        "medium_bands": {
            "dark": {"sigma": 0.0, "omega": 0.99, "g": 0.85, "sigma_ir": 0.0},
            "light_fog": {"sigma": 0.1, "omega": 0.99, "g": 0.85, "sigma_ir": 0.05},
            "fog": {"sigma": 0.3, "omega": 0.99, "g": 0.85, "sigma_ir": 0.15},
            "smoke": {"sigma": 0.3, "omega": 0.5, "g": 0.7, "sigma_ir": 0.01},
        },
        "modalities": {
            "camera": dict(_CAMERA, k_cam=1.48),   # ASSUMPTION fitted: dark-target headlamp r50 = 20 m, clear dark air
            "light": dict(_LIGHT, flux_lm_max=3000.0),
            "thermal": {"fov_deg": 50.0, "f_px": 400.0, "dT_K": 5.0, "net_d_mK": 50.0, "n50_px": 16.0,
                        "n_cap": 25.0, "p_fa_per_clutter": 0.05, "power_w": 2.0, "cost_usd": 2000.0,
                        "mass_kg": 0.1, "sigma_ir_by_band": {}},
        },
        "platform": {"speed_mps": 3.0, "hotel_w": 150.0, "move_w": 50.0, "base_cost_usd": 3000.0,
                     "nav_sensing": {"cost_usd": 300.0, "power_w": 5.0}, "battery_wh": 100.0},
        "targets": {"albedo_by_class": {"dark": 0.1, "light": 0.5, "retro": 0.1}, "retro_gain": 50.0,
                    "size_m": 0.5},
        "clutter_density_per_100m2": [0.0, 0.5, 2.0],
        "calib": {},
        "sources": {"all": "ASSUMPTION (placeholder in lumen/params.py; replace with lumen/domains/drone.yaml)"},
    },
    "swarm": {
        "name": "swarm",
        "medium_bands": {
            "dark": {"sigma": 0.0, "omega": 0.9, "g": 0.85, "sigma_ir": 0.0},
            "dust": {"sigma": 0.2, "omega": 0.9, "g": 0.8, "sigma_ir": 0.05},
            "smoke": {"sigma": 0.5, "omega": 0.5, "g": 0.7, "sigma_ir": 0.02},
        },
        "modalities": {
            "camera": dict(_CAMERA, k_cam=2.5),    # ASSUMPTION fitted: dark-target headlamp r50 = 15 m, dark
            "light": dict(_LIGHT, flux_lm_max=1000.0),
            "thermal": {"fov_deg": 50.0, "f_px": 400.0, "dT_K": 5.0, "net_d_mK": 50.0, "n50_px": 16.0,
                        "n_cap": 25.0, "p_fa_per_clutter": 0.05, "power_w": 2.0, "cost_usd": 1000.0,
                        "mass_kg": 0.1, "sigma_ir_by_band": {}},
        },
        "platform": {"speed_mps": 0.5, "hotel_w": 10.0, "move_w": 15.0, "base_cost_usd": 800.0,
                     "nav_sensing": {"cost_usd": 100.0, "power_w": 2.0}, "battery_wh": 100.0},
        "targets": {"albedo_by_class": {"dark": 0.1, "light": 0.5, "retro": 0.1}, "retro_gain": 50.0,
                    "size_m": 0.5},
        "clutter_density_per_100m2": [0.0, 0.5, 2.0],
        "calib": {},
        "sources": {"all": "ASSUMPTION (placeholder in lumen/params.py; replace with lumen/domains/swarm.yaml)"},
    },
}


def _deep_merge(base: dict, over: dict, prefix: str, supplied: set) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v, key + ".", supplied)
        else:
            out[k] = copy.deepcopy(v)
            supplied.add(key)
    return out


def _leaf_keys(d: dict, prefix: str = "") -> set:
    keys = set()
    for k, v in d.items():
        if isinstance(v, dict) and v:
            keys |= _leaf_keys(v, f"{prefix}{k}.")
        else:
            keys.add(f"{prefix}{k}")
    return keys


@dataclass
class DomainProfile:
    """Thin typed wrapper around the merged domain dictionary."""
    name: str
    data: dict
    yaml_path: str | None = None
    assumed_fields: list = field(default_factory=list)

    # ---- accessors ---------------------------------------------------------------------------------------
    def medium(self, band) -> dict:
        """band: name in medium_bands, or a dict {sigma, omega, g[, sigma_ir]}."""
        if isinstance(band, dict):
            m = {"sigma": 0.0, "omega": 0.9, "g": 0.9, "sigma_ir": None}
            m.update(band)
        else:
            m = dict(self.data["medium_bands"][band])
            m.setdefault("omega", 0.9)
            m.setdefault("g", 0.9)
            sir = self.data.get("modalities", {}).get("thermal", {}).get("sigma_ir_by_band", {}) or {}
            if "sigma_ir" not in m:
                m["sigma_ir"] = sir.get(band)
        if m.get("sigma_ir") is None:
            m["sigma_ir"] = 0.0
        return m

    def modality(self, name: str) -> dict:
        return self.data["modalities"][name]

    def has(self, name: str) -> bool:
        return name in self.data.get("modalities", {})

    @property
    def sim(self) -> dict:
        return self.data["sim"]

    @property
    def platform(self) -> dict:
        return self.data["platform"]

    def beam_half_rad(self) -> np.ndarray:
        return np.radians(np.asarray(self.modality("light")["beam_half_deg"], dtype=np.float64))

    def albedo(self, target_class: str) -> float:
        return float(self.data["targets"]["albedo_by_class"][target_class])

    def retro_gain(self, target_class: str) -> float:
        return float(self.data["targets"].get("retro_gain", 0.0)) if target_class.startswith("retro") else 0.0

    def retro_cone_deg(self) -> float:
        t = self.data["targets"]
        return float(t.get("retro_obs_halfwidth_deg", self.data["sim"].get("retro_cone_deg", 2.0)))

    def calib_band(self, band: str):
        c = (self.data.get("calib") or {}).get("headlamp_range_m_by_band") or {}
        return c.get(band)

    def to_dict(self) -> dict:
        return copy.deepcopy(self.data)

    def config_hash(self) -> str:
        return config_hash(self.data)


def config_hash(obj) -> str:
    s = json.dumps(obj, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def default_domain(name: str = "water") -> DomainProfile:
    """Placeholder profile (all values ASSUMPTION)."""
    if name not in _PLACEHOLDERS:
        raise KeyError(f"no placeholder profile for domain {name!r}; known: {sorted(_PLACEHOLDERS)}")
    d = copy.deepcopy(_PLACEHOLDERS[name])
    d["sim"] = dict(_SIM_DEFAULTS)
    return DomainProfile(name=name, data=d, yaml_path=None, assumed_fields=sorted(_leaf_keys(d)))


def load_domain(name_or_path: str = "water", overrides: dict | None = None) -> DomainProfile:
    """Load `lumen/domains/<name>.yaml` (or an explicit path) merged over the placeholder of the same name.

    `overrides` (nested dict) is merged last, e.g. {"modalities": {"camera": {"k_cam": 2.0}}}.
    """
    path = None
    if name_or_path.endswith((".yaml", ".yml")) and os.path.exists(name_or_path):
        path = name_or_path
    else:
        cand = os.path.join(DOMAIN_DIR, f"{name_or_path}.yaml")
        if os.path.exists(cand):
            path = cand
    y = {}
    if path is not None:
        import yaml
        with open(path) as fh:
            y = yaml.safe_load(fh) or {}
    name = y.get("name") or os.path.splitext(os.path.basename(name_or_path))[0]
    base = default_domain(name) if name in _PLACEHOLDERS else default_domain("water")
    supplied: set = set()
    data = _deep_merge(base.data, y, "", supplied)
    data["name"] = name
    if overrides:
        data = _deep_merge(data, overrides, "", supplied)
    assumed = sorted(k for k in _leaf_keys(data) if k not in supplied and not any(
        k.startswith(s + ".") for s in supplied))
    return DomainProfile(name=name, data=data, yaml_path=path, assumed_fields=assumed)
