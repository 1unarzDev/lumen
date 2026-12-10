"""GATE-F2 scene set: per medium band, scenes (range, reflectance, beam, power, forward-light placement) each with a
set of lighting configurations to rank. A "cell" = one scene (all its configs are rendered by the same job)."""
from __future__ import annotations

import math
import zlib

import numpy as np

from ..params import load_domain

# band key -> (domain, band name)
BANDS = {
    "water_clear": ("water", "clear"),
    "water_turbid": ("water", "turbid"),
    "water_murky": ("water", "murky"),
    "fog_V50": ("drone", "fog"),
    "fog_V20": ("drone", "dense_fog"),
    "smoke": ("swarm", "smoke"),
}
LATERAL = [0.5, 1.0, 2.0, 3.0]
CONFIG_NAMES = ["colo", "lat0.5", "lat1", "lat2", "lat3", "fwd"]
RETRO_NAMES = ["coax", "colo", "lat0.5", "lat1", "lat2"]


def band_inputs(key: str):
    """(medium dict, camera dict, light dict, targets dict, domain) for a band key."""
    dname, band = BANDS[key]
    dom = load_domain(dname)
    m = dict(dom.medium(band))
    m.setdefault("back_lobe", None)
    return m, dom.modality("camera"), dom.modality("light"), dom.data["targets"], dom


def _aimed(x, y, r, theta, flux):
    return {"x": float(x), "y": float(y), "aim": float(math.atan2(-y, r - x)), "theta": float(theta),
            "flux": float(flux)}


def scene_configs(sc: dict) -> list:
    """List of (name, geom) for one scene dict (all lights aimed at the target centre)."""
    r, th, fl = sc["r"], sc["theta"], sc["flux"]
    base = {k: sc[k] for k in ("r", "size", "rho", "retro_gain", "retro_cone_deg")}
    base["target_facing"] = sc.get("target_facing", "light")
    if sc.get("floor"):
        base["floor"] = sc["floor"]
    out = []
    if sc.get("kind") == "retro":
        for name, y in zip(RETRO_NAMES, [0.02, sc["s0"]] + LATERAL[:3]):
            out.append((name, dict(base, lights=[_aimed(0.0, y, r, th, fl)])))
        return out
    out.append(("colo", dict(base, lights=[_aimed(0.0, sc["s0"], r, th, fl)])))
    for s, name in zip(LATERAL, CONFIG_NAMES[1:5]):
        out.append((name, dict(base, lights=[_aimed(0.0, s, r, th, fl)])))
    out.append(("fwd", dict(base, lights=[_aimed(r - sc["fwd_dn"], sc["fwd_y"], r, th, fl)])))
    return out


def sample_scenes(key: str, n: int, seed: int = 0, n_retro: int = 0) -> list:
    m, cam, light, tg, dom = band_inputs(key)
    rng = np.random.default_rng([seed, zlib.crc32(key.encode())])
    al = 1.0 / m["sigma"]
    albs = sorted(set(v for k, v in tg["albedo_by_class"].items() if k != "retro"))
    beams = np.radians(light["beam_half_deg"])
    out = []
    for i in range(n + n_retro):
        retro = i >= n
        tau = float(rng.uniform(0.5, 3.0))
        r = tau * al
        dn = float(np.clip(rng.uniform(0.2, 0.5) * r, 0.3, 3.0))
        sc = {"band": key, "idx": i, "kind": "retro" if retro else "main", "tau": tau, "r": r,
              "size": float(tg["size_m"]), "theta": float(beams[rng.integers(len(beams))]),
              "power_frac": float(np.exp(rng.uniform(math.log(0.03), 0.0))),
              "s0": float(light["s0_m"]), "fwd_dn": dn, "fwd_y": float(rng.uniform(0.3, 1.0) * dn)}
        sc["flux"] = sc["power_frac"] * float(light["flux_lm_max"])
        if retro:
            sc["rho"] = float(tg["albedo_by_class"]["retro"])
            sc["retro_gain"] = float(tg.get("retro_gain", 100.0))
            sc["retro_cone_deg"] = float(tg.get("retro_obs_halfwidth_deg", 1.0))
            sc["r"] = max(r, 1.5)              # coax (2 cm) inside the 1 deg retro cone
            sc["tau"] = sc["r"] * m["sigma"]
        else:
            sc["rho"] = float(albs[rng.integers(len(albs))])
            sc["retro_gain"] = 0.0
            sc["retro_cone_deg"] = 1.0
        sc["id"] = f"{key}-{'r' if retro else 's'}{i:03d}"
        out.append(sc)
    return out


def plan(n_main: int = 50, n_retro: int = 5, seed: int = 0, bands=None) -> list:
    cells = []
    for key in bands or BANDS:
        cells += sample_scenes(key, n_main, seed, n_retro)
    return cells
