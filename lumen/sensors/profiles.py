"""GEN-SENSORS sensor profiles: named, sourced sensor variants as DATA (load_domain overrides) plus the Env keyword
options a profile needs (only the side-scan profile needs one: Env(sonar_geometry='auto')).

Use: a cell carries `sensor_profile` (one name or a list, e.g. ["scan_r15"] or ["thermal_boson640"]);
`apply_profile(domain_profile, names)` returns a new DomainProfile with the overrides merged; `profile_env_kw(names)`
returns the Env keyword arguments. Nothing in Env or the planners reads a profile name: every profile is ordinary
domain data, so a cell without `sensor_profile` is unchanged.

Slots. Env has one 'sonar' slot (cue-only, LOS-blocked, medium-independent logistic P_d(r) = pd_max / (1 +
exp((r - r50) / slope)), persistent mine-like clutter fraction p_fa_per_clutter) and one 'thermal' slot. Imaging FLS,
scanning sonar, side-scan and 60 GHz radar all go in the sonar slot (radar exactly as air_panels.radar_as_sonar_
overrides); panels use the codes that carry the 'sonar' capability (S, SC, SL; air panels R).

Per-step conversion (Env dt = 1 s, one draw per step): scanning sonars spread one revolution's P_d / P_fa over
scan_period_s steps (p_step = 1 - (1 - p_rev)^(dt / period), as mve0.cell_domain with fa_per_rev, D0038); imaging FLS
and radar: the frames inside one step are treated as ONE look (frames are strongly correlated, LITVAL / Ferreira
2015), i.e. the per-frame/per-look P_d is used per step; side-scan: one pass over a size_m object lasts size / (v dt)
steps, so p_step = 1 - (1 - p_pass)^(v dt / size).

Every number carries a source in SOURCES (LITVAL / SONARSWEEP / AIRCAL / domain YAML sources / new primary sources)
or the word ASSUMPTION.
"""
from __future__ import annotations

import copy
import math

# ----------------------------------------------------------------------------------------------------------
# raw profiles (datasheet / literature values; conversion to per-step happens in profile_overrides)
# ----------------------------------------------------------------------------------------------------------
_SONAR_KEYS = ("geometry", "fov_deg", "r_max_m", "pd_max", "pd_r50_m", "pd_slope", "p_fa_per_clutter",
               "p_fa_background_per_100m2_scan", "pos_err_frac", "power_w", "cost_usd", "mass_kg")

PROFILES = {
    # ---- (a) imaging forward-looking sonar -----------------------------------------------------------------
    "fls_oculus_lf": dict(slot="sonar", domains=("water",), kind="fls", base="water.sonar"),   # = water default
    "fls_gemini720": dict(slot="sonar", domains=("water",), kind="fls", sonar=dict(
        model="Tritech Gemini 720is", geometry="sector", fov_deg=120.0, r_max_m=120.0, update_hz=10.0,
        pd_max=0.9, pd_r50_m=47.0, pd_slope=4.0, p_fa_per_clutter=0.3, p_fa_background_per_100m2_scan=0.002,
        pos_err_frac=0.0175, power_w=27.0, cost_usd=30000.0, mass_kg=1.0)),
    "fls_oculus_hf": dict(slot="sonar", domains=("water",), kind="fls", sonar=dict(
        model="Oculus M750d (HF 1.2 MHz)", geometry="sector", fov_deg=70.0, r_max_m=40.0, update_hz=10.0,
        pd_max=0.92, pd_r50_m=25.0, pd_slope=5.0, p_fa_per_clutter=0.2, p_fa_background_per_100m2_scan=0.002,
        pos_err_frac=0.012, power_w=20.0, cost_usd=30000.0, mass_kg=0.98)),
    # ---- (b) mechanical scanning sonar band (Ping360-class; SONARSWEEP plausible band 10-20 m) -------------
    "scan_r10": dict(slot="sonar", domains=("water",), kind="scan", r50=10.0),
    "scan_r15": dict(slot="sonar", domains=("water",), kind="scan", r50=15.0),
    "scan_r20": dict(slot="sonar", domains=("water",), kind="scan", r50=20.0),     # = SONARSWEEP nominal
    # ---- (c) side-scan (two narrow side beams, needs motion, nadir gap) ------------------------------------
    "sidescan_omniscan": dict(slot="sonar", domains=("water",), kind="sidescan", sonar=dict(
        model="Cerulean Omniscan 450 SS x2 (port + starboard)", geometry="sidescan", fov_deg=360.0,
        r_max_m=50.0, pd_max_pass=0.86, pd_r50_m=35.0, pd_slope=8.0, p_fa_per_clutter=0.3,
        p_fa_background_per_100m2_scan=0.002, pos_err_frac=0.01, altitude_m=3.0, nadir_gap_frac_of_altitude=1.0,
        power_w=20.0, cost_usd=5180.0, mass_kg=0.36)),
    # ---- (d) thermal (LWIR; per-band contrast dT_K_by_band of the domain) ----------------------------------
    "thermal_lepton35": dict(slot="thermal", domains=("swarm", "drone"), kind="thermal", base="domain.thermal"),
    "thermal_boson640": dict(slot="thermal", domains=("swarm", "drone"), kind="thermal", thermal=dict(
        model="Teledyne FLIR Boson 640 14 mm (32 deg)", fov_deg=32.0, pixels_h=640, f_px=1116.0, net_d_mK=50.0,
        n50_px=2.25, n_cap=16.0, snr_th=3.0, snr_s=1.0, power_w=1.0, cost_usd=4465.0, mass_kg=0.05)),
    # ---- (e) 60 GHz FMCW radar (through smoke, low angular resolution) -------------------------------------
    "radar_iwr6843aop": dict(slot="sonar", domains=("swarm", "drone"), kind="radar", sonar=dict(
        model="TI IWR6843AOP (60-64 GHz, 3TX/4RX antenna-on-package)", geometry="sector", fov_deg=120.0,
        r_max_m=9.0, pd_max=0.6, pd_r50_m=7.0, pd_slope=1.5, p_fa_per_clutter=0.2,
        p_fa_background_per_100m2_scan=0.0, pos_err_frac=0.149, power_w=2.0, cost_usd=210.0, mass_kg=0.03)),
}

SOURCES = {
    "fls_oculus_lf": "identical to lumen/domains/water.yaml modalities.sonar (Oculus M750d LF: 130 x 20 deg, 120 m, "
                     "1 deg beam [V datasheet]); pd 0.9/40 m/8 m consistent with LITVAL (Gemini r50 ~47 m, P900 "
                     "seabed ATR 40 %/frame at 30-50 m; model 0.70 at 30 m)",
    "fls_gemini720.fov_deg": "Tritech Gemini 720is datasheet 0703-SOM-00006: 120 deg horizontal, 1 deg acoustic / "
                             "0.25 deg effective, 0.2-120 m, 5-40 Hz, 16-27 W [V via search 2026-12-02]",
    "fls_gemini720.pd": "LITVAL: Hastie et al. 2019 Aquat. Conserv. 29(S1) Gemini 720 seals mid-water, P_d high to "
                        "~33 m, 0.5 at 47 m (slope ~4 m); SMRU 2013 P_d > 0.9 to ~37 m -> pd_max 0.9 [snippet]. "
                        "Mid-water marine mammals: OPTIMISTIC for 1 m seabed objects",
    "fls_gemini720.p_fa": "ASSUMPTION: as water default (0.3 mine-like fraction, 0.002 /100 m2/scan; LITVAL: "
                          "pessimistic vs post-ATR rates)",
    "fls_gemini720.pos_err_frac": "derived: 1 deg acoustic beam -> tan(1 deg) = 0.0175 of range",
    "fls_gemini720.cost_mass": "ASSUMPTION: no list price; Oculus-class $30k (water.yaml); mass ~1 kg ASSUMPTION",
    "fls_oculus_hf": "water.yaml sonar_options.fls_hi_hf: Oculus datasheet HF 70 x 12 deg, 40 m, 0.6 deg [V]; "
                     "pd 0.92/25 m/5 m and p_fa 0.2 ASSUMPTION (UATD Gemini 1200ik small objects 5-25 m, mostly "
                     "9-16 m: SONARSWEEP grounding)",
    "fls.per_step": "ASSUMPTION: the ~10 frames per 1 s step are one look (frames strongly correlated: LITVAL / "
                    "Ferreira 2015 multi-frame fusion)",
    "scan.geometry": "water.yaml sonar_options.scan_lo (Blue Robotics Ping360: 360 deg in 33 s at 50 m setting, 2 deg "
                     "beam, 50 m, 5 W, $2,850 [V]); pd_max 0.8 ASSUMPTION",
    "scan.r50": "SONARSWEEP grounding: no published Ping360 P_d(r); plausible 1 m-object r50 10-20 m (UATD 5-25 m, "
                "forum 10-37 m on strong targets, Micron manual: rough seabed blots small targets); pd_slope = r50/4 "
                "(SONARSWEEP rule: fixed dB transition)",
    "scan.p_fa": "water.yaml scan_lo p_fa_per_clutter 0.45 (ASSUMPTION; LITVAL main lever); background 0.002/100 m2 "
                 "per revolution and rare 0.01/revolution converted per step (D0038, fa_per_rev)",
    "scan.per_step": "derived: p_step = 1 - (1 - p_rev)^(1 s / 33 s) (mve0.cell_domain)",
    "sidescan.geometry": "Cerulean Omniscan 450 SS: 0.5 x 50 deg beam, 150 m slant, 20/10/5 pps at 30/50/140 m, $2,590 "
                         "each, 180 g each [V water.yaml]; swath 50 m per side ASSUMPTION (water.yaml)",
    "sidescan.pd": "LITVAL: sidescan/SAS ATR P_d 0.77-0.92 (Reed et al. IEEE JOE 2003 91 % at 0.275 FA/image; "
                   "UACE2017 77 %) -> pd_max_pass 0.86 (water.yaml); r50 35 m / slope 8 m ASSUMPTION",
    "sidescan.per_step": "derived: one pass over a size_m object lasts size/(v dt) steps; p_step = 1 - (1 - 0.86)^"
                         "(v dt / size) = 0.771 at v 0.75 m/s, size 1 m",
    "sidescan.nadir_gap": "ASSUMPTION: altitude 3 m above seabed (small AUV in a shallow harbour; survey practice ~10 % "
                          "of range); water.yaml nadir_gap_frac_of_altitude 1.0 -> 3 m gap each side",
    "sidescan.needs_motion": "physical: the image is built from vehicle motion (water.yaml requires_motion); Env "
                             "returns no cells on steps without motion",
    "thermal_lepton35": "domain YAML thermal (FLIR Lepton 3.5: 160 px, 57 deg, <50 mK [lit:E V]; n50 2.25 px FLIR "
                        "TN_0002 via AIRCAL-F0); per-band dT_K_by_band from the domain YAML (swarm: ASSUMPTION, "
                        "10 K clothed person in a room cut to 3-6 K in fire bands)",
    "thermal_boson640": "drone.yaml thermal_options.thermal_hi: FLIR Boson 640 14 mm 32 deg, f_px 1116, <50 mK, ~1 W, "
                        "$4,465 [V-ret]; n50 2.25 px (FLIR TN_0002, AIRCAL-F0 criterion, replacing the YAML's 4 px "
                        "for consistency with Lepton); mass 50 g ASSUMPTION; dT per band from the domain",
    "radar_iwr6843aop.geometry": "TI 60 GHz EVM user's guide SWRU546 + app brief SWRA758: IWR6843AOP +/-60 deg azimuth "
                                 "and elevation FoV, 29 deg angular resolution (azimuth and elevation) [V via search "
                                 "2026-12-02]; TI E2E thread 1008695 confirms ~30 deg",
    "radar_iwr6843aop.pos_err_frac": "derived: uniform within one 29 deg resolution cell -> 1-sigma cross-range = "
                                     "2 tan(14.5 deg)/sqrt(12) = 0.149 of range (old swarm.yaml 0.05 ignored the AoP "
                                     "resolution)",
    "radar_iwr6843aop.pd": "swarm.yaml radar: toolbox 9 m people config [V]; pd_max 0.6 static victim, r50 7 m, slope "
                           "1.5 m, p_fa 0.2 ASSUMPTION (Doppler radar needs motion / vital-sign micro-Doppler)",
    "radar_iwr6843aop.smoke": "medium-independent (Env sonar slot ignores the optical medium): 26 GHz radar ranging ~6 % "
                              "change in thick smoke, Starr & Lattimer 2014 / Kim, Starr, Lattimer 2015 Fire Technol "
                              "51:823 [V-partial]; walls block (LOS)",
}


def _names(names) -> list:
    if names is None or names == "":
        return []
    if isinstance(names, str):
        return [names]
    return list(names)


def _scan_sonar(base_domain, r50: float) -> dict:
    """Ping360-class profile at a given r50, converted per step (one revolution = datasheet P_d / P_fa)."""
    wat = base_domain.data["modalities"]
    so = dict(wat["sonar"])
    lo = dict(wat["sonar_options"]["scan_lo"])
    per = float(lo.get("scan_period_s", 1.0))
    frac = 1.0 / max(per, 1.0)
    out = {k: lo.get(k, so.get(k)) for k in _SONAR_KEYS}
    out["geometry"] = "scanning_sector"
    out["model"] = lo.get("model")
    out["scan_period_s"] = per
    out["pd_r50_m"] = float(r50)
    out["pd_slope"] = float(r50) / 4.0
    out["pd_max"] = 1.0 - (1.0 - float(lo["pd_max"])) ** frac
    out["p_fa_background_per_100m2_scan"] = 1.0 - (1.0 - float(lo.get("p_fa_background_per_100m2_scan",
                                                                      so.get("p_fa_background_per_100m2_scan", 0.0))))\
        ** frac
    out["clutter_fa_rare_per_step"] = 1.0 - (1.0 - 0.01) ** frac
    return out


def profile_overrides(name: str, base_domain) -> dict:
    """load_domain-style overrides for one profile on `base_domain` (a DomainProfile)."""
    if name not in PROFILES:
        raise KeyError(f"unknown sensor profile {name!r}; known: {sorted(PROFILES)}")
    pr = PROFILES[name]
    dom = base_domain.name
    if dom not in pr["domains"]:
        raise ValueError(f"profile {name!r} is defined for domains {pr['domains']}, not {dom!r}")
    kind = pr["kind"]
    if kind == "scan":
        return {"modalities": {"sonar": _scan_sonar(base_domain, pr["r50"])}}
    if pr.get("base") == "water.sonar":
        return {}
    if pr.get("base") == "domain.thermal":
        return {}
    if kind == "thermal":
        if not base_domain.has("thermal"):
            raise ValueError(f"domain {dom!r} has no thermal modality")
        return {"modalities": {"thermal": dict(pr["thermal"])}}
    so = dict(pr["sonar"])
    so.setdefault("clutter_fa_rare_per_step", None)       # no per-step rare rate: Env uses clutter_fa_rare
    so.setdefault("scan_period_s", None)
    if kind == "sidescan":
        v = float(base_domain.platform["speed_mps"])
        size = float(base_domain.data["targets"]["size_m"])
        p_pass = float(so.pop("pd_max_pass"))
        so["pd_max"] = 1.0 - (1.0 - p_pass) ** min(v * 1.0 / size, 1.0)
        so["nadir_gap_m"] = float(so["altitude_m"]) * float(so["nadir_gap_frac_of_altitude"])
    return {"modalities": {"sonar": so}}


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_profile(base_domain, names):
    """New DomainProfile = base_domain with the named profiles' overrides merged (in order). No names -> base."""
    from ..params import DomainProfile
    names = _names(names)
    if not names:
        return base_domain
    slots = [PROFILES[n]["slot"] for n in names if n in PROFILES]
    if len(set(slots)) != len(slots):
        raise ValueError(f"two profiles for one slot: {names}")
    data = base_domain.data
    for n in names:
        data = _merge(data, profile_overrides(n, base_domain))
    data = copy.deepcopy(data)          # no profile label in data: a profile equal to the default hashes the same
    return DomainProfile(name=base_domain.name, data=data, yaml_path=base_domain.yaml_path,
                         assumed_fields=list(base_domain.assumed_fields))


def profile_env_kw(names) -> dict:
    """Env keyword arguments a profile set needs (side-scan: sonar_geometry='auto')."""
    kw = {}
    for n in _names(names):
        if PROFILES[n]["kind"] == "sidescan":
            kw["sonar_geometry"] = "auto"
    return kw


def profile_table(domains=("water", "swarm")) -> list:
    """One row per (profile, domain): the per-step Env parameters and the derived 50 % range."""
    from ..params import load_domain
    from ..photometry.calib import thermal_range
    rows = []
    for dname in domains:
        base = load_domain(dname)
        for n, pr in PROFILES.items():
            if dname not in pr["domains"]:
                continue
            d = apply_profile(base, n)
            row = dict(profile=n, domain=dname, slot=pr["slot"], kind=pr["kind"])
            if pr["slot"] == "sonar":
                so = d.modality("sonar")
                row.update(model=so.get("model"), geometry=so.get("geometry"), fov_deg=so["fov_deg"],
                           r_max_m=so["r_max_m"], pd_max_step=round(float(so["pd_max"]), 6),
                           r50_m=so["pd_r50_m"], slope_m=so["pd_slope"], p_fa_per_clutter=so["p_fa_per_clutter"],
                           p_bg_step=round(float(so.get("p_fa_background_per_100m2_scan") or 0.0), 8),
                           pos_err_frac=so["pos_err_frac"], cost_usd=so.get("cost_usd"),
                           env_kw=str(profile_env_kw(n) or ""))
            else:
                th = d.modality("thermal")
                row.update(model=th.get("model"), fov_deg=th["fov_deg"], f_px=th["f_px"], cost_usd=th.get("cost_usd"))
                for b in d.data["band_order"]:
                    row[f"r50_{b}"] = round(thermal_range(d, b, r_hi=600.0, n=6000), 1)
            rows.append(row)
    return rows


def cell_domain(cell: dict):
    """Domain of a mve0 (water) or wave3air (air) cell with its `sensor_profile` applied (helper for runners; the
    existing experiment modules are not modified)."""
    if cell["domain"] == "water":
        from ..experiments import mve0
        base = mve0.cell_domain(cell)
    else:
        from ..experiments import wave3air
        base = wave3air.cell_domain(cell)
    names = _names(cell.get("sensor_profile"))
    d = apply_profile(base, names)
    ce = float(cell.get("cue_err", 1.0))
    if ce != 1.0 and any(PROFILES[n]["slot"] == "sonar" and profile_overrides(n, base) for n in names):
        d.data["modalities"]["sonar"]["pos_err_frac"] = float(d.modality("sonar")["pos_err_frac"]) * ce
    return d


__all__ = ["PROFILES", "SOURCES", "profile_overrides", "apply_profile", "profile_env_kw", "profile_table",
           "cell_domain"]
