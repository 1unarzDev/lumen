"""Air-domain team panels (AIRDOM): equal-$ and sub-budget teams for drone and swarm from the closed cost model
(docs/design/cost_model.yaml, generated from the domain YAMLs).

Types (cost_model.yaml): LC camera+light, C camera, L light-only, T thermal-only (team modality: hotspot cue, no
confirm; thermal_confirms = false in both YAMLs), TC thermal+camera+light, B blind (nav only), R 60 GHz radar-only,
P photodiode; drone also T_hi / TC_hi (Boson 640) and LC_hi (13.4 klm spot). Sensing share of a robot =
payload $ (sensors + detector compute) / robot $; of a team = sum payload / sum cost.

    from lumen.world.air_panels import PANELS, panel_rows, team_cost
    PANELS["swarm"]["equal"]           # list of panel strings in mve0 syntax ("2 L + 1 TC + 1 R")
    panel_rows("drone", "equal")       # dicts with cost_usd, dev_pct, frac_budget, n, sensing_share, ...

Rules for every listed panel: >= 1 confirm-capable robot (C, LC, TC, *_hi with camera); a C robot needs a light in
the team (L, LC, TC). Equal-$: within +-10 % of the anchor (4 LC). Sub-budget: 45-80 % of the anchor (H12 style).
Env mapping (`env_codes_caps`): B C L LC T TC are native Env types; R runs through the Env sonar slot with the domain
radar profile (`radar_as_sonar_overrides`; no Env change); P has no Env model (acts as B); *_hi need modality
overrides. Swarm bands with visibility < 5 m (dense_smoke, very_dense_smoke) break the LiDAR nav: every robot pays the
radar-nav surcharge (`nav_surcharge`, +$130, cost_model swarm B_smokeNav).
"""
from __future__ import annotations

import itertools
import os

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COST_MODEL = os.path.join(_REPO, "docs", "design", "cost_model.yaml")
CONFIRM = {"C", "LC", "TC", "TC_hi", "LC_hi"}
LIGHT = {"L", "LC", "TC", "TC_hi", "LC_hi"}
CORE_TYPES = ("LC", "C", "L", "T", "TC", "B", "R")
ANCHOR = "4 LC"

# curated panels (costs, deviations and sensing shares are computed, never typed)
PANELS = {
    "drone": {
        "anchor": ANCHOR,
        "equal": ["4 LC", "4 TC", "3 TC + 1 B", "3 LC + 1 TC", "2 T + 2 LC", "2 T + 1 TC + 1 LC", "4 T + 1 LC",
                  "3 T + 1 TC + 1 B", "2 R + 2 LC", "2 R + 1 TC + 1 LC", "2 C + 2 LC", "3 C + 2 L",
                  "1 TC_hi + 1 LC"],
        "sub": ["3 LC", "2 TC", "2 LC + 1 T", "1 TC + 2 T", "1 LC + 2 T", "1 LC + 2 R", "1 TC + 1 T"],
    },
    "swarm": {
        "anchor": ANCHOR,
        "equal": ["4 LC", "3 TC", "1 T + 3 LC", "2 T + 2 LC", "3 T + 1 LC", "2 L + 1 TC + 1 R", "2 R + 2 LC",
                  "1 LC + 1 C + 1 TC + 1 B", "1 TC + 2 C + 1 L", "2 C + 1 LC + 1 L", "2 C + 3 L", "1 LC + 4 B"],
        "sub": ["3 LC", "1 LC + 1 C + 1 L", "1 TC + 1 R", "1 TC + 1 LC", "1 TC + 1 C", "1 T + 1 LC", "2 LC"],
    },
}

_CM = None


def cost_model() -> dict:
    global _CM
    if _CM is None:
        import yaml
        with open(COST_MODEL) as fh:
            _CM = yaml.safe_load(fh)
    return _CM


def types(domain: str) -> dict:
    return cost_model()["domains"][domain]["types"]


def parse_panel(panel: str) -> list:
    out = []
    for part in panel.split("+"):
        n, code = part.strip().split()
        out += [code] * int(n)
    return out


def nav_surcharge(domain: str, band: str | None) -> float:
    """$ per robot added when the band defeats the default nav sensing (swarm LiDAR nav below 5 m visibility)."""
    if domain != "swarm" or band is None:
        return 0.0
    from ..params import load_domain
    d = load_domain("swarm")
    vis = d.data["medium_bands"].get(band, {}).get("visibility_jin_m", float("inf"))
    lim = float(d.platform["nav_sensing"].get("fails_below_visibility_m", 0.0))
    if vis is not None and float(vis) < lim:
        return float(d.platform["nav_sensing_smoke"]["cost_usd"] - d.platform["nav_sensing"]["cost_usd"])
    return 0.0


def type_row(domain: str, code: str) -> dict:
    t = types(domain)[code]
    cost = float(t["cost_usd"])
    pay = float(t["cost_breakdown_usd"]["payload"])
    return dict(code=code, cost_usd=cost, payload_usd=pay, sensing_share=pay / cost,
                endurance_h_light_on=t.get("endurance_h_light_on"), endurance_h_light_off=t.get("endurance_h_light_off"),
                confirm=code in CONFIRM, light=code in LIGHT, components=list(t["components"]))


def team_cost(domain: str, panel, band: str | None = None) -> float:
    codes = parse_panel(panel) if isinstance(panel, str) else list(panel)
    s = nav_surcharge(domain, band)
    return float(sum(types(domain)[c]["cost_usd"] + s for c in codes))


def team_sensing_share(domain: str, panel) -> float:
    codes = parse_panel(panel) if isinstance(panel, str) else list(panel)
    rows = [type_row(domain, c) for c in codes]
    return sum(r["payload_usd"] for r in rows) / sum(r["cost_usd"] for r in rows)


def valid(codes) -> bool:
    s = set(codes)
    return bool(s & CONFIRM) and ("C" not in s or bool(s & LIGHT))


def panel_str(codes) -> str:
    from collections import Counter
    c = Counter(codes)
    return " + ".join(f"{n} {k}" for k, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))


def panel_row(domain: str, panel: str, band: str | None = None) -> dict:
    codes = parse_panel(panel)
    budget = team_cost(domain, PANELS[domain]["anchor"], band)
    cost = team_cost(domain, codes, band)
    rows = [type_row(domain, c) for c in codes]
    homog = len(set(codes)) == 1
    return dict(panel=panel, n=len(codes), cost_usd=cost, dev_pct=round(100 * (cost / budget - 1), 1),
                frac_budget=round(cost / budget, 3), sensing_share=round(team_sensing_share(domain, codes), 3),
                homogeneous=homog, has_thermal=any(c.startswith("T") for c in codes), has_radar="R" in codes,
                n_confirm=sum(c in CONFIRM for c in codes), n_light=sum(c in LIGHT for c in codes),
                min_endurance_h_light_on=min(r["endurance_h_light_on"] for r in rows), valid=valid(codes))


def panel_rows(domain: str, which: str = "equal", band: str | None = None) -> list:
    return [panel_row(domain, p, band) for p in PANELS[domain][which]]


def enumerate_panels(domain: str, lo: float = 0.9, hi: float = 1.1, n_range=(2, 6), type_set=CORE_TYPES,
                     band: str | None = None) -> list:
    """All valid multisets of `type_set` with n in n_range and cost in [lo, hi] x anchor budget (sorted by |dev|)."""
    budget = team_cost(domain, PANELS[domain]["anchor"], band)
    out = []
    for n in range(n_range[0], n_range[1] + 1):
        for combo in itertools.combinations_with_replacement(type_set, n):
            if not valid(combo):
                continue
            c = team_cost(domain, combo, band)
            if lo * budget <= c <= hi * budget:
                out.append(dict(panel=panel_str(combo), n=n, cost_usd=c, frac_budget=round(c / budget, 3),
                                sensing_share=round(team_sensing_share(domain, combo), 3)))
    return sorted(out, key=lambda r: abs(r["frac_budget"] - 1.0))


# ----------------------------------------------------------------------------------------------------------
# Env mapping
# ----------------------------------------------------------------------------------------------------------
ENV_CAPS = {"R": {"sonar"}, "P": set()}


def env_codes_caps(panel: str):
    """(codes, caps) for TeamSpec.from_codes. R -> sonar slot (use radar_as_sonar_overrides); P -> no sensor."""
    codes = parse_panel(panel)
    caps = {c: ENV_CAPS[c] for c in set(codes) if c in ENV_CAPS}
    return codes, caps


def radar_as_sonar_overrides(domain: str) -> dict:
    """load_domain overrides that put the domain's radar profile in the Env sonar slot (cue-only, LOS-blocked,
    medium-independent P_d(r) logistic with pd_max, r50, slope; p_fa_per_clutter acts as the persistent 'mine-like'
    fraction under Env persistent_clutter). Costs come from cost_model.yaml, not TeamSpec."""
    from ..params import load_domain
    rd = dict(load_domain(domain).modality("radar"))
    keep = {k: rd[k] for k in ("fov_deg", "r_max_m", "pd_max", "pd_r50_m", "pd_slope", "p_fa_per_clutter",
                               "pos_err_frac", "power_w", "cost_usd", "mass_kg") if k in rd}
    return {"modalities": {"sonar": keep}}


__all__ = ["PANELS", "ANCHOR", "CORE_TYPES", "cost_model", "types", "type_row", "team_cost", "team_sensing_share",
           "panel_row", "panel_rows", "enumerate_panels", "nav_surcharge", "env_codes_caps",
           "radar_as_sonar_overrides", "parse_panel", "valid"]
