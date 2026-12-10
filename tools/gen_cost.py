import yaml, itertools, sys, math
D = "lumen/domains/"
def comp(m, key, opt=None):
    if opt: return m[opt[0]][opt[1]]
    return m[key]
TYPES = {
 # name: (description, [component refs])  ref = key or (options_key, option)
 "LC": ("camera + light (headlamp robot)", ["camera", "light", "compute"]),
 "C":  ("camera only (needs a teammate's light in the dark)", ["camera", "compute"]),
 "L":  ("light only (lamplighter)", ["light"]),
 "S":  ("sonar only", ["sonar", "compute"]),
 "SC": ("sonar + camera + light", ["sonar", "camera", "light", "compute"]),
 "T":  ("thermal only (hotspot detection on nav computer)", ["thermal"]),
 "TC": ("thermal + camera + light", ["thermal", "camera", "light", "compute"]),
 "B":  ("blind / nav-only", []),
 "P":  ("photodiode (reads the light field)", ["photodiode"]),
}
EXTRA = {
 "water": {
   "S_lo":  ("cheap scanning sonar only (Ping360)", [("sonar_options","scan_lo"), "compute"]),
   "SC_lo": ("cheap scanning sonar + camera + light", [("sonar_options","scan_lo"), "camera", "light", "compute"]),
   "S_ss":  ("side-scan pair only (Omniscan 450 SS x2)", [("sonar_options","sidescan_lo"), "compute"]),
   "LC_hiNav": ("camera + light on DVL A50 navigation", ["camera", "light", "compute"]),
 },
 "drone": {
   "R":  ("60 GHz radar only", ["radar"]),
   "D":  ("3-D LiDAR only", ["lidar", "compute"]),
   "T_hi": ("Boson 640 thermal only", [("thermal_options","thermal_hi")]),
   "TC_hi": ("Boson 640 + camera + light", [("thermal_options","thermal_hi"), "camera", "light", "compute"]),
   "LC_hi": ("camera + 13.4 klm spotlight", ["camera", ("light_options","spot_hi"), "compute"]),
 },
 "swarm": {
   "R":  ("60 GHz radar only", ["radar"]),
   "TC_smokeNav": ("thermal + camera + light on radar navigation", ["thermal", "camera", "light", "compute"]),
   "B_smokeNav": ("blind on radar navigation", []),
 },
}
NA = {"water": {"T", "TC"}, "drone": {"S", "SC"}, "swarm": {"S", "SC"}}
CORE = {"water": ["LC","C","L","S","SC","B","P","S_lo","SC_lo"],
        "drone": ["LC","C","L","T","TC","B","P","R"],
        "swarm": ["LC","C","L","T","TC","B","P","R"]}
CONFIRM = {"LC","C","SC","SC_lo","TC","TC_hi","LC_hi"}

def build(dom):
    y = yaml.safe_load(open(D + dom + ".yaml"))
    m, p = y["modalities"], y["platform"]
    out = {}
    allt = {k: v for k, v in TYPES.items() if k not in NA[dom]}
    allt.update(EXTRA[dom])
    for t, (desc, refs) in allt.items():
        nav = p.get("nav_sensing_hi") if t.endswith("hiNav") else (p.get("nav_sensing_smoke") if t.endswith("smokeNav") else p["nav_sensing"])
        cost = p["base_cost_usd"] + nav["cost_usd"] + p["comms"]["cost_usd"]
        mass_payload = nav["mass_kg"] + p["comms"]["mass_kg"]
        pw_fixed = p["hotel_w"] + p["move_w"] + nav["power_w"] + p["comms"]["power_w"]
        pw_light = 0.0; comps = []
        for r in refs:
            c = m[r[0]][r[1]] if isinstance(r, tuple) else m[r]
            name = r[1] if isinstance(r, tuple) else r
            comps.append(name)
            cost += c["cost_usd"]; mass_payload += c["mass_kg"]
            if "flux_lm_max" in c:
                pw_light += c.get("power_w_max", c["flux_lm_max"] / c["eta_lm_per_w"])
            else:
                pw_fixed += c["power_w"]
        mpw = p.get("mass_power_w_per_kg", 0.0)
        pw_mass = mpw * mass_payload
        P_on = pw_fixed + pw_mass + pw_light
        P_half = pw_fixed + pw_mass + 0.5 * pw_light
        P_off = pw_fixed + pw_mass
        E = p["battery_wh"]
        out[t] = {
          "description": desc, "components": comps,
          "cost_usd": round(cost), "mass_kg": round(p["base_mass_kg"] + mass_payload, 3),
          "power_w_light_on": round(P_on, 1), "power_w_light_half": round(P_half, 1), "power_w_light_off": round(P_off, 1),
          "endurance_h_light_on": round(E / P_on, 2), "endurance_h_light_half": round(E / P_half, 2),
          "endurance_h_light_off": round(E / P_off, 2),
          "cost_breakdown_usd": {"base": p["base_cost_usd"], "nav_sensing": nav["cost_usd"], "comms": p["comms"]["cost_usd"],
                                 "payload": round(cost - p["base_cost_usd"] - nav["cost_usd"] - p["comms"]["cost_usd"])},
        }
        if mpw: out[t]["hover_penalty_w"] = round(pw_mass, 1)
    for t in out:
        out[t]["cost_ratio_vs_B"] = round(out[t]["cost_usd"] / out["B" if "B" in out else t]["cost_usd"], 3)
    # equal-$ teams
    core = [t for t in CORE[dom] if t in out]
    teams = []
    for n in (2, 3, 4):
        for combo in itertools.combinations_with_replacement(core, n):
            if not any(c in CONFIRM for c in combo): continue
            teams.append((combo, sum(out[c]["cost_usd"] for c in combo)))
    anchors = {}
    if dom == "water":
        anc = {"2xLC": 2*out["LC"]["cost_usd"], "3xLC": 3*out["LC"]["cost_usd"], "4xLC": 4*out["LC"]["cost_usd"],
               "2xSC": 2*out["SC"]["cost_usd"], "1xSC+1xLC": out["SC"]["cost_usd"]+out["LC"]["cost_usd"],
               "4xSC_lo": 4*out["SC_lo"]["cost_usd"]}
    else:
        anc = {"2xLC": 2*out["LC"]["cost_usd"], "3xLC": 3*out["LC"]["cost_usd"], "4xLC": 4*out["LC"]["cost_usd"],
               "2xTC": 2*out["TC"]["cost_usd"], "4xTC": 4*out["TC"]["cost_usd"]}
    for k, B in anc.items():
        cand = [(c, s) for c, s in teams if abs(s - B) / B <= 0.10]
        cand.sort(key=lambda x: (abs(x[1] - B), len(x[0])))
        def fmt(c):
            from collections import Counter
            cc = Counter(c); return " + ".join(f"{v} {k2}" for k2, v in sorted(cc.items(), key=lambda z: -z[1]))
        anchors[k] = {"budget_usd": round(B), "tolerance": "+-10 %",
                      "teams": [{"team": fmt(c), "n": len(c), "cost_usd": round(s), "dev_pct": round(100*(s-B)/B, 1)} for c, s in cand[:14]]}
    return out, anchors

res = {}
for dom in ("water", "drone", "swarm"):
    types, anchors = build(dom)
    res[dom] = {"types": types, "equal_cost_teams": anchors}
yaml.safe_dump(res, open("/tmp/lumen_params/cost_body.yaml", "w"), sort_keys=False, width=120)
for dom in res:
    print("==", dom)
    for t, v in res[dom]["types"].items():
        print(f"  {t:12s} ${v['cost_usd']:>7}  {v['mass_kg']:6.2f} kg  Pon {v['power_w_light_on']:6.1f} W  end_on {v['endurance_h_light_on']:5.2f} h  end_off {v['endurance_h_light_off']:5.2f} h  ratio {v['cost_ratio_vs_B']}")
    for k, a in res[dom]["equal_cost_teams"].items():
        print("  ", k, a["budget_usd"], [ (x["team"], x["dev_pct"]) for x in a["teams"][:8]])

PANELS = {
 "water": {"anchor": ("4xLC", ["LC"]*4), "sets": [
    ["LC"]*4, ["LC","C","C","C"], ["LC","LC","L","L"], ["C","C","L","L"], ["SC_lo","LC","LC","LC"],
    ["SC_lo","C","L","L"], ["SC_lo","B","B","B"], ["S_lo","LC","LC","LC"], ["S_lo","C","C","L"], ["SC_lo","SC_lo","LC","LC"]],
   "anchor_hi": ("2xSC", ["SC"]*2), "sets_hi": [
    ["SC","SC"], ["SC","S"], ["S","LC","LC","LC"], ["S","LC","LC","LC","LC"], ["SC","LC","LC","LC"], ["S","C","C","L","L"],
    ["SC_lo"]*6, ["S","SC_lo","SC_lo","SC_lo"]]},
 "drone": {"anchor": ("4xLC", ["LC"]*4), "sets": [
    ["LC"]*4, ["TC","TC","TC","B"], ["TC","LC","T","T"], ["T"]*5, ["T","T","LC","LC"], ["TC","T","T","T"],
    ["C","C","L","L"], ["LC","C","C","L"], ["R","R","LC","LC"], ["T","T","T","T"]],
   "anchor_hi": ("1xTC_hi+2xLC", ["TC_hi","LC","LC"]), "sets_hi": [
    ["TC_hi","LC","LC"], ["T_hi","LC","LC","C"], ["TC"]*4, ["LC"]*5, ["T"]*5 + ["LC"], ["LC_hi","LC","LC","C"]]},
 "swarm": {"anchor": ("4xLC", ["LC"]*4), "sets": [
    ["LC"]*4, ["C","C","R","R"], ["L","L","TC","R"], ["LC","C","TC","B"], ["B"]*5, ["T","T","LC","LC"],
    ["C","C","L","L"], ["LC","C","C","L"], ["TC","TC","TC"], ["T","T","T","LC"]],
   "anchor_hi": ("4xTC", ["TC"]*4), "sets_hi": [
    ["TC"]*4, ["LC"]*5, ["T","T","LC","LC","L"], ["C","C","C","L","L","T"], ["TC","TC","LC","LC","L"]]},
}
from collections import Counter
def fmt(c):
    cc = Counter(c); return " + ".join(f"{v} {k2}" for k2, v in sorted(cc.items(), key=lambda z: -z[1]))
for dom in res:
    ty = res[dom]["types"]; pan = PANELS[dom]; outp = {}
    for akey, skey in (("anchor","sets"),("anchor_hi","sets_hi")):
        an, aset = pan[akey]; B = sum(ty[t]["cost_usd"] for t in aset)
        rows = []
        for s in pan[skey]:
            c = sum(ty[t]["cost_usd"] for t in s)
            eh = min(ty[t]["endurance_h_light_on"] for t in s)
            rows.append({"team": fmt(s), "n": len(s), "cost_usd": c, "dev_pct": round(100*(c-B)/B,1), "min_endurance_h_light_on": eh})
        outp[an] = {"budget_usd": B, "teams": rows}
    res[dom]["mve0_panels"] = outp
    print(dom, yaml.safe_dump(outp, sort_keys=False, width=140))
yaml.safe_dump(res, open("/tmp/lumen_params/cost_body.yaml", "w"), sort_keys=False, width=120)
