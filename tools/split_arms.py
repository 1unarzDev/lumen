"""Build tune_arms part-N plan: keep units whose group is not excluded; re-pack into jobs <= cap seconds (D0030).
usage: python tools/split_arms.py FULL_PLAN.json OUT.json EXCLUDE_GROUPS.json [EXTRA_GROUP ...]"""
import json, sys
full, out, g1 = sys.argv[1:4]
excl = set(json.load(open(g1))) | set(sys.argv[4:])
d = json.load(open(full))
seeds = d["jobs"][0].get("seeds")
assert all(j.get("seeds") == seeds for j in d["jobs"]), "jobs differ in seeds"
units = [u for j in d["jobs"] for u in j["units"] if u["group"] not in excl]
cap = max(float(j.get("est_s", 900)) for j in d["jobs"])
jobs, cur, t = [], [], 0.0
for u in units:
    e = float(u.get("est_s", 300))
    if cur and t + e > cap:
        jobs.append({"units": cur, "est_s": t}); cur, t = [], 0.0
    cur.append(u); t += e
if cur: jobs.append({"units": cur, "est_s": t})
for i, j in enumerate(jobs):
    j["job"] = i
    j["seeds"] = seeds
d["jobs"] = jobs
d.setdefault("meta", {})["split"] = {"excluded_groups": sorted(excl), "kept_units": len(units), "jobs": len(jobs)}
json.dump(d, open(out, "w"))
print(f"kept {len(units)} units in {len(jobs)} jobs; groups {len({u['group'] for u in units})}; est {sum(j['est_s'] for j in jobs)/3600:.1f} job-h")
