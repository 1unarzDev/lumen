"""Confirmation jobs: cuetrace (per-seed summaries with targets ever tracked, identifications held at the end, energy,
detect->identify latency + every B.score field) on fresh seeds 300:332 x streams 1000/2000, one method per job.
    python tools/cueid/mkconfirm.py <codedir> <out> '<json {domain: {tag: {"lumen": knobs}}}>'
"""
import json
import sys

code, outp, variants = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
T = {"asv": 300, "rov": 600}
out = []


def job(tag, dom, method, knobs, ko, seeds="300:332"):
    k = f" --knobs '{json.dumps(knobs)}'" if knobs else ""
    out.append(f"cd /root/w/{code} && /opt/v/bin/python -m lumen.run.cuetrace --domain {dom} --seeds {seeds} --t {T[dom]} "
               f"--methods {method} --tag {tag}_k{ko} --key_offset {ko} --tuned --chunk 8{k} > /root/logs/{tag}_k{ko}_{dom}.log 2>&1")


for dom in ("asv", "rov"):
    for ko in (1000, 2000):
        job("CF_stack", dom, "stack", None, ko)
        job("CF_hern", dom, "hernandez", None, ko)
        job("CF_lbase", dom, "lumen", None, ko)
        for tag, kn in variants.get(dom, {}).items():
            job(tag, dom, "lumen", kn, ko)
open(outp, "w").write("\n".join(out) + "\n")
print(len(out), "jobs")
