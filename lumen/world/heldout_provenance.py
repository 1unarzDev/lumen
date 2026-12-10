"""Provenance proof for the OP-50 / D0115 held-out map families: no family name occurs in any existing result
file, decision row, tidy csv or tuned json of the repo (or in any earlier commit of it).

    python -m lumen.world.heldout_provenance            # writes docs/v2/S0/new_maps_provenance.json

Scope: every file under the repo except .git, __pycache__ and the files that DEFINE the families (allowlist
below). Text files are streamed (1 MB chunks, overlap for split names); .npz / .zip members and .npy files are
searched as raw bytes in UTF-8 and UTF-32-LE (numpy unicode arrays). Git history: `git log --all -S <name>` lists
any commit that ever added or removed the string. Pass = no hit outside the allowlist and no history hit before
the defining commit. The proof records gen_sha256 of the generator sources (freeze them before the pilot).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FAMILIES = {"water": ["debris_slope", "canyon_wall"], "air": ["orchard_rows", "container_yard"]}
GEN_SOURCES = ["lumen/world/water_heldout.py", "lumen/world/air_extra.py", "lumen/world/heldout_common.py"]
ALLOWLIST = GEN_SOURCES + ["lumen/world/heldout_provenance.py", "lumen/bench/registry.py",
                           "tests/test_heldout_maps.py", "docs/v2/S0/new_maps_provenance.json"]
OUT = "docs/v2/S0/new_maps_provenance.json"
CHUNK = 1 << 20


def _patterns(names):
    pats = {}
    for nm in names:
        pats[nm] = [nm.encode("utf-8"), nm.encode("utf-32-le")]
    return pats


def _stream_hits(fh, pats):
    hits, tail = set(), b""
    keep = max(len(p) for ps in pats.values() for p in ps)
    while True:
        buf = fh.read(CHUNK)
        if not buf:
            break
        data = tail + buf
        for nm, ps in pats.items():
            if nm not in hits and any(p in data for p in ps):
                hits.add(nm)
        tail = data[-keep:]
    return hits


def scan_files(names):
    pats = _patterns(names)
    hits, n_files, n_bytes = {}, 0, 0
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".pytest_cache")]
        for f in files:
            p = os.path.join(root, f)
            rel = os.path.relpath(p, REPO)
            if rel in ALLOWLIST or not os.path.isfile(p):
                continue
            n_files += 1
            n_bytes += os.path.getsize(p)
            found = set()
            try:
                with open(p, "rb") as fh:
                    found |= _stream_hits(fh, pats)
                if f.endswith((".npz", ".zip")) and zipfile.is_zipfile(p):
                    with zipfile.ZipFile(p) as z:
                        for info in z.infolist():
                            found |= {nm for nm in names if nm in info.filename}
                            with z.open(info) as fh:
                                found |= _stream_hits(fh, pats)
            except OSError as e:
                hits.setdefault(rel, []).append(f"unreadable: {e}")
                continue
            for nm in sorted(found):
                hits.setdefault(rel, []).append(nm)
    return hits, n_files, n_bytes


def scan_history(names):
    out = {}
    for nm in names:
        r = subprocess.run(["git", "-C", REPO, "log", "--all", "--format=%h %s", "-S", nm], capture_output=True,
                           text=True, timeout=600)
        out[nm] = [ln for ln in r.stdout.splitlines() if ln.strip()]
    return out


def gen_sha():
    h = hashlib.sha256()
    per = {}
    for rel in GEN_SOURCES:
        b = open(os.path.join(REPO, rel), "rb").read()
        per[rel] = hashlib.sha256(b).hexdigest()
        h.update(rel.encode() + b"\0" + b)
    return h.hexdigest(), per


def main(argv=None):
    names = FAMILIES["water"] + FAMILIES["air"]
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    hits, n_files, n_bytes = scan_files(names)
    hist = scan_history(names)
    total, per = gen_sha()
    passed = not hits and not any(hist.values())
    proof = {
        "what": "OP-50 / D0115 held-out map families: name provenance",
        "scanned_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_head_at_scan": head,
        "families": FAMILIES,
        "scope": "every repo file except .git/__pycache__/.pytest_cache and the allowlist (files that define the "
                 "families); text streamed, npz/zip members + npy raw bytes in UTF-8 and UTF-32-LE; plus "
                 "git log --all -S <name> over the full history",
        "allowlist": ALLOWLIST,
        "files_scanned": n_files,
        "bytes_scanned": n_bytes,
        "file_hits_outside_allowlist": hits,
        "history_hits": hist,
        "pass": passed,
        "gen_sha256": total,
        "gen_sha256_per_file": per,
        "used_families_not_reused": {
            "water": ["scene:harbour", "scene:cave", "water_extra:harbour_berths", "water_extra:flooded_structure",
                      "water_extra:rock_cave", "water_extra:kelp_forest"],
            "air": ["air:canopy_forest", "air:burn_area", "air:building_floor", "air:rubble", "air:mine_cave"]},
        "code_path_rule": "new families import only Scene, occlusion_index (scene.py) and Grid (grid.py); no "
                          "generator, rasteriser, placement helper or parameter table of scene.py / water_extra.py "
                          "/ air.py (checked by tests/test_heldout_maps.py::test_no_shared_generator_code)",
    }
    with open(os.path.join(REPO, OUT), "w") as fh:
        json.dump(proof, fh, indent=1)
        fh.write("\n")
    print(json.dumps({"pass": passed, "files_scanned": n_files, "hits": hits, "history": hist}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
