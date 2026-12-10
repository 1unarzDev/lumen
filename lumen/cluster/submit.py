"""Send a wave of lumen jobs to the research cluster (project modular; free workers first, or rented cpu boxes).

  python -m lumen.cluster.submit --cells CELLS.json --campaign lumen-<what>-<n> [--runner lumen.experiments.mve0]
         [--purpose "..."] [--threads 1] [--max-jobs 2000] [--rented-only] [--no-canary-job] [--allow-heldout]
         [--only 0:50] [--dry-run]

CELLS.json is what `python -m lumen.experiments.mve0 plan --out CELLS.json` writes: {"meta": ..., "jobs": [...]};
job J runs `python -m <runner> run --cells cells.json --job J --out $CRANE_RUN_DIR/artifacts` (one 5-30 min chunk;
checkpointed per unit, so a preempted lease resumes). est_seconds per job = 1.3 x the job's planned est_s + 180 s
(venv install), from the pilot-measured per-episode times.

What it does (nothing is committed in ~/lumen):
  * copies the lumen package (working tree, dirty or not), pyproject.toml, docs/design/cost_model.yaml, cells.json,
    COMMIT (~/lumen HEAD [+dirty hash]) and dirty.diff into a one-commit repo at
    ~/.cache/marine-runs/2026-12/lumen/cluster/<campaign>/push and bundles it to the coordinator;
  * writes rc-job/1 py_command jobs, tags ["cloud-ok"] (free workers and any box advertising cloud-ok;
    --rented-only = ["cloud-ok", "cpu", "rented", "vast"]: rented cpu boxes only), plus a
    1-3 min canary job (lumen.cluster.canary_runner, priority 0) unless --no-canary-job;
  * threads are bounded: lumen.cluster.launch pins each job to $LUMEN_THREADS cores before numba imports;
  * the run line builds a cached venv (/workspace/venv-lumen, or ~/.cache/lumen-cluster on a free worker without a
    writable /workspace; flock-guarded, once per box per dependency set) with the pinned deps of ~/.cache/lumen-venv;
  * submits with `research submit -p modular jobs.json` (--project to override).
Guards: seeds in TEST [5e6, 6e6) or UNSEEN [7e6, 8e6) need --allow-heldout; --max-jobs; campaign must be
lumen-<what>-<n> and new (a tripped batch is resubmitted under a new name, never resumed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

# package the checkout this module was imported from (was hard-coded ~/lumen; D0055)
LUM = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.expanduser("~/.cache/marine-runs/2026-12/lumen/cluster")
RESEARCH = os.path.expanduser("~/research-cluster/bin/research")
PROJECT = os.environ.get("LUMEN_RC_PROJECT", "modular")   # token: ~/.config/research-cluster/<project>.token
RESERVED = {"TEST": (5_000_000, 5_999_999), "UNSEEN": (7_000_000, 7_999_999)}
# pinned to the local ~/.cache/lumen-venv (py3.12) so box results match local pilots
DEPS = ["numpy==2.5.5", "scipy==1.18.1", "numba==0.68.1", "pyyaml==6.0.4"]
CANARY_RUNNER = "lumen.cluster.canary_runner"
EXTRA_FILES = ["pyproject.toml", "docs/design/cost_model.yaml"]


def sh(args, **kw):
    return subprocess.run(args, text=True, capture_output=True, **kw)


def _seed_ranges(obj, key=""):
    out = []
    if isinstance(obj, dict):
        for s0k, nk in (("seed0", "n_seeds"), ("train_seed0", "n_train"), ("eval_seed0", "n_eval")):
            if isinstance(obj.get(s0k), int) and isinstance(obj.get(nk), int) and obj[nk] > 0:
                out.append((obj[s0k], obj[s0k] + obj[nk] - 1))
        for k, v in obj.items():
            out += _seed_ranges(v, k)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += _seed_ranges(v, key)
    elif isinstance(obj, int) and not isinstance(obj, bool) and "seed" in key.lower():
        out.append((obj, obj))
    return out


def heldout_hits(cells):
    hits = set()
    for lo, hi in _seed_ranges(cells):
        for name, (a, b) in RESERVED.items():
            if lo <= b and hi >= a:
                hits.add(name)
    return sorted(hits)


def build_push(campaign, cells_path, force=False):
    base = os.path.join(ROOT, campaign)
    push = os.path.join(base, "push")
    if os.path.exists(os.path.join(base, "submitted.json")) and not force:
        raise SystemExit(f"{campaign} was already submitted ({base}); use a NEW campaign name (lumen-<what>-<n+1>)")
    if os.path.exists(push):
        shutil.rmtree(push)
    os.makedirs(push)
    head = sh(["git", "-C", LUM, "rev-parse", "HEAD"]).stdout.strip()
    diff = sh(["git", "-C", LUM, "diff", "HEAD", "--", "lumen"]).stdout
    status = sh(["git", "-C", LUM, "status", "--porcelain", "--", "lumen"]).stdout
    shutil.copytree(os.path.join(LUM, "lumen"), os.path.join(push, "lumen"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.nbi", "*.nbc"))
    for f in EXTRA_FILES:
        src = os.path.join(LUM, f)
        if os.path.exists(src):
            os.makedirs(os.path.dirname(os.path.join(push, f)) or push, exist_ok=True)
            shutil.copy(src, os.path.join(push, f))
    shutil.copy(cells_path, os.path.join(push, "cells.json"))
    dirty_h = hashlib.sha1(diff.encode() + status.encode()).hexdigest()[:8] if status.strip() else ""
    with open(os.path.join(push, "COMMIT"), "w") as f:
        f.write(head[:12] + ("+dirty-" + dirty_h if dirty_h else "") + "\n")
    with open(os.path.join(push, "dirty.diff"), "w") as f:
        f.write("# git status --porcelain -- lumen\n" + "".join("# " + l + "\n" for l in status.splitlines()) + diff)
    g = ["git", "-C", push]
    for c in (g + ["init", "-q"], g + ["add", "-A"],
              g + ["-c", "user.name=lumen", "-c", "user.email=lumen@local", "commit", "-qm",
                   f"{campaign} @ {head[:12]}"]):
        r = sh(c)
        if r.returncode:
            raise SystemExit(f"push repo: {' '.join(c[3:])} failed: {r.stderr[-300:]}")
    sha = sh(g + ["rev-parse", "HEAD"]).stdout.strip()
    return base, push, sha, head, dirty_h


def run_line(name, runner, job, threads, deps, sub="run"):
    req = " ".join(f"'{d}'" for d in deps)
    h = hashlib.sha1(" ".join(sorted(deps)).encode()).hexdigest()[:12]
    V = "$W/venv-lumen"
    cmd = f'{runner} {sub} ' if sub else f'{runner} '
    return (
        f'set -e; S="$PWD/src/{name}"; '
        f'test -f "$S/lumen/__init__.py" || {{ echo "repo missing at $S" >&2; ls -la "$PWD" "$PWD/src" >&2; exit 3; }}; '
        f'T0=$(date +%s); mkdir -p "$CRANE_RUN_DIR/artifacts"; '
        f'W=/workspace; mkdir -p $W 2>/dev/null && [ -w $W ] || W="${{XDG_CACHE_HOME:-$HOME/.cache}}/lumen-cluster"; '
        f'mkdir -p "$W"; '
        f'exec 9>"$W/venv-lumen.lock"; flock 9; '
        f'if [ "$(cat {V}/.stamp 2>/dev/null)" != "{h}" ]; then '
        f'  [ -x {V}/bin/python ] || python3 -m venv {V} || python3 -m uv venv -q {V} '
        f'    || {{ python3 -m pip install -q --user uv && python3 -m uv venv -q {V}; }}; '
        f'  if python3 -m uv --version >/dev/null 2>&1; then python3 -m uv pip install -q --python {V}/bin/python {req}; '
        f'  else {V}/bin/python -m pip install -q --no-cache-dir {req}; fi; '
        f'  echo {h} > {V}/.stamp; INSTALLED=1; fi; '
        f'flock -u 9; exec 9>&-; T1=$(date +%s); '
        f'TH={threads}; export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH NUMBA_NUM_THREADS=$TH '
        f'LUMEN_THREADS=$TH NUMBA_THREADING_LAYER=workqueue NUMBA_CACHE_DIR=$W/numbacache-lumen '
        f'PYTHONPATH="$S" PYTHONUNBUFFERED=1; cd "$S"; '
        f'set +e; {V}/bin/python -m lumen.cluster.launch {cmd}--cells cells.json --job {job} '
        f'--out "$CRANE_RUN_DIR/artifacts"; RC=$?; set -e; '
        f'T2=$(date +%s); '
        f'{V}/bin/python - "$CRANE_RUN_DIR" $((T1-T0)) $((T2-T1)) "${{INSTALLED:-0}}" $RC $T0 <<\'PYEOF\'\n'
        'import json, math, os, sys\n'
        'd, ins, run, fresh, rc, t0 = sys.argv[1], *map(float, sys.argv[2:])\n'
        'm = {}\n'
        'p = os.path.join(d, "artifacts", "metrics.json")\n'
        'if os.path.exists(p):\n'
        '    try:\n'
        '        m = {k: float(v) for k, v in json.load(open(p)).items() if isinstance(v, (int, float)) and math.isfinite(v)}\n'
        '    except Exception:\n'
        '        m = {}\n'
        'm.update(lum_install_s=ins, lum_run_s=run, lum_fresh_install=fresh, lum_rc=rc, lum_t0=t0)\n'
        'json.dump(dict(list(m.items())[-1000:]), open(os.path.join(d, "metrics.json"), "w"))\n'
        'PYEOF\n'
        'exit $RC'
    )


def parse_only(s, n):
    if not s:
        return list(range(n))
    a, b = (s.split(":") + [""])[:2]
    return list(range(int(a or 0), int(b) if b else n))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True, help="CELLS.json from `lumen.experiments.mve0 plan`")
    ap.add_argument("--campaign", required=True, help="lumen-<what>-<n>")
    ap.add_argument("--runner", default="lumen.experiments.mve0", help="module with a `run --cells --job --out` CLI")
    ap.add_argument("--threads", default="1", help="threads per job (1 core slot per job on cpu boxes)")
    ap.add_argument("--max-jobs", type=int, default=2000, help="budget guard: refuse waves larger than this")
    ap.add_argument("--only", default=None, help="submit a slice of the job list, e.g. 0:200 (job ids are kept)")
    ap.add_argument("--rented-only", action="store_true", help="tags cloud-ok,cpu,rented,vast (rented boxes only)")
    ap.add_argument("--no-canary-job", action="store_true")
    ap.add_argument("--allow-heldout", action="store_true")
    ap.add_argument("--priority", type=int, default=2)
    ap.add_argument("--purpose", default=None)
    ap.add_argument("--submitter", default="lumen")
    ap.add_argument("--project", default=PROJECT, help="research-cluster project (default modular)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    project = a.project

    if not re.fullmatch(r"lumen-[a-z0-9][a-z0-9_.]*(-[a-z0-9_.]+)*-\d+", a.campaign):
        raise SystemExit("campaign must be named lumen-<what>-<n> (lowercase), e.g. lumen-mve0-1")
    mod = a.runner.replace(".", "/")
    if not a.runner.startswith("lumen.") or not os.path.exists(os.path.join(LUM, mod + ".py")):
        raise SystemExit(f"runner {a.runner} not found under {LUM}")
    raw = json.load(open(a.cells))
    jobs_spec = raw.get("jobs") if isinstance(raw, dict) else raw
    if not isinstance(jobs_spec, list) or not jobs_spec:
        raise SystemExit("cells.json must hold a non-empty 'jobs' list")
    hits = heldout_hits(raw)
    if hits and not a.allow_heldout:
        raise SystemExit(f"cells contain seeds in reserved held-out range(s) {hits}; pass --allow-heldout if intended")
    sel = parse_only(a.only, len(jobs_spec))
    n = len(sel) + (0 if a.no_canary_job else 1)
    if n > a.max_jobs:
        raise SystemExit(f"{n} jobs > --max-jobs {a.max_jobs} (budget guard)")
    ests = {j: int(min(240 * 60, 1.3 * float(jobs_spec[j].get("est_s", 900)) + 180)) for j in sel}
    if max(ests.values()) >= 240 * 60:
        raise SystemExit("a job exceeds the 240 min limit: re-plan with a smaller --chunk-min")

    base, push, sha, head, dirty = build_push(a.campaign, a.cells, a.force)
    name = "lumen_" + a.campaign.replace("-", "_").replace(".", "_")
    tags = ["cloud-ok", "cpu", "rented", "vast"] if a.rented_only else ["cloud-ok"]
    meta_c = raw.get("meta", {}) if isinstance(raw, dict) else {}
    purpose = a.purpose or (f"lumen {a.campaign}: MVE-0 decision-variable headroom, {len(sel)} chunks "
                            f"({meta_c.get('n_units', '?')} cell x arm units) of tuned search episodes")
    repos = [{"name": name, "url": push, "ref": sha}]

    def job(jid, runner, j, est, prio, canary, sub):
        return {"schema": "rc-job/1", "job_id": jid, "kind": "py_command", "purpose": purpose, "est_seconds": est,
                "submitter": a.submitter, "campaign": a.campaign, "priority": prio, "seeds": [int(j)],
                "repos": repos, "max_attempts": 3, "needs": {"os": ["linux"], "gpu": False, "tags": tags},
                "spec": {"run": run_line(name, runner, j, a.threads, DEPS, sub), "lineage": f"lumen:{runner}",
                         **({"canary": True} if canary else {})}}

    jobs = []
    if not a.no_canary_job:
        jobs.append(job(f"{a.campaign}.canary", CANARY_RUNNER, 0, 300, 0, True, ""))
    for k, j in enumerate(sel):
        c0 = a.no_canary_job and k == 0
        jobs.append(job(f"{a.campaign}.{j:05d}", a.runner, j, ests[j], 0 if c0 else a.priority, c0, "run"))
    jp = os.path.join(base, "jobs.json")
    json.dump({"jobs": jobs}, open(jp, "w"), indent=1)
    meta = dict(campaign=a.campaign, project=project, runner=a.runner, jobs=[x["job_id"] for x in jobs], push=push, push_sha=sha,
                lumen_head=head, dirty=dirty, threads=a.threads, deps=DEPS, tags=tags,
                est_total_h=sum(ests.values()) / 3600.0, cells_meta=meta_c,
                created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(meta, open(os.path.join(base, "campaign.json"), "w"), indent=1)
    print(f"{len(jobs)} jobs -> {jp}  (push {sha[:12]}, lumen {head[:12]}{' +dirty ' + dirty if dirty else ''}; "
          f"est {meta['est_total_h']:.1f} job-h)")
    if a.dry_run:
        print("dry run: nothing uploaded or submitted")
        return 0
    r = sh([RESEARCH, "bundle", "push", "-p", project, name, push, sha], timeout=900)
    if r.returncode:
        raise SystemExit("bundle push failed: " + (r.stderr or r.stdout)[-400:])
    r = sh([RESEARCH, "submit", "-p", project, jp], timeout=900)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode or any(w in out.lower() for w in ("refused", "rejected", "invalid", "error")):
        raise SystemExit(f"submit refused (exit {r.returncode}):\n{out[-2000:]}")
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    print("\n".join(lines[:3] + (["..."] if len(lines) > 4 else []) + lines[-1:] if len(lines) > 4 else lines))
    json.dump(dict(meta, submitted=time.time()), open(os.path.join(base, "submitted.json"), "w"), indent=1)
    print(f"watch:   python -m lumen.cluster.collect --campaign {a.campaign} --project {project} [--wait 1800]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
