"""Report and download a lumen campaign's results.

  python -m lumen.cluster.collect --campaign lumen-<what>-<n> [--wait SECONDS] [--no-download]

Counts done / failed / running / queued (the coordinator's view, as `research status -p modular --campaign C`), prints
the error of each failed job (details: `research why -p modular JOB`), and downloads every artifact of every finished
job into ~/.cache/marine-runs/2026-12/lumen/cluster/<campaign>/results/<job_id>/ (existing files are skipped), plus
the run files (metrics.json with lum_install_s/lum_run_s, command.log, provenance.json); your files are
in <job_id>/artifacts/ and a campaign summary as results/_status.json. All MVE-0 rows CSVs are merged into
results/mve0_rows_all.csv (analyse with `python -m lumen.experiments.mve0_analyze --rows '<that file>' --out DIR`).
--wait S blocks (one `research wait`, not a poll loop) until every job is terminal or S seconds pass.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.expanduser("~/research-cluster"))
from crane_cluster.rc import Api, read_token, DEFAULT_URL  # noqa: E402

ROOT = os.path.expanduser("~/.cache/marine-runs/2026-12/lumen/cluster")
RESEARCH = os.path.expanduser("~/research-cluster/bin/research")
PROJECT = os.environ.get("LUMEN_RC_PROJECT", "modular")
TERMINAL = ("done", "failed", "dead", "cancelled")


def api():
    return Api(os.environ.get("RC_URL", DEFAULT_URL), read_token(PROJECT))


def viewer_api():
    """Artifact reads need a platform viewer token (project tokens get 401 on /v1/artifacts)."""
    tok = os.environ.get("RC_VIEWER_TOKEN", "").strip()
    for n in ("platform-viewer.token", f"{PROJECT}-viewer.token", "crane-viewer.token"):
        if tok:
            break
        try:
            tok = open(os.path.expanduser(f"~/.config/research-cluster/{n}")).read().strip()
        except OSError:
            pass
    if not tok:
        raise SystemExit("no viewer token: set RC_VIEWER_TOKEN or write ~/.config/research-cluster/platform-viewer.token")
    return Api(os.environ.get("RC_URL", DEFAULT_URL), tok)


def jobs_of(A, campaign):
    q = urllib.parse.urlencode({"campaign": campaign, "limit": 1000})
    views = A.call("GET", f"/v1/projects/{PROJECT}/jobs?{q}").get("jobs", [])
    # the listing caps at 1000 rows; add the campaign's other submitted job ids (from the local jobs.json written by
    # submit) as status 'done?' so their artifacts are fetched too (jobs without artifacts are simply skipped)
    seen = {v["job_id"].split("/")[-1] for v in views}
    jp = os.path.expanduser(f"~/.cache/marine-runs/2026-12/lumen/cluster/{campaign}/jobs.json")
    if len(views) >= 1000 and os.path.exists(jp):
        try:
            js = json.load(open(jp))
            js = js if isinstance(js, list) else js.get("jobs", [])
            for j in js:
                jid = j.get("job_id", "").split("/")[-1]
                if jid and jid not in seen:
                    views.append({"job_id": f"{PROJECT}/{jid}", "status": "done", "synthetic": True})
                    seen.add(jid)
        except Exception as e:  # pragma: no cover
            print("jobs.json read failed:", e)
    n = int(os.environ.get("LUMEN_COLLECT_N", "0"))  # sliced submissions overwrite jobs.json: give the job count
    for i in range(n):
        jid = f"{campaign}.{i:05d}"
        if jid not in seen:
            views.append({"job_id": f"{PROJECT}/{jid}", "status": "done", "synthetic": True}); seen.add(jid)
    return views


def fetch(A, key):
    req = A._req("GET", "/v1/artifact/" + urllib.parse.quote(key, safe=""))
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def download(A, views, out):
    n_files = n_bytes = 0
    for v in views:
        if v.get("status") not in TERMINAL:
            continue
        jid = v["job_id"].split("/")[-1]
        d = os.path.join(out, jid)
        os.makedirs(d, exist_ok=True)
        arts = A.call("GET", "/v1/artifacts?" + urllib.parse.urlencode({"job": f"{PROJECT}/{jid}"})).get("artifacts", [])
        # one run per attempt (run_id <job>.a<attempt>.s<seed>): keep only the newest attempt's files
        runs = sorted({x.get("run_id") or "" for x in arts}, key=lambda r: (int(r.rsplit(".a", 1)[-1].split(".")[0])
                                                                           if ".a" in r else 0, r))
        for art in [x for x in arts if (x.get("run_id") or "") == (runs[-1] if runs else "")]:
            rel = art.get("name") or art["key"].split("/")[-1]
            rel = rel[2:] if rel.startswith("s/") else rel   # artifacts/<your files>, metrics.json, command.log, ...
            dst = os.path.join(d, rel)
            if os.path.exists(dst) and (not art.get("size") or os.path.getsize(dst) == art["size"]):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            data = fetch(A, art["key"])
            with open(dst + ".part", "wb") as f:
                f.write(data)
            os.replace(dst + ".part", dst)
            n_files += 1
            n_bytes += len(data)
    return n_files, n_bytes


def merge_rows(out):
    """Concatenate every <job>/artifacts/mve0_rows_job*.csv into out/mve0_rows_all.csv (header union)."""
    import csv
    import glob
    paths = sorted(glob.glob(os.path.join(out, "*", "artifacts", "mve0_rows_job*.csv")))
    rows, keys = [], []
    for p in paths:
        for r in csv.DictReader(open(p)):
            rows.append(r)
            for k in r:
                if k not in keys:
                    keys.append(k)
    if rows:
        with open(os.path.join(out, "mve0_rows_all.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
    return len(paths), len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--wait", type=int, default=0, help="seconds to block until all jobs are terminal")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--project", default=None, help="research-cluster project (default modular / $LUMEN_RC_PROJECT)")
    a = ap.parse_args(argv)
    global PROJECT
    if a.project:
        PROJECT = a.project
    A = api()
    views = jobs_of(A, a.campaign)
    if not views:
        raise SystemExit(f"no jobs in campaign {a.campaign} (project {PROJECT})")
    if a.wait:
        live = [v["job_id"].split("/")[-1] for v in views if v.get("status") not in TERMINAL]
        if live:
            subprocess.run([RESEARCH, "wait", "-p", PROJECT, *live, "--timeout", str(a.wait)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            views = jobs_of(A, a.campaign)
    by = {}
    for v in views:
        by.setdefault(v.get("status", "?"), []).append(v)
    cnt = {k: len(by.get(k, [])) for k in ("done", "failed", "dead", "cancelled", "leased", "queued")}
    print(f"{a.campaign}: {len(views)} jobs | done {cnt['done']} | failed {cnt['failed'] + cnt['dead']} | "
          f"running {cnt['leased']} | queued {cnt['queued']} | cancelled {cnt['cancelled']}")
    for v in by.get("failed", []) + by.get("dead", []):
        print(f"  FAILED {v['job_id']}: {str(v.get('last_error') or '')[:240]}  (research why -p {PROJECT} {v['job_id']})")
    for v in by.get("queued", [])[:3]:
        if v.get("why"):
            print(f"  queued {v['job_id']}: {v['why']}")
    out = os.path.join(ROOT, a.campaign, "results")
    os.makedirs(out, exist_ok=True)
    if not a.no_download:
        nf, nb = download(viewer_api(), views, out)
        print(f"downloaded {nf} new files ({nb / 1e6:.1f} MB) -> {out}")
        npth, nrow = merge_rows(out)
        print(f"merged {nrow} rows from {npth} CSVs -> {os.path.join(out, 'mve0_rows_all.csv')}")
    json.dump({"counts": cnt, "jobs": {v["job_id"]: {k: v.get(k) for k in ("status", "attempts", "last_error", "metrics",
                                                                              "leased_by", "started_at", "finished_at")}
                                       for v in views}}, open(os.path.join(out, "_status.json"), "w"), indent=1,
              default=str)
    return 0 if cnt["failed"] + cnt["dead"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
