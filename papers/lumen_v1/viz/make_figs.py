"""One command rebuilds every group-B data figure from one snapshot (FIGURES.md §0 data contract).

    ~/lumen/.venv/bin/python papers/lumen_v1/viz/make_figs.py --snap data/paper-method-v1
    ~/lumen/.venv/bin/python papers/lumen_v1/viz/make_figs.py --snap data/dryrun_dev --aux /data/lumen/paper_viz/dev_regime

Writes figs/headline.pdf (Fig. 4), figs/regime.pdf (Fig. 5; cut if the snapshot has no regime/ablation/stress data),
figs/teams.pdf (Fig. 7; only if the snapshot has fig_team.csv), and figs/ranges.pdf (Fig. 2; no snapshot dependence:
capability tables at the method tag + public real data). Previews go to /data/lumen/paper_viz/previews/.
A figure from any snapshot other than paper-method-v1 (or from --aux) carries the red DEV DATA stamp.
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numbers as N  # noqa: E402  (viz/numbers.py; shims the stdlib ABCs)
import style as S  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", required=True)
    ap.add_argument("--aux", default=None, help="dev scratch analyze build for regime/ablation/team (DEV stamp)")
    ap.add_argument("--only", default="", help="comma list: ranges,headline,regime,teams")
    a = ap.parse_args(argv)
    snap = N.Snap(a.snap)
    aux = N.Snap(a.aux) if a.aux else None
    only = set(filter(None, a.only.split(",")))
    print(f"snapshot {snap.path}  dev={snap.is_dev}" + (f"  aux={aux.path}" if aux else ""))
    status = {}

    def run(name, fn):
        if only and name not in only:
            return
        try:
            status[name] = fn()
        except Exception as e:  # one broken figure must not stop the others
            traceback.print_exc()
            status[name] = f"FAILED: {e}"

    def ranges():
        import fig_ranges
        return S.save(fig_ranges.build(), "ranges")

    def headline():
        import fig_headline
        return S.save(fig_headline.build(snap), "headline")

    def regime():
        import fig_regime
        fig = fig_regime.build(snap, aux)
        return "cut (no regime, ablation or stress data)" if fig is None else S.save(fig, "regime")

    def teams():
        import fig_teams
        fig = fig_teams.build(snap, aux)
        return "cut (no fig_team.csv)" if fig is None else S.save(fig, "teams")

    run("ranges", ranges)
    run("headline", headline)
    run("regime", regime)
    if os.path.exists(os.path.join(HERE, "fig_teams.py")):
        run("teams", teams)
    for k, v in status.items():
        print(f"  {k:9s} {v}")
    return 0 if not any(str(v).startswith("FAILED") for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
