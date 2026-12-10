"""Snapshot reader + DEV stamp for every lumen v1 data figure (owned by figure group B; group A imports it).

Every number in a figure comes from the same snapshot as the \\nv{} macros: papers/lumen_v1/data/<snap>/
(column docs: scripts/fig_inputs.md). Standard library only.

    import numbers as N            # NB: shadows the stdlib `numbers`; import it as `import viz.numbers` or
    from numbers import Snap       #     put papers/lumen_v1/viz first on sys.path (done by make_figs.py)
    snap = Snap("data/dryrun_dev")           # also accepts "dryrun_dev" or an absolute path
    snap.is_dev                               # True unless the snapshot is paper-method-v1
    rows = snap.csv("fig_paired")            # list of dicts, numeric fields as float (NaN for blank), bools parsed
    r = snap.one("fig_paired", domain="asv", arm="stack", metric="auc")      # one row or None
    snap.analysis["illustrative"]["asv"]["stack"]["seed"]
    snap.stamp(fig)                           # red 6 pt "DEV DATA · dryrun_dev" top right when is_dev
    fmt_signed(0.0213, 3) -> "+0.021";  fmt_ci(lo, hi, 3) -> "[+0.013, +0.031]";  fmt_wins(r) -> "30/32"
"""
from __future__ import annotations

import os
import sys


def _stdlib_numbers_shim():
    """This file shadows the stdlib `numbers` module when papers/lumen_v1/viz is on sys.path (scripts run from viz/).
    numpy, fractions, decimal, ... import `numbers` for its ABCs, so load the real module and re-export them."""
    import importlib.util
    import sysconfig
    p = os.path.join(sysconfig.get_paths()["stdlib"], "numbers.py")
    spec = importlib.util.spec_from_file_location("_stdlib_numbers", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return {k: getattr(m, k) for k in m.__all__}


if __name__ == "numbers" or "numbers" not in sys.modules or sys.modules.get("numbers") is sys.modules.get(__name__):
    globals().update(_stdlib_numbers_shim())

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
DATA = os.path.join(PAPER, "data")
FINAL_SNAP = "paper-method-v1"
DEV_RED = "#d0021b"

DEC = {"auc": 3, "auc_e": 3, "HOTA": 3, "IDF1": 3, "q_end": 3, "map_cov": 3,
       "GOSPA": 2, "gospa_ms": 2, "energy_wh": 1, "E": 1, "bits": 0}

_TEXT_COLS = {"domain", "arm", "metric", "kind", "who", "ref", "direction", "method", "variant", "full", "cell",
              "status", "family", "roster", "chan", "mode", "stream", "kind_", "csv"}


def _conv(k, v):
    if v is None:
        return v
    if k in _TEXT_COLS:
        return v
    s = v.strip()
    if s == "":
        return float("nan")
    if s in ("True", "False"):
        return s == "True"
    try:
        return float(s)
    except ValueError:
        return s


def resolve(snap):
    """'data/x', 'x' or an absolute path -> absolute snapshot dir (must contain analysis.json or fig_*.csv)."""
    cands = [snap, os.path.join(PAPER, snap), os.path.join(DATA, snap)]
    for c in cands:
        c = os.path.abspath(os.path.expanduser(c))
        if os.path.isdir(c):
            return c
    raise FileNotFoundError(f"snapshot not found: {snap} (looked in {DATA})")


class Snap:
    def __init__(self, snap):
        self.path = resolve(snap)
        self.name = os.path.basename(self.path.rstrip("/"))
        self._cache = {}
        self._analysis = None

    # ---- provenance ----
    @property
    def is_dev(self):
        """True unless this is the paper snapshot AND analysis.json says dev is false."""
        if self.name != FINAL_SNAP:
            return True
        a = self.analysis
        return bool(a.get("dev", False)) if a else True

    @property
    def analysis(self):
        if self._analysis is None:
            p = os.path.join(self.path, "analysis.json")
            self._analysis = json.load(open(p)) if os.path.exists(p) else {}
        return self._analysis

    def has(self, name):
        return os.path.exists(os.path.join(self.path, _fname(name)))

    # ---- tables ----
    def csv(self, name):
        """Rows of fig_<...>.csv as dicts (numbers -> float, blank -> NaN). Missing file -> []."""
        name = _fname(name)
        if name not in self._cache:
            p = os.path.join(self.path, name)
            if not os.path.exists(p):
                self._cache[name] = []
            else:
                with open(p, newline="") as f:
                    self._cache[name] = [{k: _conv(k, v) for k, v in r.items()} for r in csv.DictReader(f)]
        return self._cache[name]

    def rows(self, name, **where):
        return [r for r in self.csv(name) if all(_eq(r.get(k), v) for k, v in where.items())]

    def one(self, name, **where):
        rs = self.rows(name, **where)
        return rs[0] if rs else None

    def val(self, name, col, default=float("nan"), **where):
        r = self.one(name, **where)
        if r is None:
            return default
        v = r.get(col, default)
        return default if v is None else v

    # ---- stamp ----
    def stamp(self, fig, x=0.998, y=0.998, fontsize=6.0):
        """Red 'DEV DATA · <snapshot>' at the top right of the figure, unless this is the paper snapshot."""
        if not self.is_dev:
            return None
        return fig.text(x, y, f"DEV DATA · {self.name}", ha="right", va="top", fontsize=fontsize,
                        color=DEV_RED, fontweight="bold", family="sans-serif", zorder=100)


def _fname(name):
    if not name.endswith(".csv") and not name.endswith(".json") and not name.endswith(".md"):
        name = name + ".csv"
    return name


def _eq(a, b):
    if isinstance(b, (list, tuple, set)):
        return any(_eq(a, x) for x in b)
    if isinstance(a, float) and isinstance(b, (int, float)):
        return math.isclose(a, float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


# ---- formatting (matches make_numbers.py: signed values '+0.022', unicode minus in figures) --------------------
MINUS = "−"


def fmt(x, nd=3):
    if isnan(x):
        return "–"
    s = f"{x:.{nd}f}"
    return s.replace("-", MINUS)


def fmt_signed(x, nd=3):
    if isnan(x):
        return "–"
    s = f"{x:+.{nd}f}"
    if float(s) == 0:
        s = f"{0:.{nd}f}"
        s = "±" + s
    return s.replace("-", MINUS)


def fmt_ci(lo, hi, nd=3, signed=True):
    f = fmt_signed if signed else fmt
    return f"[{f(lo, nd)}, {f(hi, nd)}]"


def fmt_wins(r, wins="wins", n="n_seeds"):
    if r is None or isnan(r.get(wins)) or isnan(r.get(n)):
        return ""
    return f"{int(r[wins])}/{int(r[n])}"


def ci_excludes_zero(lo, hi):
    return not (isnan(lo) or isnan(hi)) and (lo > 0 or hi < 0)
