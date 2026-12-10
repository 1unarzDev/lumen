"""Seed guards for the fresh window (DATA_LOOP §3.4): runners refuse fresh seeds unless the run declares itself fresh,
and a fresh run refuses any seed outside its declared block (raise, not warn).

Declared blocks (2026-12-07, before the method tag; docs/SYSTEM.md §4):
  single robot  5000-5511   (compare, paired, regime)
  stress        6000-6127   (stress seeds; generator seeds are base + 1000 x seed)
  teams         7000-7095   (team_compare)
Tuning uses 100-131 and may never touch a fresh block. Everything below 5000 is dev.
"""
from __future__ import annotations

FRESH = {"single": (5000, 5512), "stress": (6000, 6128), "teams": (7000, 7096)}
TUNE = (100, 132)


class SeedGuardError(ValueError):
    pass


def _in(s, blk):
    return blk[0] <= s < blk[1]


def check(seeds, kind, fresh=False):
    """seeds: the run's seed numbers (the --seeds A:B range). kind: 'single', 'stress', 'teams' or 'tune'."""
    seeds = [int(s) for s in seeds]
    touched = [s for s in seeds if any(_in(s, b) for b in FRESH.values())]
    if kind == "tune":
        if touched or fresh:
            raise SeedGuardError(f"tuning may not use fresh seeds ({touched[:4]}...)")
        _clean_env()
        return
    if kind not in FRESH:
        raise SeedGuardError(f"unknown run kind {kind!r}")
    if not fresh:
        if touched:
            raise SeedGuardError(f"seeds {touched[:4]}... are in a fresh block; pass --fresh (method-tagged code only)")
        return
    _clean_env()
    out = [s for s in seeds if not _in(s, FRESH[kind])]
    if out:
        raise SeedGuardError(f"--fresh {kind} run has seeds outside {FRESH[kind][0]}-{FRESH[kind][1] - 1}: {out[:4]}...")


def _clean_env():
    """Fresh and tuning runs use the tagged world and robot model: every model switch must be unset (a stale shell on
    a rented box must not change what is measured)."""
    import os
    from ..belief.model import MODEL_VARS
    bad = [k for k in MODEL_VARS + ("LUMEN_TABS_CMD_ALT",) if k in os.environ]
    if bad:
        raise SeedGuardError(f"fresh and tuning runs use the tagged world and robot model: unset {bad}")
