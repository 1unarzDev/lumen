"""C1 F2 confined cross-check (lumen.f2.confined): wall extrusion, geometry set, variant guard, F0/F2 agreement."""
import math

import numpy as np
import pytest

from lumen.f2 import confined as C
from lumen.f2 import scene as S


def test_extrude_box_room():
    occ = np.ones((5, 6), bool)
    occ[1:4, 1:5] = False
    V, F = S.extrude_grid(occ, 0.5, 0.0, 2.0)
    assert V.shape == (24, 3) and F.shape == (12, 3)      # 4 merged walls + floor + ceiling
    assert V[:, 2].min() == 0.0 and V[:, 2].max() == 2.0


def test_geometries_deterministic_and_valid():
    from lumen.world.grid import Grid
    for k in C.KINDS:
        a, b = C.make_geometry(k, 3), C.make_geometry(k, 3)
        assert np.array_equal(a["occ"], b["occ"]) and a["cells"] == b["cells"]
        g = Grid(a["occ"], C.H)
        assert g.visible(a["cam"], a["tgt"])
        assert set(a["cells"]) == set(C.PLACEMENTS)
        assert not any(a["occ"][c] for c in a["cells"].values())


def test_plan_covers_20_to_30_geometries():
    p = C.make_plan(8, 0, 6)
    assert 20 <= len(p["cells"]) <= 30 and len(p["jobs"]) == 6
    assert p["meta"]["variant"] == "llvm_ad_mono"


def test_variant_is_llvm():
    mi = C._mi()
    assert mi.variant() == "llvm_ad_mono"


def test_no_silent_scalar_fallback(monkeypatch):
    monkeypatch.setattr(S, "_MI", None)
    monkeypatch.delenv("LUMEN_F2_ALLOW_SCALAR", raising=False)
    with pytest.raises(RuntimeError):
        S.mi_init(variant="no_such_variant")
    monkeypatch.setattr(S, "_MI", None)
    S.mi_init()                                            # restore llvm_ad_mono for later tests


def test_free_space_direct_matches_f0():
    occ = np.ones((21, 60), bool)
    occ[1:-1, 1:-1] = False
    geo = {"id": "free", "occ": occ, "cam": (10, 3), "tgt": (10, 35), "cells": {}, "z_ceil": 5.0}
    f0 = C.f0_signal(geo, "colo")
    q = C.render_target(geo, "colo", 2, film=16, spp=16, min_passes=2, max_passes=2)
    ratio = f0["n_sig"] / (363.0 * 1.5 * q["L"])          # k_cam(swarm) x sphere convention
    assert 0.9 < ratio < 1.1, ratio


def test_occluded_light_gives_zero_f0_and_bounce_f2():
    g = C.make_geometry("room", 0)
    blocked = [p for p in C.PLACEMENTS if not g["light_los"][p]]
    assert blocked
    p = blocked[0]
    assert C.f0_signal(g, p)["n_sig"] == 0.0
    on = C.render_target(g, p, 128, film=8, spp=16, min_passes=2, max_passes=2)
    off = C.render_target(g, p, 2, film=8, spp=16, min_passes=2, max_passes=2)
    assert on["L"] > 0.0 and off["L"] == pytest.approx(0.0, abs=1e-6)


def test_analyze_tau_identity():
    rows = []
    for gi in range(3):
        for k, p in enumerate(C.PLACEMENTS):
            v = float(10 * (k + 1) + gi)
            rows.append({"id": f"g{gi}", "kind": "bend", "placement": p, "rho_wall": 0.2, "r": 5.0,
                         "light": {"flux": 1000.0}, "f0": {"n_sig": 363.0 * 1.5 * v, "b": 0.0},
                         "f2": {"L": v, "rse": 0.01}, "f2_direct": {"L": v, "rse": 0.01}})
    res = C.analyze(rows)
    assert res["n_geometries"] == 3
    assert res["mean_tau_f2"] == pytest.approx(1.0) and res["pooled_tau_f2"] == pytest.approx(1.0)
