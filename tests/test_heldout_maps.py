"""OP-50 / D0115 held-out map families (lumen.world.water_heldout, lumen.world.air_extra): determinism, size levels,
contacts in free space, registry wiring, code-path independence and the provenance proof. Generation only: no
episodes; the O(cells^2) LOS index is built only for one 24 m map."""

import ast
import json
import os

import numpy as np
import pytest

from lumen.world.air_extra import AIR_EXTRA_FAMILIES, AIR_EXTRA_LEVELS, make_air_extra_scene
from lumen.world.scene import Scene
from lumen.world.water_heldout import WATER_HELDOUT_FAMILIES, WATER_HELDOUT_LEVELS, make_water_scene

SEED = 20000
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _water(gen, seed, **kw):
    kw.setdefault("index", False)
    return make_water_scene(gen, seed, **kw)


def _air(gen, seed, **kw):
    kw.setdefault("index", False)
    return make_air_extra_scene(gen, seed, **kw)


def _same(a, b):
    for k in ("occ", "prior", "targets", "clutter", "start", "transmission", "region"):
        if not np.array_equal(getattr(a, k), getattr(b, k)):
            return False
    return True


# ------------------------------------------------------------------------------------------------ determinism
@pytest.mark.parametrize("gen", WATER_HELDOUT_FAMILIES)
def test_water_deterministic(gen):
    a, b = _water(gen, SEED, level="L2"), _water(gen, SEED, level="L2")
    c = _water(gen, SEED + 1, level="L2")
    assert isinstance(a, Scene) and _same(a, b) and a.clutter_kind == b.clutter_kind
    assert not np.array_equal(a.occ, c.occ)


@pytest.mark.parametrize("gen", AIR_EXTRA_FAMILIES)
def test_air_deterministic(gen):
    lv = AIR_EXTRA_LEVELS[gen][2][0]
    a, b = _air(gen, SEED, level=lv), _air(gen, SEED, level=lv)
    c = _air(gen, SEED + 1, level=lv)
    assert isinstance(a, Scene) and _same(a, b) and np.array_equal(a.clutter_warm, b.clutter_warm)
    assert np.array_equal(a.canopy_tau, b.canopy_tau)
    assert not np.array_equal(a.occ, c.occ)


def test_index_deterministic_small():
    a = make_water_scene("canyon_wall", SEED, size_m=24.0, level="L3")
    b = make_water_scene("canyon_wall", SEED, size_m=24.0, level="L3")
    assert np.isfinite(a.occlusion_index) and a.occlusion_index == b.occlusion_index
    assert 0.0 <= a.occlusion_index <= 1.0


# ------------------------------------------------------------------------------------------------ size levels
@pytest.mark.parametrize("gen", WATER_HELDOUT_FAMILIES)
def test_water_levels_and_sizes(gen):
    levels = list(WATER_HELDOUT_LEVELS[gen])
    assert levels == ["L0", "L1", "L2", "L3", "L4"]
    occ_frac = []
    for L in levels:
        fr = []
        for s in (SEED, SEED + 1, SEED + 2):
            sc = _water(gen, s, level=L)
            assert sc.occ.shape == (40, 40) and sc.h == 1.0
            assert sc.kept_frac > 0.8, (gen, L, s, sc.kept_frac)
            assert (~sc.occ).mean() > 0.2, (gen, L, s)
            fr.append(sc.occ.mean())
        occ_frac.append(np.mean(fr))
    print(gen, "occ_frac by level", np.round(occ_frac, 3))
    assert all(np.diff(occ_frac) > 0), (gen, occ_frac)          # L0 -> L4 is low -> high occlusion
    s80 = _water(gen, SEED, size_m=80.0, level="L2")
    s05 = _water(gen, SEED, size_m=40.0, h=0.5, level="L2")
    assert s80.occ.shape == (80, 80) and s80.kept_frac > 0.8
    assert s05.occ.shape == (80, 80) and s05.h == 0.5 and s05.kept_frac > 0.8


@pytest.mark.parametrize("gen", AIR_EXTRA_FAMILIES)
def test_air_levels_and_sizes(gen):
    vals = []
    for name, _ in AIR_EXTRA_LEVELS[gen]:
        v = []
        for s in (SEED, SEED + 1):
            sc = _air(gen, s, level=name)
            assert sc.occ.shape == (100, 100) and sc.h == 2.0 and sc.domain == "drone"
            assert sc.kept_frac > 0.8, (gen, name, s, sc.kept_frac)
            assert "fog" in sc.recommended_bands
            v.append(1.0 - sc.transmission.mean())             # binary + partial (crown) occlusion
        vals.append(np.mean(v))
    print(gen, "1 - mean transmission by level", np.round(vals, 3))
    assert all(np.diff(vals) > 0), (gen, vals)
    s80 = _air(gen, SEED, size_m=80.0, level=AIR_EXTRA_LEVELS[gen][2][0])
    assert s80.occ.shape == (40, 40) and s80.kept_frac > 0.6


def test_orchard_partial_canopy():
    bare = _air("orchard_rows", SEED, level="o00")
    full = _air("orchard_rows", SEED, level="o75")
    assert np.all(bare.canopy_tau == 1.0)
    t = full.transmission[~full.occ]
    assert (t < 0.9).mean() > 0.3 and np.all((full.transmission >= 0) & (full.transmission <= 1))


# ------------------------------------------------------------------------------------------------ contacts
def _contacts_ok(sc):
    occ = sc.occ
    for arr in (sc.targets, sc.clutter, sc.start):
        assert arr.ndim == 2 and arr.shape[1] == 2
        assert not occ[arr[:, 0], arr[:, 1]].any()
    assert len(sc.clutter) > 0 and len(sc.targets) == 2
    tset = {tuple(t) for t in sc.targets}
    assert not any(tuple(c) in tset for c in sc.clutter)
    assert len({tuple(c) for c in sc.clutter}) == len(sc.clutter)
    assert abs(sc.prior.sum() - 1) < 1e-12 and np.all(sc.prior[occ] == 0)
    assert np.all(sc.transmission[occ] == 0)
    d = np.hypot(*(sc.targets - sc.start[0]).T) * sc.h
    assert np.all(d >= 0.15 * sc.params["size_m"] - 1e-9)


@pytest.mark.parametrize("gen", WATER_HELDOUT_FAMILIES)
@pytest.mark.parametrize("level", ["L0", "L4"])
def test_water_contacts_in_free_space(gen, level):
    for s in (SEED, SEED + 7):
        sc = _water(gen, s, level=level)
        _contacts_ok(sc)
        assert len(sc.clutter_kind) == len(sc.clutter)


@pytest.mark.parametrize("gen", AIR_EXTRA_FAMILIES)
def test_air_contacts_in_free_space(gen):
    for name, _ in (AIR_EXTRA_LEVELS[gen][0], AIR_EXTRA_LEVELS[gen][-1]):
        sc = _air(gen, SEED, level=name)
        _contacts_ok(sc)
        assert sc.clutter_warm.shape == (len(sc.clutter),) and sc.clutter_warm.any()


# ------------------------------------------------------------------------------------------------ wiring
def test_registry_resolves_new_sources():
    from lumen.bench.registry import build_scene, split_family
    assert split_family("debris_slope") == ("water_heldout", "debris_slope")
    assert split_family("orchard_rows") == ("air_extra", "orchard_rows")
    sc = build_scene("water_heldout:debris_slope", SEED, size_m=24.0, h=1.0, level="L2", index=False)
    assert sc.family == "debris_slope" and sc.occ.shape == (24, 24)
    sc = build_scene("air_extra:container_yard", SEED, size_m=80.0, h=2.0, level="y75", index=False)
    assert sc.family == "container_yard" and sc.occ.shape == (40, 40)


def test_no_shared_generator_code():
    """New modules import only Scene / occlusion_index / Grid from the used families' modules."""
    allowed = {"scene": {"Scene", "occlusion_index"}, "grid": {"Grid"}, "heldout_common": None, "params": None}
    used = {"water_extra", "air", "air_panels", "air_smoke"}
    for f in ("water_heldout.py", "air_extra.py", "heldout_common.py"):
        tree = ast.parse(open(os.path.join(REPO, "lumen", "world", f)).read())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 1:
                mod = (node.module or "").split(".")[-1]
                names = {a.name for a in node.names}
                if node.module is None:
                    assert names <= {"heldout_common"}, (f, names)
                    continue
                assert mod not in used, (f, mod)
                assert mod in allowed, (f, mod)
                if allowed[mod] is not None:
                    assert names <= allowed[mod], (f, mod, names)
            if isinstance(node, ast.Import):
                assert not any("lumen" in a.name for a in node.names), f


def test_provenance_proof_clean():
    p = os.path.join(REPO, "docs", "v2", "S0", "new_maps_provenance.json")
    proof = json.load(open(p))
    assert proof["pass"] is True and proof["file_hits_outside_allowlist"] == {}
    assert not any(proof["history_hits"].values())
    assert set(proof["families"]["water"]) == set(WATER_HELDOUT_FAMILIES)
    assert set(proof["families"]["air"]) == set(AIR_EXTRA_FAMILIES)
    import hashlib
    h = hashlib.sha256()
    for rel in ("lumen/world/water_heldout.py", "lumen/world/air_extra.py", "lumen/world/heldout_common.py"):
        h.update(rel.encode() + b"\0" + open(os.path.join(REPO, rel), "rb").read())
    assert h.hexdigest() == proof["gen_sha256"], "generator source changed after the provenance proof: rerun it"
