"""Stress families (lumen/run/stress.py): each builds from overrides only, is deterministic per seed, and its stressed
values sit inside the cited SOURCES/REALITY ranges."""
import numpy as np
import pytest

from lumen.run import stress as ST
from lumen.world import gen

ALL = [f for d in ("asv", "rov") for f in ST.FAMILIES[d].values()]
SEEDS = (0, 1)


def _eq(a, b):
    import jax
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def test_counts_and_names():
    for d in ("asv", "rov"):
        fams = ST.FAMILIES[d]
        assert 6 <= len(fams) <= 10
        assert all(f.domain == d and f.name.startswith(d + "_") and f.attack for f in fams.values())
        assert all(f.ranges for f in fams.values()), "every family cites its ranges"


@pytest.mark.parametrize("fam", ALL, ids=lambda f: f.name)
def test_builds_deterministic_in_range(fam):
    cfg = fam.cfg()
    worlds = []
    for s in SEEDS:
        w1 = fam(cfg, s)
        w2 = fam(cfg, s)
        assert _eq(w1, w2), "same seed, same world"
        assert fam.gen_seed(s) >= 10_000_000, "generator seeds are outside the dev range"
        worlds.append(w1)
        _check_ranges(fam, cfg, w1)
        if fam.cond is not None:
            assert fam.cond(w1)
    assert not _eq(worlds[0], worlds[1]), "different seeds, different worlds"


def _check_ranges(fam, cfg, w):
    sm = ST.summary(w)
    med = w.medium
    for k, (lo, hi, src) in fam.ranges.items():
        assert isinstance(src, str) and src
        if k == "vis_m":
            v = np.asarray(med.vis_m)
            assert lo - 1e-3 <= v.min() and v.max() <= hi + 1e-3, (k, v.min(), v.max())
        elif k == "ambient_lux":
            assert lo * (1 - 1e-5) <= float(med.ambient_lux) <= hi * (1 + 1e-5)
        elif k == "sea_state":
            assert lo <= float(med.sea_state) <= hi
        elif k == "rain_mm_h":
            assert lo <= float(med.rain_mm_h) <= hi
        elif k == "c530":
            c = np.asarray(med.c530)
            assert np.isclose(c.min(), lo, rtol=1e-3), c.min()          # base water (plumes only add)
            assert c.max() <= max(hi, ST.C_HARBOUR) * ST.C_TOL, c.max()  # plumes stay inside the sourced band
        elif k == "sens":
            s = np.asarray(w.sens)
            assert np.allclose(s, lo)
            assert np.all(s >= np.asarray(gen.SENS_LO) - 1e-6) and np.all(s <= np.asarray(gen.SENS_HI) + 1e-6)
        elif k == "med_bias":
            assert lo - 1e-6 <= float(w.med_bias) <= hi + 1e-6
            assert abs(np.log(float(w.med_bias))) <= 0.5 + 1e-6      # within 1 sigma at the SWEPT max sigma 0.5
        elif k == "battery_wh":
            assert lo <= fam.robot_kw["battery_wh"] <= hi
        elif k == "bias_deg":
            for v in list(fam.robot_kw.get("cam_bias_deg", ())) + list(fam.robot_kw.get("lidar_bias_deg", ())):
                assert lo <= v <= hi
        elif k == "extent_m":
            assert lo <= cfg.nx * cfg.h <= hi
        elif k in ("n_tgt", "n_late", "current", "wind", "max_speed"):
            assert lo <= sm[k] <= hi, (k, sm[k])
        else:
            raise AssertionError(f"unchecked range key {k}")


def test_overrides_reach_the_world():
    f = ST.FAMILIES["asv"]["asv_fog_dark"]
    w = f(f.cfg(), 0)
    assert float(np.asarray(w.medium.vis_m).max()) == ST.VIS_DENSE_FOG
    assert np.isclose(float(w.medium.ambient_lux), ST.LUX_OVERCAST_MOONLESS, rtol=1e-5)
    f = ST.FAMILIES["rov"]["rov_medcal_low"]
    w = f(f.cfg(), 0)
    assert np.isclose(float(w.med_bias), np.exp(-0.5))
    # the robot overrides build a robot whose mounts carry the bias (truth only; the robot plans without it)
    from lumen.run import suites
    f = ST.FAMILIES["asv"]["asv_misalign"]
    r = suites.real_robot("asv", **f.robot_kw)
    assert np.isclose(np.degrees(float(r.cam.bias[0])), ST.MISALIGN_DEG, atol=1e-4)
    f = ST.FAMILIES["asv"]["asv_dark_far"]
    assert f.cfg().nx == ST.ASV_FAR_N


def test_unfiltered_families_do_not_move_other_draws():
    """Overrides replace one draw without shifting the generator's RNG stream: same targets as the plain world."""
    f = ST.FAMILIES["asv"]["asv_fog_dark"]
    g = f.gen_seed(0)
    w0 = gen.make_world(f.cfg(), g)
    w1 = f(f.cfg(), 0)
    assert np.array_equal(np.asarray(w0.targets.pos), np.asarray(w1.targets.pos))
    assert np.array_equal(np.asarray(w0.medium.current), np.asarray(w1.medium.current))
