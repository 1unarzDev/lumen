import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lumen.theory.t0_mechanisms import gain_bound_backscatter, combo_range, ESCAPES
from lumen.theory.composition import composition_proxy, LightCamParams
from lumen.theory.t12_detect_confirm import DCParams


def test_backscatter_bound_properties():
    assert abs(gain_bound_backscatter(0.0, 10, 0.05) - 1.0) < 1e-9        # no medium, no escape (K2/K13)
    g = [gain_bound_backscatter(s, 10, 0.05) for s in (0.1, 0.4, 1.0)]
    assert all(x > 1 for x in g) and g == sorted(g)
    assert combo_range(0.4, 10, 0.05) < combo_range(0.4, 10, 0.0)


def test_escape_list_complete():
    assert {e["id"] for e in ESCAPES} == {f"E{i}" for i in range(1, 10)}


def test_composition_clear_open_is_all_combination():
    dc = DCParams(A=200.0**2, K=40, lam_fa=0.002, r_C=10.0, c_S=4500, c_C=4500, c_SC=6000, B=60000)
    lc = LightCamParams(r_LC=10.0, r_pair=10.0, c_L=2500, c_Cam=4000, c_LC=4500)
    assert composition_proxy(dc, lc, r_S=10.0, mu=0.0)["class"] == "all-combination"


def test_composition_turbid_cheap_sonar_is_mixed():
    dc = DCParams(A=200.0**2, K=40, lam_fa=0.002, r_C=2.0, c_S=3000, c_C=4500, c_SC=5500, B=60000)
    lc = LightCamParams(r_LC=2.0, r_pair=2.6)
    assert composition_proxy(dc, lc, r_S=15.0, mu=0.0)["class"] == "mixed"
