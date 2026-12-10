"""Final-evaluation runners (L4 ablate, L5 regime, L6 lumen_lightoff): output and seed guards, key streams, and the
light-off arm (lumen's tuned knobs, lamps at level 0 for the whole mission)."""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

from lumen.run import ablate as AB
from lumen.run import compare as CP
from lumen.run import regime as RG
from lumen.run.seedguard import SeedGuardError


def test_ablate_refuses_existing_output(tmp_path):
    p = tmp_path / "ablate_asv_x.csv"
    p.write_text("variant,method,seed\n")
    with pytest.raises(SystemExit):
        AB.out_path("asv", out=str(p))
    with pytest.raises(SystemExit):           # analyze.py reads ablate_<domain>*.csv only
        AB.out_path("asv", out=str(tmp_path / "abl.csv"))
    with pytest.raises(SystemExit):
        AB.main(["--domain", "asv", "--seeds", "0:2", "--untuned", "--out", str(p)])
    assert AB.out_path("asv", out=str(tmp_path / "ablate_asv_new.csv")).endswith("ablate_asv_new.csv")


def test_ablate_fresh_guards(tmp_path):
    out = str(tmp_path / "ablate_asv_f.csv")
    with pytest.raises(SeedGuardError):       # dev seeds under --fresh
        AB.main(["--domain", "asv", "--seeds", "0:4", "--fresh", "--tuned_tag", "mt1", "--out", out])
    with pytest.raises(SeedGuardError):       # fresh seeds without --fresh
        AB.main(["--domain", "asv", "--seeds", "5300:5302", "--untuned", "--out", out])
    with pytest.raises(SystemExit):           # --fresh without --tuned_tag
        AB.main(["--domain", "asv", "--seeds", "5300:5302", "--fresh", "--out", out])
    assert not os.path.exists(out)


def test_ablate_plan_variants():
    assert AB.PLAN_VARIANTS["asv"][0] == "cam+lamp+lidar" and AB.PLAN_VARIANTS["rov"][0] == "cam+lamps+sonar"
    assert all(v in AB.VARIANTS[d] for d in ("asv", "rov") for v in AB.PLAN_VARIANTS[d])
    assert len(AB.PLAN_VARIANTS["asv"]) == 5 and len(AB.PLAN_VARIANTS["rov"]) == 2
    assert AB.T_DEFAULT == {"asv": 300.0, "rov": 1200.0}


def test_regime_key_streams():
    assert [RG.stream_offset(s) for s in (0, 1)] == [1000, 2000]


def test_lightoff_takes_lumen_knobs_and_lamp_off():
    tk = {"lumen": {"speed": 0.7, "temp": 0.5}, "hernandez": {"fixed_level": 3}}
    assert CP.knobs_for(tk, "lumen_lightoff") == {"speed": 0.7, "temp": 0.5, "fixed_level": 0}
    assert CP.knobs_for(tk, "lumen") == {"speed": 0.7, "temp": 0.5}
    assert CP.episode_cfg("lumen_lightoff", "rov", 60.0).alt_auto == CP.episode_cfg("lumen", "rov", 60.0).alt_auto


def test_lightoff_episode_zero_lamp():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from lumen.belief.pmb import BeliefCfg
    from lumen.run import suites
    from lumen.run.runner import make_runner
    from lumen.world import gen
    domain, t_max = "asv", 12.0
    cfg, suite, robot, bc = gen.ASV_CFG, suites.real_suite(domain), suites.real_robot(domain), BeliefCfg()
    knobs = CP.knobs_for({}, "lumen_lightoff")
    pol, params, pinit = CP.method("lumen_lightoff", domain, suite, bc, cfg, robot, t_max)
    params = CP.apply_knobs(params, knobs)
    assert params.fixed_level == 0
    f = make_runner(cfg, bc, CP.episode_cfg("lumen_lightoff", domain, t_max, knobs), suite, pol, params, pinit)
    w = gen.make_world(cfg, 0, t_max=t_max)
    _, _, trs = f(gen.stack([w]), robot, jax.vmap(jax.random.PRNGKey)(jnp.asarray([1000])))
    tr = jax.tree.map(lambda a: np.asarray(a)[0], trs)
    assert np.all(np.isfinite(tr.energy)) and np.all(tr.lamp == 0.0)
