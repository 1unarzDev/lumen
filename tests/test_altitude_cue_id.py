import jax.numpy as jnp

from lumen.belief import model as M
from lumen.plan import tables as TB
from lumen.platform import robot as R
from lumen.run import suites
from lumen.run.episode import EpisodeCfg


def _scores(c, alts):
    suite, robot = suites.real_suite("rov"), suites.real_robot("rov")
    rs = R.init_state(robot.hull, jnp.array([40.0, 40.0, -8.0]))
    med = M.MediumEst(jnp.float32(c), jnp.float32(1e-5), jnp.float32(1e-4))
    tabs = [TB.build_suite(suite, robot, rs, med, 1.0, False, a) for a in alts]
    return ([float(TB.coverage_score(t)) for t in tabs], [float(TB.coverage_score(t, cue_id=True)) for t in tabs])


def test_cue_id_flies_low_in_harbour_water():
    """Harbour water (c 2.19 /m, moonless): detection-area coverage (alt_mode 0) prefers the sonar's 1.75 m, where the
    camera cannot identify a seabed contact; cue-to-identify coverage (alt_mode 2) prefers 1.0 m (stress 2026-12-07)."""
    old, new = _scores(2.19, (1.0, 1.75))
    assert old[1] > old[0]
    assert new[0] > new[1]


def test_cue_id_keeps_the_old_choice_in_clear_water():
    """Coastal water (c 0.4 /m): the camera identifies at both altitudes, so the cue weight is ~equal and both scores
    keep the sonar's 1.75 m."""
    old, new = _scores(0.4, (1.0, 1.75))
    assert old[1] > old[0]
    assert new[1] > new[0]


def test_alt_mode_default_is_off():
    assert EpisodeCfg().alt_mode == 0
