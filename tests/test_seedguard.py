import pytest

from lumen.run.seedguard import SeedGuardError, check


def test_dev_runs_never_touch_fresh_blocks():
    check(range(0, 32), "single")
    check(range(100, 132), "tune")
    for kind, seeds in (("single", range(4990, 5010)), ("stress", range(6000, 6002)), ("teams", range(7000, 7008))):
        with pytest.raises(SeedGuardError):
            check(seeds, kind)
    with pytest.raises(SeedGuardError):
        check(range(5000, 5032), "tune")


def test_fresh_runs_stay_in_their_block():
    check(range(5000, 5512), "single", fresh=True)
    check(range(6000, 6128), "stress", fresh=True)
    check(range(7000, 7096), "teams", fresh=True)
    for kind, seeds in (("single", range(5500, 5520)), ("single", range(0, 8)), ("teams", range(5000, 5008)),
                        ("stress", range(7000, 7001))):
        with pytest.raises(SeedGuardError):
            check(seeds, kind, fresh=True)
