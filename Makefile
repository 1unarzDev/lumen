PY ?= .venv/bin/python

.PHONY: dashboard test

dashboard:
	$(PY) results/make_dashboard.py

test:
	JAX_PLATFORMS=cpu $(PY) -m pytest -q tests/phys tests/test_belief.py tests/test_metrics.py tests/test_world.py tests/test_world_items.py tests/test_nav.py tests/test_arrangement.py tests/test_altitude.py tests/test_scheduler.py tests/test_mapq.py tests/test_suite_ablation.py tests/test_team.py tests/test_sens_bias.py
