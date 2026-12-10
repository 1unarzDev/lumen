"""tools/final/analyze.py on synthetic outputs: pairing on (seed, stream), sign convention, worst-score imputation of a
missing row, failure counts, and no crash on the optional inputs (team, stress, ablation, regime, no traces)."""
import csv
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _w(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_analyze_synthetic(tmp_path):
    for arm, auc, gos in (("lumen", 0.30, 5.0), ("stack", 0.20, 6.0), ("still", 0.01, 9.0)):
        for k in (1000, 2000):
            rows = [dict(method=arm, domain="asv", seed=s, key_offset=k, auc=auc + 0.001 * s, auc_e=auc, HOTA=auc,
                         IDF1=auc, GOSPA=gos, gospa_ms=gos ** 2, energy_wh=10.0, map_cov=0.5, q_end=auc)
                    for s in range(6) if not (arm == "stack" and s == 5 and k == 2000)]      # one stack row missing
            _w(tmp_path / f"paper_asv_{arm}_k{k}_asv.csv", rows)
    _w(tmp_path / "team_t.csv", [dict(roster="r", mode=m, chan="c", seed=s, auc=a, auc_e=a, HOTA=a, IDF1=a, GOSPA=1.0,
                                      energy_wh=1.0, bits=8.0) for m, a in (("indep", 0.01), ("voi", 0.03))
                                 for s in range(4)])
    _w(tmp_path / "stress_paper_asv_6000-6004.csv", [dict(family="f", method=m, domain="asv", seed=s, auc=a, auc_e=a,
                                                          HOTA=a, GOSPA=1.0) for m, a in (("lumen", .2), ("stack", .1))
                                                     for s in range(4)])
    _w(tmp_path / "ablate_asv.csv", [dict(variant=v, method="lumen", seed=s, auc=a, auc_any=a, HOTA=a, IDF1=a, E=5.0,
                                          path=1.0, t=300, key_offset=1000)
                                     for v, a in (("cam+lamp+lidar", .2), ("cam+lamp", .05)) for s in range(4)])
    _w(tmp_path / "regime_asv_x_seeds.csv", [dict(method=m, domain="asv", cell=0, vis_m=50.0, ambient_lux=0.001, seed=s,
                                                  stream=0, auc=a, auc_e=a, IDF1=a, HOTA=a, energy_wh=1.0)
                                             for m, a in (("lumen", .2), ("hernandez", .1)) for s in range(4)])
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "final", "analyze.py"), str(tmp_path), "--dev",
                        "--boot", "500", "--jobs", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    A = json.load(open(tmp_path / "analysis.json"))
    st = A["paired"]["asv"]["stack"]
    assert st["auc"]["diff"] > 0 and st["GOSPA"]["diff"] > 0          # positive = lumen better on both
    assert st["auc"]["imputed_arm"] == 1 and st["auc"]["n_seeds"] == 6 and st["auc"]["wins"] == 6
    assert abs(st["GOSPA"]["diff"] - 1.0) < 1e-6 and st["energy_wh"]["diff"] == 0.0
    assert A["paired"]["asv"]["still"]["auc"]["diff"] > st["auc"]["diff"]
    assert A["failures"]["asv"]["stack"]["missing"] == 1
    assert "stack->lumen" in A["ladder"]["asv"]["steps"]
    assert A["team"]["r/c"]["voi"]["auc_vs_indep"] > 0
    assert A["stress"]["asv"]["f"]["stack"]["auc"]["diff"] > 0
    assert A["ablation"]["asv"]["lumen"]["cam+lamp"]["auc_vs_full"] < 0
    assert A["regime"]["asv"]["vis_m=50, ambient_lux=0.001"]["hernandez"]["auc"]["diff"] > 0
    assert "MISSING [asv] stack: 1 of 12" in r.stdout and "traces" in A["missing_inputs"]
    for f in ("tables.md", "fig_paired.csv", "fig_ladder.csv", "fig_regime.csv", "missing_rows.csv"):
        assert (tmp_path / f).exists()


def _run(path, *args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "tools", "final", "analyze.py"), str(path), *args,
                           "--boot", "200", "--jobs", "1"], capture_output=True, text=True)


def _compare_rows(arm, auc, k=1000, seeds=range(4)):
    return [dict(method=arm, domain="asv", seed=s, key_offset=k, auc=auc + 0.01 * s, auc_e=auc, HOTA=auc, IDF1=auc,
                 GOSPA=5.0, gospa_blind=4.0, energy_wh=10.0) for s in seeds]


def test_duplicates_are_an_error(tmp_path):
    _w(tmp_path / "a_asv.csv", _compare_rows("lumen", 0.3) + _compare_rows("stack", 0.2))
    _w(tmp_path / "b_asv.csv", _compare_rows("stack", 0.25))
    r = _run(tmp_path, "--dev")
    assert r.returncode == 2 and "duplicate" in r.stdout


def test_plan_only_with_dev(tmp_path):
    (tmp_path / "plan.json").write_text("{}")
    assert _run(tmp_path, "--plan", str(tmp_path / "plan.json")).returncode == 2
    assert _run(tmp_path, "--dev", "--plan", str(tmp_path / "plan.json")).returncode == 0


def test_zero_row_arm_is_flagged_failure_and_illustrative_episode(tmp_path):
    _w(tmp_path / "a_asv.csv", _compare_rows("lumen", 0.3) + _compare_rows("stack", 0.2))
    plan = {"single": {"asv": {"seeds": [0, 4], "streams": [1000]}}, "arms": ["lumen", "stack", "hernandez"]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    r = _run(tmp_path, "--dev", "--plan", str(tmp_path / "plan.json"))
    assert r.returncode == 0, r.stderr
    A = json.load(open(tmp_path / "analysis.json"))
    h = A["paired"]["asv"]["hernandez"]["auc"]
    assert h["not_run"] and h["imputed_arm"] == 4 and h["n_seeds"] == 4
    assert abs(h["diff"] - (0.315 - 0.20)) < 1e-6          # vs the worst auc any arm reached (stack seed 0)
    assert "FAILED ARM [asv] hernandez" in r.stdout and "NOT RUN" in open(tmp_path / "tables.md").read()
    il = A["illustrative"]["asv"]["stack"]
    assert il["seed"] in range(4) and il["csv"]["lumen"] == "a_asv.csv"
    assert "ILLUSTRATIVE [asv] lumen vs stack" in r.stdout
    assert A["paired"]["asv"]["stack"]["gospa_blind"]["diff"] == 0.0
