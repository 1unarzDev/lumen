"""lumen.phys.sonar vs real forward-looking-sonar frames (UATD, Tritech Gemini 720is / 1200ik; worker W4's check,
docs/knowledge/CHECK_sonar_uatd.md, results/real/sonar_uatd_cfar.csv, CA-CFAR window W_large, all regimes, 0-25 m).

1. The default detector's threshold-vs-P_fa curve (K body nu = 4 + the band's discrete-clutter tail) reproduces the
   measured CA-CFAR thresholds within 2 dB over P_fa 1e-3..1e-6; Rayleigh and K-only do not.
2. False-alarm clusters per m^2 at P_fa 1e-5 within a factor 2 of UATD, for UATD's mean resolution-cell area.
3. Cross-range sigma uses the measured echo width (xr_spread x spec beamwidth).
4. Effective image floor (floor_w = 1): the ball's (TS -19 dB) peak SBR vs range and its P_d vs range at P_fa 1e-5
   follow UATD (targets_summary / cfar 'pd' rows, ball, W_large). Tolerances are stated per test; the fit is to five
   bin medians, so it cannot match all of them (the data are flat at 3-5 m and fall faster than 40 log r beyond 5 m).
"""
from __future__ import annotations

import csv
import math
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.15")

import jax.numpy as jnp
import numpy as np
import pytest

import jax

from lumen.core.types import Lights, Medium, SensorPose, TargetPhys
from lumen.phys import sonar as S

CSV = os.path.join(os.path.dirname(__file__), "..", "..", "results", "real", "sonar_uatd_cfar.csv")
PFA = [1e-3, 1e-4, 1e-5, 1e-6]
# measured CA-CFAR alpha (dB over the training mean) at PFA, W_large (CHECK_sonar_uatd.md section 3)
ALPHA_UATD = {"720k": [10.6, 14.0, 17.5, 22.0], "1200k": [10.2, 14.6, 20.9, 26.6]}
# fa_clusters rows bracketing P_fa 1e-5 (pfa_px, clusters per 100 m^2), frame area (m^2), resolution cells per frame
CLUSTERS_UATD = {"720k": ([2.5e-5, 7e-6], [2.843681, 0.712249], 130.877532, 157396.285598),
                 "1200k": ([1.3e-5, 7e-6], [0.756177, 0.400467], 167.788149, 247409.145411)}
SPECS = {"720k": lambda **k: S.gemini_720is(**k), "1200k": lambda **k: S.oculus_m750d("hf", **k)}


def _db(x):
    return 10.0 * math.log10(float(x))


def _model_alpha(spec, p_fa):
    return _db(S.threshold_x(p_fa, spec.k_shape, spec.disc_q, spec.disc_db_dec))


def _csv_alpha(freq):
    if not os.path.exists(CSV):
        return None
    a, p = [], []
    for x in csv.DictReader(open(CSV)):
        if (x["kind"] == "pfa" and x["regime"] == "all" and x["window"] == "W_large" and x["freq"] == freq
                and x["r_lo"] == "0" and x["r_hi"] == "25" and float(x["rate"]) > 0):
            a.append(float(x["alpha_db"]))
            p.append(float(x["rate"]))
    return [float(np.interp(-math.log10(q), -np.log10(p), a)) for q in PFA]


@pytest.mark.parametrize("freq", list(ALPHA_UATD))
def test_threshold_vs_pfa_matches_uatd_cfar(freq):
    sp = SPECS[freq]()
    model = [_model_alpha(sp, q) for q in PFA]
    for meas in (ALPHA_UATD[freq], _csv_alpha(freq)):
        if meas is not None:
            assert np.max(np.abs(np.array(model) - np.array(meas))) < 2.0, (model, meas)
    # the old models miss by far more: Rayleigh by > 8 dB and K alone (no discretes) by > 4 dB at 1e-6
    ray = 10 * math.log10(-math.log(1e-6))
    k_only = _db(S.threshold_x(1e-6, sp.k_shape, 0.0))
    assert ALPHA_UATD[freq][3] - ray > 8.0 and ALPHA_UATD[freq][3] - k_only > 4.0
    # discrete-clutter sweep x0.3-3 moves the 1e-5 threshold by a few dB, not tens
    lo = _model_alpha(SPECS[freq](disc_scale=0.3), 1e-5)
    hi = _model_alpha(SPECS[freq](disc_scale=3.0), 1e-5)
    assert 1.0 < hi - model[2] < 4.0 and 1.0 < model[2] - lo < 4.0


@pytest.mark.parametrize("freq", list(CLUSTERS_UATD))
def test_false_cluster_density_matches_uatd(freq):
    pf, cl, area, cells = CLUSTERS_UATD[freq]
    k = math.log(cl[0] / cl[1]) / math.log(pf[0] / pf[1])
    meas = cl[1] * (1e-5 / pf[1]) ** k                      # per 100 m^2 at P_fa 1e-5 (log-log interpolation)
    a_cell = area / cells
    sp = SPECS[freq](p_fa=1e-5)
    r = a_cell / (float(sp.dr) * float(sp.hbw))            # range at which the model cell equals UATD's mean cell
    assert float(sp.r_min) < r < float(sp.r_max)
    f = lambda x: jnp.asarray(x, jnp.float32)
    med = Medium(c=jnp.full(3, 0.4), omega=jnp.full(3, 0.5), g=f(0.92), back_beta=f(0.0), back_g2=f(0.0),
                 c_nir=f(2.0), beta_pi_nir=f(0.0), c_lwir=f(1e3), alpha_ac=S.alpha_fg(float(sp.f_khz)),
                 ambient_lux=f(0.0), is_water=f(1.0))
    pose = SensorPose(jnp.array([0.0, 0.0, -2.0], jnp.float32), jnp.eye(3, dtype=jnp.float32))
    model = float(S.clutter_density(sp, pose, med, S.default_ctx(1.0), jnp.array([r]))[0]) * 100.0
    assert 0.5 < model / meas < 2.0, (model, meas)
    assert 0.35 < model < 1.4                               # "~0.7 per 100 m^2 at P_fa 1e-5"


def test_crossrange_sigma_uses_measured_echo_width():
    # UATD ball -6 dB width / spec beamwidth: 2.1-2.35 (720 kHz, 1.0 deg), 1.75-2.0 (1200 kHz, 0.6 deg, 4-8 m)
    assert 1.75 <= S.XR_SPREAD_DEFAULT <= 2.35
    for sp in (S.GEMINI, S.OCULUS_LF, S.OCULUS_HF, S.PING360, S.OMNISCAN_FS):
        assert float(sp.xr_spread) == pytest.approx(S.XR_SPREAD_DEFAULT)
        assert float(sp.k_shape) == pytest.approx(4.0) and float(sp.disc_q) > 0.0


# ball (TS -19 dB), UATD: median range, median peak SBR (dB), P_d at P_fa 1e-5 with Clopper-Pearson CI, n
BALL_UATD = {"720k": dict(r=[2.76, 3.57, 4.21, 5.25, 6.70], sbr=[28.87, 27.25, 31.05, 26.82, 19.07],
                          pd=[0.750, 0.922, 0.984, 0.993, 0.417], n=[12, 463, 451, 134, 12]),
             "1200k": dict(r=[2.81, 3.70, 4.20, 5.28, 6.34], sbr=[32.01, 30.10, 32.01, 25.54, 17.79],
                           pd=[0.945, 0.894, 0.910, 0.694, 0.140], n=[494, 688, 981, 170, 57])}
_L = Lights(jnp.zeros((1, 3)), jnp.array([[1.0, 0, 0]]), jnp.zeros(1), jnp.zeros(1), jnp.ones(1),
            jnp.zeros(1, jnp.int32), jnp.zeros(1))
_CAP = jax.jit(S.capability)


def _ball_caps(sp, ranges, ts=-19.0):
    f = lambda x: jnp.asarray(x, jnp.float32)
    fresh = Medium(c=jnp.full(3, 0.4), omega=jnp.full(3, 0.5), g=f(0.92), back_beta=f(0.0), back_g2=f(0.0),
                   c_nir=f(2.0), beta_pi_nir=f(0.0), c_lwir=f(1e3),
                   alpha_ac=S.alpha_fg(float(sp.f_khz), T=15.0, S=0.0), ambient_lux=f(0.0), is_water=f(1.0))
    tgt = TargetPhys(f(0.45), f(0.45), jnp.full(3, 0.5), f(0.3), f(0.0), f(ts), f(0.0), jnp.asarray(0),
                     jnp.asarray(0), jnp.asarray(0))
    pose = SensorPose(jnp.array([0.0, 0.0, -2.0], jnp.float32), jnp.eye(3, dtype=jnp.float32))
    return [_CAP(sp, pose, _L, jnp.zeros(1), jnp.array([r, 0.0, -2.0], jnp.float32), tgt, fresh,
                 ctx=S.default_ctx(1.0)) for r in ranges]


SPECS_25 = {"720k": lambda **k: S.gemini_720is(range_m=25.0, **k), "1200k": lambda **k: S.oculus_m750d("hf", **k)}


@pytest.mark.parametrize("freq", list(BALL_UATD))
def test_floor_ball_sbr_vs_range(freq):
    """Every bin within 3.5 dB and RMS < 2.5 dB (five medians, two parameters: floor level and self-clutter cap)."""
    u = BALL_UATD[freq]
    model = np.array([_db(c.snr) for c in _ball_caps(SPECS_25[freq](), u["r"])])
    err = model - np.array(u["sbr"])
    assert np.max(np.abs(err)) < 3.5 and math.sqrt(np.mean(err ** 2)) < 2.5, (model, u["sbr"])


@pytest.mark.parametrize("freq", list(BALL_UATD))
def test_floor_ball_pd_vs_range(freq):
    """P_d at P_fa 1e-5 (detector of CHECK_sonar_uatd.md section 3; the < 3 m bin is CFAR self-masking, ignored):
    3-6 m bins within 0.2 of UATD; 6-8 m (n = 12 / 57) within 0.3, and well below the 4-5 m value as in the data."""
    u = BALL_UATD[freq]
    pd = np.array([float(c.p_det) for c in _ball_caps(SPECS_25[freq](p_fa=1e-5), u["r"])])
    assert np.all(np.abs(pd[1:4] - np.array(u["pd"][1:4])) < 0.2), (pd, u["pd"])
    assert abs(pd[4] - u["pd"][4]) < 0.3 and pd[2] - pd[4] > 0.2, (pd, u["pd"])
    # the thermal end (floor_w = 0) cannot reproduce the fall: P_d ~ 1 throughout
    pd0 = [float(c.p_det) for c in _ball_caps(SPECS_25[freq](p_fa=1e-5, floor_w=0.0), u["r"])]
    assert min(pd0) > 0.99


def test_floor_w_sweep_endpoints_and_monotone():
    sp = S.gemini_720is(range_m=25.0)
    snr = {w: _db(_ball_caps(sp._replace(floor_w=jnp.asarray(w, jnp.float32)), [10.0])[0].snr)
           for w in (0.0, 0.5, 0.8, 1.0)}
    off = sp._replace(floor_rel_db=jnp.asarray(-400.0, jnp.float32), sl_db=jnp.asarray(-400.0, jnp.float32))
    assert snr[0.0] == pytest.approx(_db(_ball_caps(off, [10.0])[0].snr), abs=1e-3)      # w = 0: thermal exactly
    assert snr[0.0] > snr[0.5] + 1.0 > snr[0.8] + 2.0 > snr[1.0] + 3.0
    assert snr[0.0] - snr[1.0] > 50.0                                                     # the ~70 dB gap
