"""Lidar kernel (lumen.photometry.lidar): geometry, photon budget, gating, threshold, r50, point density, 905 nm optics."""
import inspect
import math

import numpy as np
import pytest
from scipy.optimize import brentq

from lumen.photometry import lidar as L

V = L.VLP16


def test_vlp16_spot_and_footprint_match_manual():
    dh, dv = L.footprint(1.0)
    assert dh == pytest.approx(15.4e-3) and dv == pytest.approx(11.0e-3)
    dh, dv = L.footprint(100.0)
    assert dh == pytest.approx(12.4e-3 + 0.300) and dv == pytest.approx(9.5e-3 + 0.150)
    assert V.wavelength_um == pytest.approx(0.903) and V.div_h_rad == 3.0e-3 and V.div_v_rad == 1.5e-3


def test_fill_fraction_round_beam_and_extended_target():
    import dataclasses
    rnd = dataclasses.replace(V, div_v_rad=V.div_h_rad, spot_v_1m_m=V.spot_h_1m_m)
    R = np.array([1.0, 10.0, 100.0, 300.0])
    d, _ = L.footprint(R, rnd)
    a = 0.3
    np.testing.assert_allclose(L.fill_fraction(R, a, rnd), np.minimum(1.0, a * a / (d * d)))
    np.testing.assert_allclose(L.fill_fraction(R, None), 1.0)
    assert L.fill_fraction(300.0, 0.05) < 1.0 <= L.fill_fraction(1.0, 0.6) + 1e-12


def test_target_return_inverse_square_and_two_way_beer_lambert():
    s10, s20 = L.target_return([10.0, 20.0], 0.5, 0.0)
    assert s10 / s20 == pytest.approx(4.0)
    a, R = 0.2, 12.0
    assert L.target_return(R, 0.5, a) / L.target_return(R, 0.5, 0.0) == pytest.approx(math.exp(-2 * a * R))
    assert L.target_return(5.0, 0.8, 0.1) / L.target_return(5.0, 0.1, 0.1) == pytest.approx(8.0)
    assert L.target_return(5.0, 0.5, 0.0, cos_theta=0.5) == pytest.approx(0.5 * L.target_return(5.0, 0.5, 0.0))


def test_gated_backscatter_closed_form_clear_path():
    beta, R, h = 0.01, 20.0, 0.5 * V.gate_m
    exact = beta * (1.0 / (R - h) - 1.0 / (R + h))
    assert L.gated_backscatter(R, 0.0, beta)[0] == pytest.approx(exact, rel=1e-3)
    assert V.gate_m == pytest.approx(2.998e8 * 6e-9)


def test_received_photons_is_sum_of_terms():
    R, rho, a, b, bg = 15.0, 0.3, 0.1, 0.02, 1e-4
    tot = L.received_photons(R, rho, a, b, n_bg=bg)
    assert tot == pytest.approx(L.target_return(R, rho, a) + L.gated_backscatter(R, a, b)[0] + bg)


@pytest.mark.parametrize("rho_cal", L.RHO_CAL_ENDS)
def test_threshold_calibration_reproduces_clear_range(rho_cal):
    nth = L.calibrate_threshold(rho_cal)
    assert L.r50(rho_cal, 0.0, nth) == pytest.approx(100.0, rel=1e-9)


def test_r50_matches_independent_root_solve():
    nth = L.calibrate_threshold(0.10)
    for rho, a in [(0.9, 0.326), (0.07, 0.196), (0.5, 0.05), (0.1, 0.79)]:
        budget = math.log(rho / 0.10) + 2 * math.log(100.0)
        ref = brentq(lambda r: 2 * a * r + 2 * math.log(r) - budget, 0.5, 400.0)
        assert L.r50(rho, a, nth) == pytest.approx(ref, rel=1e-7)


def test_r50_monotone_in_extinction_and_reflectivity():
    nth = L.calibrate_threshold(0.10)
    rs = [L.r50(0.5, a, nth) for a in (0.0, 0.05, 0.1, 0.3, 1.0)]
    assert all(x > y for x, y in zip(rs, rs[1:]))
    rs = [L.r50(p, 0.1, nth) for p in (0.05, 0.1, 0.5, 0.9)]
    assert all(x < y for x, y in zip(rs, rs[1:]))


def test_gate_criterion_blocks_only_when_backscatter_dominates():
    nth = L.calibrate_threshold(0.10)
    assert L.r50(0.5, 0.2, nth, beta_pi=1e-6) == pytest.approx(L.r50(0.5, 0.2, nth))
    assert L.r50(0.05, 0.2, nth, beta_pi=10.0) == 0.0
    R = 8.0
    m = L.detection_margin(R, 0.05, 0.2, 1e-30, beta_pi=10.0)[0]
    s, b = L.target_return(R, 0.05, 0.2), L.gated_backscatter(R, 0.2, 10.0)[0]
    assert m == pytest.approx(math.log(s / b))


def test_small_target_loses_range_through_fill():
    nth = L.calibrate_threshold(0.10)
    assert L.r50(0.5, 0.0, nth, a_m=0.02) < L.r50(0.5, 0.0, nth, a_m=None)


def test_point_density_formula_cap_and_confirm_threshold():
    R, a = 10.0, 0.6
    exp_ = (a / (R * V.dtheta_h_rad)) * min(a / (R * V.dtheta_v_rad), 16) * V.frame_hz
    assert L.point_density(R, a) == pytest.approx(exp_)
    assert L.point_density(0.1, a, frames=1) == pytest.approx((a / (0.1 * V.dtheta_h_rad)) * 16)
    assert V.n_conf == 50
    Rs = np.geomspace(1, 200, 200)
    c50, c20, c100 = (L.confirms(Rs, a, n_conf=n) for n in (50, 20, 100))
    assert c20.sum() >= c50.sum() >= c100.sum() and c50[0] and not c50[-1]
    assert L.confirms(Rs, a).tolist() == c50.tolist()


def test_darkness_independent_no_ambient_input():
    for f in (L.target_return, L.detection_margin, L.r50, L.calibrate_threshold, L.confirms):
        params = set(inspect.signature(f).parameters)
        assert not params & {"lux", "ambient", "ambient_lux", "illuminance", "light", "n_bg"}
    nth = L.calibrate_threshold(0.10)
    a = L.received_photons(10.0, 0.5, 0.1, n_bg=0.0)
    b = L.received_photons(10.0, 0.5, 0.1, n_bg=1.0)
    assert b - a == pytest.approx(1.0) and L.r50(0.5, 0.1, nth) > 0


def test_smoke_angstrom_scaling_reproduces_source_ratios():
    s = L.sigma_from_visibility(25.0)
    assert L.smoke_sigma_905(25.0, 1.0, lam_um=0.87) / s == pytest.approx(0.63, abs=0.005)
    assert L.smoke_sigma_905(25.0, 2.3, lam_um=0.87) / s == pytest.approx(0.35, abs=0.005)
    assert L.smoke_sigma_905(25.0, 1.0) < L.smoke_sigma_905(25.0, 1.0, lam_um=0.87)


def test_fog_mie_at_905_nir_close_to_visible_and_cloud_lidar_ratio():
    kappa, bs = L.fog_optics_905()
    assert 0.95 < kappa < 1.10                     # PLAN_HETERO: sigma_NIR ~ sigma_vis for fog
    assert 15.0 < 1.0 / bs < 30.0                  # liquid cloud lidar ratio 18.8 sr (O'Connor 2004); drone.yaml 19-24


def test_soot_mie_rayleigh_limit_and_bracket_ends():
    from lumen.photometry import mie
    r, w = L.lognormal_radii(0.003, 1.2)
    _, om, _, _, p = mie.poly_optics(r, w, 0.905, L.SOOT_ENDS["CC1990_k0.570"], theta_deg=[180.0])
    assert p[0] == pytest.approx(3.0 / (8.0 * math.pi), rel=0.02)   # Rayleigh p(180) = 3/(8 pi)
    assert om < 0.05                                                 # tiny soot absorbs
    vals = {k: L.smoke_backscatter_ratio_905(m)[0] for k, m in L.SOOT_ENDS.items()}
    assert all(0 < v < 3.0 / (8.0 * math.pi) for v in vals.values())
    assert set(L.SOOT_ENDS) == {"CC1990_k0.570", "CC1990_k0.572", "Dalzell_0.8065um"}
    assert L.ANGSTROM_ENDS == (1.0, 2.3) and L.RHO_CAL_ENDS == (0.10, 0.80)


def test_log_domain_margin_matches_linear_and_survives_underflow():
    nth = L.calibrate_threshold(0.10)
    R = np.array([3.0, 9.0, 27.0])
    lin = np.minimum(np.log(L.target_return(R, 0.3, 0.2) / nth),
                     np.log(L.target_return(R, 0.3, 0.2) / L.gated_backscatter(R, 0.2, 0.05)))
    np.testing.assert_allclose(L.detection_margin(R, 0.3, 0.2, nth, beta_pi=0.05), lin, rtol=1e-9)
    m = L.detection_margin(400.0, 0.3, 2.0, nth, beta_pi=0.05)
    assert np.isfinite(m).all()


# ---------------------------------------------------------------- kernel_version="v2" (docs/next/LIDAR_KERNEL_V2.md)
def test_v2_gate_length_closed_form_is_c_tau_over_two():
    assert L.gate_length(V, "v2") == pytest.approx(2.998e8 * 6e-9 / 2.0)
    assert L.gate_length(V, "v1") == pytest.approx(V.gate_m)          # v1 pinned: c tau
    lo, hi = L.gate_bounds(20.0, V, "v2")
    assert hi[0] == 20.0 and hi[0] - lo[0] == pytest.approx(0.5 * 2.998e8 * 6e-9)   # window ends AT R, in front of it
    lo, hi = L.gate_bounds(0.3, V, "v2")
    assert lo[0] == L.R_NEAR_CLIP and hi[0] == 0.3
    with pytest.raises(ValueError):
        L.gate_length(V, "v3")


def test_v2_gated_backscatter_closed_form_window_in_front_of_target():
    beta, R, h = 0.01, 20.0, L.gate_length(V, "v2")
    exact = beta * (1.0 / (R - h) - 1.0 / R)
    assert L.gated_backscatter(R, 0.0, beta, kernel_version="v2")[0] == pytest.approx(exact, rel=1e-8)
    a = 0.3        # with extinction: beta int_{R-h}^{R} e^{-2 a r} / r^2 dr, independent quadrature
    from scipy.integrate import quad
    ref = beta * quad(lambda r: math.exp(-2 * a * r) / r ** 2, R - h, R)[0]
    assert L.gated_backscatter(R, a, beta, kernel_version="v2")[0] == pytest.approx(ref, rel=1e-8)
    assert L.gated_backscatter(R, 0.0, beta)[0] > L.gated_backscatter(R, 0.0, beta, kernel_version="v2")[0]
    tot = L.received_photons(R, 0.3, a, beta, kernel_version="v2")
    assert tot == pytest.approx(L.target_return(R, 0.3, a) + ref, rel=1e-9)


def test_v2_medium_peak_is_where_window_fills_post_and_pre_blanking():
    beta, a, h = 0.05, 0.2, L.gate_length(V, "v2")
    from scipy.integrate import quad
    M = lambda x: beta * quad(lambda r: math.exp(-2 * a * r) / r ** 2, max(x - h, L.R_NEAR_CLIP), x)[0]
    # O = 1, post-selection blanking (spec default): M rises until the window fills at clip + h, then falls
    assert V.blanking == "post" and V.r_blank_m == 1.0
    ref = M(L.R_NEAR_CLIP + h)
    assert math.exp(L.ln_medium_peak_v2(30.0, a, beta)[0]) == pytest.approx(ref, rel=1e-4)
    assert max(M(x) for x in np.linspace(0.06, 29.9, 300)) <= ref * (1 + 1e-9)
    # pre-selection option: the receiver arms at r_blank = 1 m, past the peak -> first armed sample is the return
    pre = L.LidarSpec(**{**V.__dict__, "blanking": "pre"})
    assert math.exp(L.ln_medium_peak_v2(30.0, a, beta, pre)[0]) == pytest.approx(M(1.0), rel=1e-6)
    assert L.ln_medium_peak_v2(0.9, a, beta, pre)[0] == -np.inf
    # a target still on the rising flank (R < clip + h) has no separate medium return before it
    assert L.ln_medium_peak_v2(0.5, a, beta)[0] == -np.inf
    # threshold: maxima below n_th do not count
    assert L.ln_medium_peak_v2(30.0, a, beta, n_th=2 * ref)[0] == -np.inf
    with pytest.raises(ValueError):
        L.ln_medium_peak_v2(30.0, a, beta, L.LidarSpec(**{**V.__dict__, "blanking": "mid"}))


def _biaxial(b, fov, **kw):
    return L.LidarSpec(**{**V.__dict__, "overlap_b_m": b, "overlap_fov_h_rad": fov, **kw})


def test_v2_biaxial_overlap_geometry_closed_forms():
    d = V.d0_h
    assert L.overlap([0.5, 50.0], V) == pytest.approx([1.0, 1.0])            # no baseline: O = 1 (v1-inherited)
    # adjacent equal apertures (b = d): onset at r = 0, full overlap at r_full = 2 d / (fov - div)
    sp = _biaxial(d, 0.0349)
    r_full = 2 * d / (0.0349 - V.div_h_rad)
    assert float(L.overlap(r_full * 1.001, sp)) == pytest.approx(1.0)
    assert float(L.overlap(r_full * 0.9, sp)) < 1.0
    r = 0.3        # partial: overlap length (w_t + w_r)/2 - b over w_t
    wt, wr = d + V.div_h_rad * r, d + 0.0349 * r
    assert float(L.overlap(r, sp)) == pytest.approx(((wt + wr) / 2 - d) / wt)
    # equal angles (fov = div), b > d: O = 1 - b / w_t for w_t > b, zero before
    sp = _biaxial(0.03, V.div_h_rad)
    for r in (2.0, 10.0, 100.0):
        wt = d + V.div_h_rad * r
        assert float(L.overlap(r, sp)) == pytest.approx(max(0.0, 1 - 0.03 / wt))
    assert np.all(np.diff(L.overlap(np.geomspace(0.05, 400, 200), sp)) >= -1e-15)


def test_v2_overlap_enters_target_medium_and_calibration():
    sp = _biaxial(0.03, V.div_h_rad)
    from scipy.integrate import quad
    beta, a, R, h = 0.01, 0.1, 12.0, L.gate_length(V, "v2")
    ref = beta * quad(lambda r: float(L.overlap(r, sp)[()]) * math.exp(-2 * a * r) / r ** 2, R - h, R)[0]
    assert L.gated_backscatter(R, a, beta, sp, kernel_version="v2")[0] == pytest.approx(ref, rel=1e-6)
    nth = L.calibrate_threshold(0.3, spec=sp, kernel_version="v2")
    assert nth == pytest.approx(L.calibrate_threshold(0.3) * L.overlap(100.0, sp))
    assert L.calibrate_threshold(0.3) == pytest.approx(0.3 / math.pi / 1e4)            # v1 unchanged
    assert L.r50(0.3, 0.0, nth, spec=sp, kernel_version="v2") == pytest.approx(100.0, rel=1e-6)
    m = L.detection_margin(5.0, 0.3, 0.0, nth, spec=sp, kernel_version="v2")[0]      # before onset (w_t < b): never seen
    assert m == -np.inf


def _wave(r, segments):
    p = np.zeros_like(r)
    for lo, hi, amp in segments:
        p[(r >= lo) & (r < hi)] += amp
    return p


def test_return_modes_on_synthetic_waveforms():
    r = np.round(np.arange(0.0, 60.0, 0.01), 6)
    h = L.gate_length(V, "v2")
    # strong near medium clutter at 3 m, weaker hard target at 20 m
    p = _wave(r, [(3.0, 3.0 + h, 5.0), (20.0, 20.0 + h, 2.0)])
    rets = L.returns_from_waveform(r, p, n_th=1.0)
    assert [x[0] for x in rets] == pytest.approx([3.0, 20.0])
    assert L.select_returns(rets, "strongest") == pytest.approx([3.0])
    assert L.select_returns(rets, "last") == pytest.approx([20.0])
    assert L.select_returns(rets, "dual") == pytest.approx([20.0, 3.0])
    # strongest is also last -> dual reports last + second strongest
    p = _wave(r, [(3.0, 3.0 + h, 2.0), (20.0, 20.0 + h, 5.0), (40.0, 40.0 + h, 1.5)])
    rets = L.returns_from_waveform(r, p, n_th=1.0)
    assert L.select_returns(rets, "strongest") == pytest.approx([20.0])
    assert L.select_returns(rets, "last") == pytest.approx([40.0])
    p = _wave(r, [(3.0, 3.0 + h, 2.0), (20.0, 20.0 + h, 5.0)])
    rets = L.returns_from_waveform(r, p, n_th=1.0)
    assert L.select_returns(rets, "dual") == pytest.approx([20.0, 3.0])
    # target on top of above-threshold medium is still its own return (step up = new peak)
    p = _wave(r, [(1.0, 30.0, 1.5), (20.0, 20.0 + h, 1.0)])
    assert [x[0] for x in L.returns_from_waveform(r, p, 1.0)] == pytest.approx([1.0, 20.0])
    # single return -> dual pair identical; sub-threshold -> nothing (distance 0)
    rets = L.returns_from_waveform(r, _wave(r, [(20.0, 20.0 + h, 5.0)]), 1.0)
    assert L.select_returns(rets, "dual") == pytest.approx([20.0, 20.0])
    assert L.returns_from_waveform(r, _wave(r, [(20.0, 20.0 + h, 0.5)]), 1.0) == []
    assert L.select_returns([], "strongest") == []
    # dual: returns closer than 1 m are not both recorded
    assert L.select_returns([(10.0, 5.0), (10.6, 2.0)], "dual") == pytest.approx([10.6, 10.6])
    assert V.return_mode == "strongest"


def test_minimum_range_blanking_waveform_and_kernel():
    r = np.round(np.arange(0.0, 30.0, 0.01), 6)
    p = _wave(r, [(0.2, 0.6, 9.0), (10.0, 10.9, 2.0)])
    rets = L.returns_from_waveform(r, p, 1.0, r_blank=V.r_blank_m)
    assert [x[0] for x in rets] == pytest.approx([10.0])                 # pre-selection arming: near clutter unseen
    rets_post = L.returns_from_waveform(r, p, 1.0)                       # post-selection (spec): strongest is at 0.2 m
    assert L.select_returns(rets_post, "strongest") == pytest.approx([0.2])   # ... and is then dropped (< 1 m): no point
    assert L.select_returns(rets_post, "last") == pytest.approx([10.0])
    rets = L.returns_from_waveform(r, _wave(r, [(0.5, 2.0, 3.0)]), 1.0, r_blank=V.r_blank_m)
    assert [x[0] for x in rets] == pytest.approx([V.r_blank_m])          # return straddling r_blank starts at arming
    nth = L.calibrate_threshold(0.10)
    m = L.detection_margin([0.5, 0.99, 1.01, 5.0], 0.5, 0.0, nth, kernel_version="v2")
    assert m[0] < 0 and m[1] < 0 and m[2] >= 0 and m[3] >= 0
    assert L.r50(0.5, 0.0, nth, kernel_version="v2") == pytest.approx(L.r50(0.5, 0.0, nth))
    assert L.select_returns([(3.0, 2.0), (9.0, 2.0)], "strongest") == pytest.approx([9.0])   # tie -> later return


def test_v2_detection_rule_strongest_vs_last():
    nth = L.calibrate_threshold(0.10)
    assert L.r50(0.10, 0.0, nth, kernel_version="v2") == pytest.approx(100.0, rel=1e-9)   # clear air: v2 == v1
    R, rho, a, b = np.array([5.0, 15.0]), 0.3, 0.2, 0.05
    ln_s = np.log(L.target_return(R, rho, a))
    ln_co = L.ln_gated_backscatter_v2(R, a, b)
    ln_at = np.logaddexp(ln_s, ln_co)
    ln_pk = L.ln_medium_peak_v2(R, a, b, n_th=nth)
    m_d = np.minimum(ln_s - math.log(nth), ln_s - ln_co)
    np.testing.assert_allclose(L.detection_margin(R, rho, a, nth, b, kernel_version="v2"),
                               np.minimum(m_d, ln_at - ln_pk), rtol=1e-12)
    for mode in ("last", "dual"):
        np.testing.assert_allclose(L.detection_margin(R, rho, a, nth, b, kernel_version="v2", return_mode=mode),
                                   m_d, rtol=1e-12)
    rs = L.r50(rho, a, nth, b, kernel_version="v2")
    assert rs <= L.r50(rho, a, nth, b, kernel_version="v2", return_mode="last")
    assert rs == L.r50(rho, a, nth, b, kernel_version="v2", return_mode="strongest")
    assert np.isfinite(L.detection_margin(400.0, 0.3, 2.0, nth, beta_pi=0.05, kernel_version="v2")).all()
    with pytest.raises(ValueError):
        L.detection_margin(5.0, rho, a, nth, b, kernel_version="v2", return_mode="first")


def test_v2_last_mode_contrast_defect_fixed():
    """Old v2 counted any target on top of above-threshold medium as detected in Last mode (margin ln((S+M_co)/N_th)).
    Now a target is a distinct return only if S >= N_th and S >= M_co (textbook step criterion, c = 1)."""
    nth = L.calibrate_threshold(0.8)
    a, b, R = 0.3, 0.3 / 18.0, 3.0          # dense medium, co-gated M_co well above threshold
    ln_co = L.ln_gated_backscatter_v2(R, a, b)[0]
    assert ln_co > math.log(nth)
    tiny = 1e-4
    assert L.detection_margin(R, tiny, a, nth, b, kernel_version="v2", return_mode="last")[0] < 0
    # closed form: contrast threshold rho* = pi R^2 e^{2aR} M_co
    rho_star = math.pi * R * R * math.exp(2 * a * R) * math.exp(ln_co)
    m_lo = L.detection_margin(R, 0.99 * rho_star, a, nth, b, kernel_version="v2", return_mode="last")[0]
    m_hi = L.detection_margin(R, 1.01 * rho_star, a, nth, b, kernel_version="v2", return_mode="last")[0]
    assert m_lo < 0 <= m_hi
    assert m_hi == pytest.approx(math.log(1.01), abs=1e-9)


def test_v2_strongest_post_blanking_near_clutter_wins_textbook():
    """Textbook: with O = 1 the medium peak sits at clip + c tau/2 < 1 m. Post-selection, a target weaker than that peak
    is lost although it beats its co-gate and the threshold; pre-selection arming at 1 m compares with M(1 m) instead."""
    nth = L.calibrate_threshold(0.8)
    a, b = 0.1, 0.1 / 20.0
    pre = L.LidarSpec(**{**V.__dict__, "blanking": "pre"})
    ln_pk_post = L.ln_medium_peak_v2(8.0, a, b, n_th=nth)[0]
    ln_pk_pre = L.ln_medium_peak_v2(8.0, a, b, pre, n_th=nth)[0]
    assert ln_pk_post > ln_pk_pre > math.log(nth)
    R = 8.0
    ln_co = L.ln_gated_backscatter_v2(R, a, b)[0]
    mid = 0.5 * (ln_pk_post + ln_pk_pre)        # target amplitude between the two peaks
    s = math.exp(mid) - math.exp(ln_co)
    rho = s * math.pi * R * R * math.exp(2 * a * R)
    assert L.detection_margin(R, rho, a, nth, b, kernel_version="v2", return_mode="strongest")[0] < 0
    assert L.detection_margin(R, rho, a, nth, b, spec=pre, kernel_version="v2", return_mode="strongest")[0] > 0
    assert L.detection_margin(R, rho, a, nth, b, kernel_version="v2", return_mode="last")[0] > 0
