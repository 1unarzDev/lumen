"""lumen.theory -- closed-form predictors (T0, T11, T12, H6 proxy) with self-contained MC checks.

Functions MVE-0 analysis should call:
  T12  t12_detect_confirm: fluid_optimum, load_ratio, route_coefficients, t12_best_team, finite_split_time,
       two_phase_optimum, h12_dollar_ratio, camera_fraction_vs_sigma, confirm_range, sigma_break,
       local_search_time
  T11  t11_occlusion: los_extinction, local_hiddenness_index, reach_occlusion_index, window_index,
       occlusion_index_mu, mu_from_occlusion_index, sweep_width, range_compression, h11_predicted_gain
  T0   t0_mechanisms: ESCAPES, gain_bound_cost, gain_bound_backscatter, combo_range, gain_bound_mobility
  H6   composition: composition_proxy
MC checks (not F0): t12_mc.check_grid, t11_mc.check_los_law / fit_alpha / check_index_mapping /
check_domination.
"""
