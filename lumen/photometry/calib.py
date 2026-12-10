"""Calibration helpers: headlamp detection range and k_cam fitting (f0_spec §4 calibration test)."""
from __future__ import annotations

import math

import numpy as np

from .f0 import camera_params, camera_pd, make_lights, medium_vec_for, target_params


DEFAULT_INCIDENCE = "sphere"   # PHYS-F0: same default as Env(incidence=...); domain sim.incidence overrides


def domain_camera_inputs(domain, band, target_class, incidence=None):
    """(medium vec, camera param vec, target param vec) for a domain profile, band and target class.
    incidence: 'const' | 'sphere' | 'panel' (None = domain sim.incidence, else DEFAULT_INCIDENCE). For 'panel' the
    calibration target faces the camera (normal pi in the camera-at-origin, target-on-+x geometry)."""
    m = domain.medium(band)
    cam = domain.modality("camera")
    sim = domain.sim
    camp = camera_params(cam, sim.get("ambient_e", 0.0))
    inc = incidence or sim.get("incidence", DEFAULT_INCIDENCE)
    tgt = target_params(domain.albedo(target_class), domain.retro_gain(target_class),
                        math.radians(domain.retro_cone_deg()), domain.data["targets"]["size_m"],
                        sim.get("c_inc", 1.0), incidence=inc, normal=math.pi)
    return medium_vec_for(m), camp, tgt


def axial_pd(domain, band, target_class, r, beam_idx=None, power_frac=1.0, s0=None, n_quad=None):
    """P_d along the optical axis at ranges r for a co-located headlamp (light offset s0 perpendicular)."""
    med, camp, tgt = domain_camera_inputs(domain, band, target_class)
    light = domain.modality("light")
    s0 = light["s0_m"] if s0 is None else s0
    thetas = domain.beam_half_rad()
    th = thetas[beam_idx] if beam_idx is not None else thetas[0]
    L = make_lights(0.0, s0, 0.0, th, light["flux_lm_max"] * power_frac)
    r = np.atleast_1d(np.asarray(r, float))
    cells = np.stack([r, np.zeros_like(r)], 1)
    nq = n_quad or domain.sim.get("n_quad", 16)
    return camera_pd((0.0, 0.0), cells, L, med, camp, tgt, n_quad=nq, pd_floor=0.0).pd


def _r50_for_beam(domain, band, target_class, beam_idx, r_lo=0.2, r_hi=300.0):
    rs = np.geomspace(r_lo, r_hi, 600)
    pd = axial_pd(domain, band, target_class, rs, beam_idx)
    ok = np.nonzero(pd >= 0.5)[0]
    if ok.size == 0:
        return 0.0
    k = ok[-1]
    if k == len(rs) - 1:
        return float(rs[-1])
    a, b = rs[k], rs[k + 1]
    for _ in range(40):
        mid = 0.5 * (a + b)
        if axial_pd(domain, band, target_class, [mid], beam_idx)[0] >= 0.5:
            a = mid
        else:
            b = mid
    return float(0.5 * (a + b))


def headlamp_range(domain, band, target_class: str = "dark", return_beam: bool = False):
    """Largest range (m) at which P_d per glimpse = 0.5 for a co-located headlamp (offset s0) at full power,
    tuned over the domain's beam half-angle set; on-axis target, free space (no occluders)."""
    rs = [_r50_for_beam(domain, band, target_class, b) for b in range(len(domain.beam_half_rad()))]
    k = int(np.argmax(rs))
    return (rs[k], k) if return_beam else rs[k]


def fit_k_cam(domain, band, target_class, r_target, lo=1e-4, hi=1e4):
    """k_cam that puts headlamp_range(domain, band, target_class) at r_target (bisection in log k)."""
    cam0 = domain.modality("camera")["k_cam"]
    try:
        a, b = math.log(lo), math.log(hi)
        for _ in range(50):
            m = 0.5 * (a + b)
            domain.data["modalities"]["camera"]["k_cam"] = math.exp(m)
            if headlamp_range(domain, band, target_class) < r_target:
                a = m
            else:
                b = m
        return math.exp(0.5 * (a + b))
    finally:
        domain.data["modalities"]["camera"]["k_cam"] = cam0


def separated_range(domain, band, target_class: str = "dark", s: float = 3.0, power_frac: float = 1.0,
                    r_lo=0.2, r_hi=300.0):
    """r50 with the light on a separate carrier at lateral offset s (m) from the camera, re-aimed at the target
    (Jaffe's 'separated' configuration; tuned over the beam set). On-axis target, free space."""
    med, camp, tgt = domain_camera_inputs(domain, band, target_class)
    light = domain.modality("light")
    best = 0.0
    for th in domain.beam_half_rad():
        def pd_at(r):
            L = make_lights(0.0, s, math.atan2(-s, r), th, light["flux_lm_max"] * power_frac)
            return camera_pd((0.0, 0.0), np.array([[r, 0.0]]), L, med, camp, tgt, pd_floor=0.0).pd[0]
        rs = np.geomspace(r_lo, r_hi, 300)
        pds = np.array([pd_at(r) for r in rs])
        ok = np.nonzero(pds >= 0.5)[0]
        if ok.size == 0:
            continue
        k = ok[-1]
        if k == len(rs) - 1:
            best = max(best, float(rs[-1]))
            continue
        a, b = rs[k], rs[k + 1]
        for _ in range(30):
            mid = 0.5 * (a + b)
            if pd_at(mid) >= 0.5:
                a = mid
            else:
                b = mid
        best = max(best, 0.5 * (a + b))
    return best


def calib_log_error(domain, bands, target_class: str = "dark"):
    """Per-band log10(r50 / geometric centre of the YAML calib band)."""
    out = {}
    for b in bands:
        lo, hi = domain.calib_band(b)
        out[b] = math.log10(headlamp_range(domain, b, target_class) / math.sqrt(lo * hi))
    return out


def fit_contrast_th(domains_bands, grid=None):
    """Fit one global liminal contrast C_L (camera.contrast_th) for a medium family by least squares in
    log(r50 / calib-band centre) over the fit set [(domain_profile, [bands]), ...]. Grid search (1-D)."""
    grid = np.geomspace(0.01, 0.6, 61) if grid is None else np.asarray(grid)
    best = (np.inf, None)
    saved = [(d, d.data["modalities"]["camera"].get("contrast_th")) for d, _ in domains_bands]
    try:
        for c in grid:
            sse = 0.0
            for d, bands in domains_bands:
                d.data["modalities"]["camera"]["contrast_th"] = float(c)
                sse += sum(v * v for v in calib_log_error(d, bands).values())
            if sse < best[0]:
                best = (sse, float(c))
    finally:
        for d, v in saved:
            d.data["modalities"]["camera"]["contrast_th"] = v
    return best[1], best[0]


def parallel_offset_range(domain, band, target_class: str = "dark", s: float = 0.7, power_frac: float = 1.0,
                          r_lo=0.5, r_hi=300.0):
    """r50 with the light offset laterally by s (m) and aimed PARALLEL to the camera axis (vehicle-headlamp
    geometry, not re-aimed), tuned over the beam set. Used to compare with automotive fog anchors. Free space."""
    med, camp, tgt = domain_camera_inputs(domain, band, target_class)
    light = domain.modality("light")
    best = 0.0
    rs = np.geomspace(r_lo, r_hi, 300)
    cells = np.stack([rs, np.zeros_like(rs)], 1)
    for th in domain.beam_half_rad():
        L = make_lights(0.0, s, 0.0, th, light["flux_lm_max"] * power_frac)
        pd = camera_pd((0.0, 0.0), cells, L, med, camp, tgt, pd_floor=0.0).pd
        ok = np.nonzero(pd >= 0.5)[0]
        if ok.size:
            best = max(best, float(rs[ok[-1]]))
    return best


def thermal_range(domain, band, r_hi: float = 500.0, n: int = 20000):
    """Thermal (LWIR) r50 on axis with the env model: SNR = (dT/NETD) e^{-sigma_ir r} fill sqrt(min(max(N_px,1),
    N_cap)), P_d = TTPF(N_px; n50) * renormalised Phi. Uses camera-independent modality 'thermal' and the band's
    sigma_ir and the band's thermal contrast thermal.dT_K_by_band[band] (fallback thermal.dT_K), exactly as
    Env does (GEN-SENSORS fix: this helper used dT_K for every band while Env reads the per-band dT)."""
    from .f0 import _pd_from_snr
    th = domain.modality("thermal")
    sir = domain.medium(band)["sigma_ir"]
    dT = (th.get("dT_K_by_band") or {}).get(band, th["dT_K"]) if isinstance(band, str) else th["dT_K"]
    scale = dT * 1000.0 / th["net_d_mK"]
    sf = domain.data["targets"]["size_m"] * th["f_px"]
    best = 0.0
    for r in np.linspace(0.1, r_hi, n):
        npx = (sf / r) ** 2
        snr = scale * math.exp(-sir * r) * min(npx, 1.0) * math.sqrt(min(max(npx, 1.0), th["n_cap"]))
        if _pd_from_snr(snr, npx, th["snr_th"], th["snr_s"], th["n50_px"]) >= 0.5:
            best = r
    return float(best)
