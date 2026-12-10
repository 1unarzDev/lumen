"""Check of the camera + lamp + water optics (lumen/phys/optics.py, camera.py, medium.py) against REAL vehicle-lit
seabed frames: IMOS AUV Sirius (University of Sydney ACFR), downward stereo camera lit by two xenon strobes.

Data (direct download, anonymous S3; IMOS licence: reuse with acknowledgement):
  s3://imos-data/IMOS/AUV/<campaign>/<dive>/i*_gtif/*.tif     left colour frames, 1360x1024, 8-bit JPEG-in-TIFF
  .../track_files/*_latlong.csv                              per-frame DVL altitude, depth, roll, pitch, heading
  .../hydro_netcdf/IMOS_AUV_B_*.nc                           ECO puck: optical backscatter (OPBS), chl, CDOM
Setup (sources in docs/knowledge/CHECK_optics_rovframe.md):
  camera  Prosilica GC1380C (Sony ICX285, 12-bit raw, 1360x1024), FOV 42 x 34 deg in water, manual constant exposure
  lamps   2 x 200 Ws xenon strobes, one fore and one aft, 0.75 m from the camera, phi50 = 40 deg (Bryson et al. 2016)
  range   DVL altitude 1.3-4 m above the seabed (flat-seabed assumption; camera looks straight down)

Stages (python API; `model_grid` evaluates lumen optics: optics.lamp_irradiance (beam_T), optics.backscatter,
optics.glow_frac, optics.forward_params, medium.water_* for the per-band IOPs):
  measure  per-frame statistics -> .npz: block means on an 8 x 10 grid and band-pass texture contrast on a fixed
           0.6 m seabed patch resampled to 4 mm/px (DoG 4-8, 8-16, 16-32, 32-64 mm), for transfer 'raw' (8-bit
           taken as linear) and 'srgb' (sRGB-decoded)
  dark     0.5/2/10/50 % pixel percentiles of the central 512 px (additive-veil bound)
  model_grid(alts, cs, omegas, ...)   lumen predictions per altitude and grid block (S_dir, S_ext, B, glow)
  report   measured observables (K_eff, contrast slopes, colour slopes) vs lumen for each water type -> CSV
  plot     4-panel figure; compare(...) -> binned medians + per-channel c fits CSV

    .venv/bin/python -I lumen/checks/optics_rovframe.py measure <track.csv> <img_dir> <frames.npz>
    .venv/bin/python -I lumen/checks/optics_rovframe.py dark    <track.csv> <img_dir> <dark.npz>
    .venv/bin/python -I lumen/checks/optics_rovframe.py report  <site> <frames.npz> <geom.npz> <water.npz> "(1,3)"
    .venv/bin/python -I lumen/checks/optics_rovframe.py plot    <site> <frames.npz> <geom.npz> <water.npz> "(1,3)" w1,w2
    .venv/bin/python -I lumen/checks/optics_rovframe.py geom    <geom.npz> [omega] ["dict(half=..., sep=...)"]
    .venv/bin/python -I lumen/checks/optics_rovframe.py water   <water.npz>
  geom.npz: single-band lumen predictions on a c grid (one omega); water.npz: per-band (c, omega) of the coastal /
  Jerlov / Petzold waters in medium.py. Results and caveats: docs/knowledge/CHECK_optics_rovframe.md.
"""
from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np

NH, NV = 1360, 1024
GRID = (8, 10)                         # rows (image y), cols (image x)
FOV_H, FOV_V = math.radians(42.0), math.radians(34.0)   # in water (ACFR rig papers; dive-report footprints agree)
F_PX_W = 0.5 * NH / math.tan(0.5 * FOV_H)              # in-water focal length in pixels (~1771)
STROBE_SEP = 0.75                      # m, camera to each strobe (Williams et al. IEEE RAM 2012 Table, Sirius)
STROBE_HALF = math.radians(40.0)       # phi50 (Bryson et al. 2016 JFR 33:853, manufacturer data)
CROP_M = 0.6                           # seabed patch (m) for fixed-scale contrast
CROP_PX = 150                          # resampled patch size -> 4 mm per pixel on the seabed
DOG = ((1, 2), (2, 4), (4, 8), (8, 16))   # Gaussian sigma pairs (px of 4 mm): 4-8, 8-16, 16-32, 32-64 mm bands


def read_track(path):
    rows = list(csv.reader(open(path)))
    k = next(i for i, r in enumerate(rows) if r and r[0].strip() == "year")
    hdr = [h.strip() for h in rows[k]]
    out = []
    for r in rows[k + 1:]:
        if len(r) < len(hdr):
            continue
        d = dict(zip(hdr, r))
        out.append(dict(img=d["leftimage"].replace(".png", ".tif"), alt=float(d["altitude"]), depth=float(d["depth"]),
                        roll=float(d["roll"]), pitch=float(d["pitch"]), heading=float(d["heading"]),
                        north=float(d["local_north"]), east=float(d["local_east"]), label=int(float(d["label"])),
                        t=float(d["hour"]) * 3600 + float(d["minute"]) * 60 + float(d["second"])))
    return out


def srgb_to_lin(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def frame_stats(path, alt):
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    out = {}
    for name, x in (("raw", im), ("srgb", srgb_to_lin(im).astype(np.float32))):
        gy, gx = GRID
        blk = x.reshape(gy, NV // gy, gx, NH // gx, 3).mean(axis=(1, 3))          # [8, 10, 3]
        half = int(round(0.5 * CROP_M * F_PX_W / max(alt, 0.3)))
        con = np.full((len(DOG), 3), np.nan, np.float32)
        mean_c = np.full(3, np.nan, np.float32)
        if half <= NV // 2 - 2:
            cy, cx = NV // 2, NH // 2
            crop = x[cy - half:cy + half, cx - half:cx + half]
            # area-average resample to CROP_PX x CROP_PX (each output px = 4 mm of seabed)
            idx = np.linspace(0, 2 * half, CROP_PX + 1).astype(int)
            cs = np.cumsum(np.cumsum(np.pad(crop, ((1, 0), (1, 0), (0, 0))), 0), 1)
            a, b = idx[:-1], idx[1:]
            area = ((b - a)[:, None] * (b - a)[None, :])[..., None]
            rs = (cs[b][:, b] - cs[a][:, b] - cs[b][:, a] + cs[a][:, a]) / area
            for ch in range(3):
                p = rs[..., ch]
                mean_c[ch] = p.mean()
                for k, (s1, s2) in enumerate(DOG):
                    d = gaussian_filter(p, s1) - gaussian_filter(p, s2)
                    con[k, ch] = d[16:-16, 16:-16].std() / max(p.mean(), 1e-6)
        out[name] = (blk, con, mean_c)
    return out


def dark_stats(path):
    """Percentiles (0.5, 2, 10, 50 %) of each sRGB-linearised channel in the central 512 x 512 px: the darkest
    pixels bound the additive part (veil + any pedestal) from above."""
    from PIL import Image
    im = srgb_to_lin(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0)
    c = im[NV // 2 - 256:NV // 2 + 256, NH // 2 - 256:NH // 2 + 256].reshape(-1, 3)
    return np.percentile(c, [0.5, 2, 10, 50], axis=0).astype(np.float32)


def _dwork(path):
    try:
        return dark_stats(path)
    except Exception:          # noqa: BLE001
        return np.full((4, 3), np.nan, np.float32)


def measure_dark(track_csv, img_dir, out_npz, nproc=4):
    from multiprocessing import Pool
    tr = [r for r in read_track(track_csv) if os.path.exists(os.path.join(img_dir, r["img"]))]
    with Pool(nproc) as pool:
        res = pool.map(_dwork, [os.path.join(img_dir, r["img"]) for r in tr], chunksize=8)
    np.savez_compressed(out_npz, img=np.array([r["img"] for r in tr]), alt=np.array([r["alt"] for r in tr]),
                        label=np.array([r["label"] for r in tr]), pct=np.stack(res))


def _work(args):
    path, alt = args
    try:
        return frame_stats(path, alt)
    except Exception as e:      # noqa: BLE001 (corrupt download)
        print("skip", path, e, file=sys.stderr)
        return None


def measure(track_csv, img_dir, out_npz, nproc=4):
    from multiprocessing import Pool
    tr = [r for r in read_track(track_csv) if os.path.exists(os.path.join(img_dir, r["img"]))]
    print(f"{len(tr)} frames with images")
    with Pool(nproc) as pool:
        res = pool.map(_work, [(os.path.join(img_dir, r["img"]), r["alt"]) for r in tr], chunksize=8)
    keep = [i for i, x in enumerate(res) if x is not None]
    meta = {k: np.array([tr[i][k] for i in keep]) for k in tr[0]}
    arr = {}
    for name in ("raw", "srgb"):
        arr[f"blk_{name}"] = np.stack([res[i][name][0] for i in keep])
        arr[f"con_{name}"] = np.stack([res[i][name][1] for i in keep])
        arr[f"cmean_{name}"] = np.stack([res[i][name][2] for i in keep])
    np.savez_compressed(out_npz, **meta, **arr)
    print("wrote", out_npz)


# ------------------------------------------------------------------------------------------------- model side
def block_rays():
    """Unit ray directions (camera frame: x = image x / along-track candidate, y = image y, z = down) through the
    centre of each grid block, plus the image centre."""
    gy, gx = GRID
    xs = (np.arange(gx) + 0.5) * NH / gx - NH / 2
    ys = (np.arange(gy) + 0.5) * NV / gy - NV / 2
    X, Y = np.meshgrid(xs, ys)
    d = np.stack([X / F_PX_W, Y / F_PX_W, np.ones_like(X)], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


SCALES_M = (0.006, 0.012, 0.024, 0.048)   # texture scale of each DoG band (m), for the forward-scatter glow term


def model_grid(alts, cs, omegas, g=None, axis="y", sep=STROBE_SEP, half=STROBE_HALF, tilt_deg=0.0,
               cam_dz=0.0, cam_tilt_deg=(0.0, 0.0), beta=None, g2=None):
    """Single-band lumen optics on a (c, omega) grid: arrays [n_c, n_a, 8, 10] of S_dir, S_ext, B and the contrast
    glow terms G_s [n_c, n_a, n_scales, 8, 10] (forward-scattered seabed light that stays on a texture element of
    size s, as a fraction of the lamp-lit seabed radiance; optics.glow_frac). Flat Lambertian seabed of albedo 1,
    camera straight down at altitude a (+ cam_dz), strobes at +-sep along image `axis`, unit flux each. Phase
    function: medium.py's water two-term HG (g, beta, g2) unless given (beta = 0: single HG(g), the pre-W8 model)."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_platforms", "cpu")
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from lumen.phys import medium as M
    from lumen.phys import optics as O
    g = M.G_WATER if g is None else g
    beta = M.BACK_BETA_WATER if beta is None else beta
    g2 = M.BACK_G2_WATER if g2 is None else g2
    rays = block_rays().reshape(-1, 3)
    cos_ax = jnp.asarray(rays[:, 2], jnp.float32)          # cosine to the optical axis (vignetting), before tilt
    tx, ty = (math.radians(v) for v in cam_tilt_deg)      # camera tilt: about image x axis, about image y axis
    Rx = np.array([[1, 0, 0], [0, math.cos(tx), -math.sin(tx)], [0, math.sin(tx), math.cos(tx)]])
    Ry = np.array([[math.cos(ty), 0, math.sin(ty)], [0, 1, 0], [-math.sin(ty), 0, math.cos(ty)]])
    rays = rays @ (Ry @ Rx).T
    rays_w = jnp.asarray(rays * np.array([1.0, 1.0, -1.0]), jnp.float32)
    t = math.radians(tilt_deg)
    e = jnp.array([1.0, 0.0, 0.0]) if axis == "x" else jnp.array([0.0, 1.0, 0.0])
    down = jnp.array([0.0, 0.0, -1.0])
    lax = jnp.stack([math.cos(t) * down - math.sin(t) * e, math.cos(t) * down + math.sin(t) * e])
    th = jnp.full(2, half)
    i0v = jnp.full(2, O.intensity0(1.0, half))
    scales = jnp.asarray(SCALES_M, jnp.float32)

    @jax.jit
    def one(a, c, om):
        cq, phi2 = O.forward_params(c, om, g, beta, g2)
        cam = jnp.array([0.0, 0.0, a + cam_dz])
        lpos = jnp.stack([e * sep, -e * sep]) + cam

        def per_ray(u, ca):
            rc = cam[2] / (-u[2])
            tgt = cam + rc * u
            fe = jax.vmap(O.lamp_irradiance, in_axes=(None, None, 0, 0, 0, 0, None, None, None, None))
            e_l, _ = fe(tgt, cam, lpos, lax, th, i0v, c, cq, phi2, 0.0)
            dl = tgt[None, :] - lpos
            cos_i = jnp.clip(-dl[:, 2] / jnp.linalg.norm(dl, axis=1), 0.0, 1.0)
            L = jnp.sum(e_l * cos_i) / jnp.pi * ca ** 4          # x cos^4 (natural vignetting of the camera)
            B = O.backscatter(cam, u, rc, lpos, lax, th, i0v, c, om, g, cq, phi2, beta, g2)
            gl = jax.vmap(lambda s: O.glow_frac(rc, s, c, cq, phi2))(scales)
            return L * jnp.exp(-c * rc), L * jnp.exp(-cq * rc), B * ca ** 4, L * gl, rc
        return jax.vmap(per_ray)(rays_w, cos_ax)

    nC, nA = len(cs), len(alts)
    out = dict(S_dir=np.zeros((nC, nA) + GRID), S_ext=np.zeros((nC, nA) + GRID), B=np.zeros((nC, nA) + GRID),
               G_s=np.zeros((nC, nA, len(SCALES_M)) + GRID), rc=np.zeros((nA,) + GRID))
    for i, (c, om) in enumerate(zip(cs, omegas)):
        for j, a in enumerate(alts):
            sd, se, B, gl, rc = one(jnp.float32(a), jnp.float32(c), jnp.float32(om))
            out["S_dir"][i, j] = np.asarray(sd).reshape(GRID)
            out["S_ext"][i, j] = np.asarray(se).reshape(GRID)
            out["B"][i, j] = np.asarray(B).reshape(GRID)
            out["G_s"][i, j] = np.asarray(gl).T.reshape((len(SCALES_M),) + GRID)
            out["rc"][j] = np.asarray(rc).reshape(GRID)
    out["alts"], out["cs"], out["omegas"] = np.asarray(alts), np.asarray(cs), np.asarray(omegas)
    return out


# --------------------------------------------------------------------------------------------- comparison
CEN = (slice(3, 5), slice(4, 6))          # 2 x 2 central blocks (image centre, ~270 x 256 px)


def load_frames(npz, transfer="srgb", labels=(1, 3), alt_lo=1.1, alt_hi=4.7, max_tilt=0.08, fired_only=True):
    """Selected frames: flat-ish attitude, sand labels, strobe fired (frames lit by ambient daylight or misfires are
    removed: their centre/edge ratio is ~1 and they are dim; see `strobe_fired`)."""
    d = dict(np.load(npz))
    blk = d[f"blk_{transfer}"]
    ok = (d["alt"] >= alt_lo) & (d["alt"] <= alt_hi) & (np.abs(d["roll"]) < max_tilt) & (np.abs(d["pitch"]) < max_tilt)
    if labels is not None:
        ok &= np.isin(d["label"], labels)
    if fired_only:
        ok &= strobe_fired(d)
    out = {k: v[ok] for k, v in d.items() if np.ndim(v) >= 1 and len(v) == len(ok)}
    out["blk"] = blk[ok]
    out["con"] = d[f"con_{transfer}"][ok]
    return out


def strobe_fired(d):
    """A strobe-lit frame has a strong lighting pattern: the near-strobe end rows differ from the cross-track edge
    columns, and red is not suppressed as in daylight at 30-50 m. Uses raw values (transfer-independent)."""
    b = d["blk_raw"]
    g = b[..., 1]
    tot = g.mean(axis=(1, 2))
    rg = (b[..., 0].mean(axis=(1, 2)) + 1e-3) / (tot + 1e-3)
    return (tot > 0.04) & (rg > 0.55)


def bin_stat(x, y, edges, min_n=12, nboot=200, seed=0):
    rng = np.random.default_rng(seed)
    cen, med, lo, hi, n = [], [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b) & np.all(np.isfinite(np.atleast_2d(y.T).T.reshape(len(y), -1)), axis=1)
        if m.sum() < min_n:
            continue
        v = y[m]
        bs = np.array([np.median(v[rng.integers(0, len(v), len(v))], axis=0) for _ in range(nboot)])
        cen.append(0.5 * (a + b)); med.append(np.median(v, axis=0)); n.append(int(m.sum()))
        lo.append(np.percentile(bs, 2.5, axis=0)); hi.append(np.percentile(bs, 97.5, axis=0))
    return np.array(cen), np.array(med), np.array(lo), np.array(hi), np.array(n)


def fit_c(alt_c, I, mod, key="S_ext", gamma=None, rho=0.0):
    """Per channel: best single-band c on the model grid for log I = k + gamma log(S + rho B) (centre blocks).
    gamma None = fitted. Returns (c_best, gamma, rms, curve over c)."""
    j = np.searchsorted(np.round(mod["alts"], 3), np.round(alt_c, 3))
    S = (mod[key][:, :, CEN[0], CEN[1]] + rho * mod["B"][:, :, CEN[0], CEN[1]]).mean(axis=(2, 3))[:, j]   # [nC, nb]
    y = np.log(I)
    rms, gam = [], []
    for i in range(S.shape[0]):
        x = np.log(S[i])
        if gamma is None:
            A = np.c_[x, np.ones_like(x)]
            (gm, k), *_ = np.linalg.lstsq(A, y, rcond=None)
        else:
            gm = gamma
            k = np.mean(y - gm * x)
        rms.append(np.sqrt(np.mean((y - gm * x - k) ** 2))); gam.append(gm)
    rms = np.array(rms)
    i = int(np.argmin(rms))
    # parabolic refinement on the c grid
    cs = mod["cs"]
    if 0 < i < len(cs) - 1:
        x0, x1, x2 = cs[i - 1:i + 2]
        y0, y1, y2 = rms[i - 1:i + 2]
        den = (x0 - x1) * (x0 - x2) * (x1 - x2)
        A_ = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        B_ = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
        cb = -B_ / (2 * A_) if A_ > 0 else cs[i]
    else:
        cb = cs[i]
    return float(cb), float(gam[i]), float(rms[i]), rms


def _interp_logS(mod, key, alt, rho=0.0, cen=CEN):
    S = (mod[key][:, :, cen[0], cen[1]] + rho * mod["B"][:, :, cen[0], cen[1]]).mean(axis=(2, 3))   # [nC, nA]
    lS = np.log(np.maximum(S, 1e-30))
    return np.stack([np.interp(alt, mod["alts"], lS[i]) for i in range(lS.shape[0])])          # [nC, n]


def frame_fit(fr, mod, band, key="S_ext", gamma=1.0, rho=0.0, clip=3.0):
    """Per-frame least squares with one albedo constant per seabed label: log I = k_label + gamma log S(a; c).
    Returns (c_best, rms, rms curve, n used). 3-sigma clipping, two passes."""
    I = fr["blk"][:, CEN[0], CEN[1], band].mean(axis=(1, 2))
    y = np.log(I)
    labs = np.unique(fr["label"])
    D = (fr["label"][:, None] == labs[None, :]).astype(float)
    X = _interp_logS(mod, key, fr["alt"], rho)
    keep = np.ones(len(y), bool)
    for _ in range(3):
        rms = []
        for i in range(X.shape[0]):
            r = y - gamma * X[i]
            k = np.linalg.lstsq(D[keep], r[keep], rcond=None)[0]
            rms.append(np.sqrt(np.mean((r[keep] - D[keep] @ k) ** 2)))
        rms = np.array(rms)
        ib = int(np.argmin(rms))
        r = y - gamma * X[ib]
        k = np.linalg.lstsq(D[keep], r[keep], rcond=None)[0]
        res = r - D @ k
        keep = np.abs(res) < clip * rms[ib]
    cs = mod["cs"]
    cb = cs[ib]
    if 0 < ib < len(cs) - 1:
        p = np.polyfit(cs[ib - 1:ib + 2], rms[ib - 1:ib + 2], 2)
        if p[0] > 0:
            cb = -p[1] / (2 * p[0])
    return float(cb), float(rms[ib]), rms, int(keep.sum())


def keff_fit(fr, mod, band, clip=3.0):
    """Model-free effective attenuation: log I = k_label + log G(a) - K P(a), G = lumen geometry at the smallest c
    on the grid, P = camera range + mean strobe range at the image centre. Returns (K, standard error)."""
    I = fr["blk"][:, CEN[0], CEN[1], band].mean(axis=(1, 2))
    a = fr["alt"]
    G = _interp_logS(mod, "S_dir", a)[0] + mod["cs"][0] * (a + np.sqrt(a * a + STROBE_SEP ** 2))
    P = a + np.sqrt(a * a + STROBE_SEP ** 2)
    labs = np.unique(fr["label"])
    D = (fr["label"][:, None] == labs[None, :]).astype(float)
    y = np.log(I) - G
    A = np.c_[D, -P]
    keep = np.ones(len(y), bool)
    for _ in range(3):
        sol, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        res = y - A @ sol
        s = np.sqrt(np.mean(res[keep] ** 2))
        keep = np.abs(res) < clip * s
    cov = s * s * np.linalg.inv(A[keep].T @ A[keep])
    return float(sol[-1]), float(np.sqrt(cov[-1, -1]))


def model_observables(water_npz, geom_npz, alt_obs, rho=0.2):
    """Same observables as measured, computed from lumen predictions at the observed altitudes (each frame's altitude
    used once). Seabed of mean albedo rho with a weak texture. Per band: K_eff (log(rho S_ext + B) regressed on the
    path P after removing the c -> 0 geometry, exactly as `keff_fit` treats the frames), contrast slope d ln C / d a
    per DoG scale (C ~ (S_dir + glow_s) / (S_ext + B / rho)) and colour slopes d ln(R/G)/da, d ln(B/G)/da.
    Returns {water: dict(c=[3], K=[3], dlnC=[n_scales, 3], dRG, dBG)}."""
    w = dict(np.load(water_npz))
    gm = dict(np.load(geom_npz))
    names = [str(x) for x in w["names"]]
    a = np.asarray(alt_obs, float)
    P = a + np.sqrt(a * a + STROBE_SEP ** 2)
    g0 = _interp_logS(gm, "S_dir", a)[0] + gm["cs"][0] * P          # geometry (c -> 0), same as keff_fit
    cen = lambda arr: arr[..., CEN[0], CEN[1]].mean(axis=(-1, -2))
    A = np.c_[np.ones_like(P), -P]
    out = {}
    for i, nm in enumerate(names):
        wn, band = nm.split("|")
        b = "RGB".index(band)
        Se = np.interp(a, w["alts"], cen(w["S_ext"][i]))
        Sd = np.interp(a, w["alts"], cen(w["S_dir"][i]))
        B = np.interp(a, w["alts"], cen(w["B"][i]))
        lnI = np.log(rho * Se + B)
        K = np.linalg.lstsq(A, lnI - g0, rcond=None)[0][1]
        dln = []
        for k in range(w["G_s"].shape[2]):
            Gk = np.interp(a, w["alts"], cen(w["G_s"][i, :, k]))
            dln.append(np.polyfit(a, np.log((Sd + Gk) / (Se + B / rho)), 1)[0])
        d = out.setdefault(wn, dict(K=np.zeros(3), dlnC=np.zeros((w["G_s"].shape[2], 3)), c=np.zeros(3),
                                    om=np.zeros(3), lnI=np.zeros((3, len(a)))))
        d["K"][b], d["dlnC"][:, b], d["c"][b], d["om"][b], d["lnI"][b] = K, dln, w["cs"][i], w["omegas"][i], lnI
    for d in out.values():
        d["dRG"] = np.polyfit(a, d["lnI"][0] - d["lnI"][1], 1)[0]
        d["dBG"] = np.polyfit(a, d["lnI"][2] - d["lnI"][1], 1)[0]
    return out


def compare(frames_npz, model_npz, tag, transfer="srgb", labels=(1, 3), out_dir="results/real", rho=0.25,
            write=True):
    """Measured vs lumen-model quantities; returns a dict of results and writes CSVs."""
    fr = load_frames(frames_npz, transfer, labels)
    mod = dict(np.load(model_npz))
    alts = mod["alts"]
    edges = np.r_[alts - 0.1, alts[-1] + 0.1]
    I = fr["blk"][:, CEN[0], CEN[1], :].mean(axis=(1, 2))                      # [n, 3]
    ac, Im, Ilo, Ihi, n = bin_stat(fr["alt"], I, edges)
    res = dict(tag=tag, transfer=transfer, n_frames=len(I), alt_bins=ac, n_bin=n, I=Im, I_lo=Ilo, I_hi=Ihi)
    # (b) fall-off: per channel c fit, gamma = 1 (transfer as assumed) and gamma free
    fits = []
    for b in range(3):
        for key in ("S_ext", "S_dir"):
            for gam in (1.0, None):
                cb, gm, rms, _ = fit_c(ac, Im[:, b], mod, key, gam, rho)
                fits.append(dict(band="RGB"[b], key=key, gamma_fixed=gam is not None, c=cb, gamma=gm, rms=rms))
    res["fits"] = fits
    # (a) along-track pattern: row profile (cols 3..6) / centre, relative to the a = 2.0 m bin
    prof = fr["blk"][:, :, 3:7, :].mean(axis=2) / I[:, None, :]                # [n, 8, 3]
    _, Pm, Plo, Phi, _ = bin_stat(fr["alt"], prof, edges)
    cprof = fr["blk"][:, 3:5, :, :].mean(axis=1) / I[:, None, :]               # [n, 10, 3] cross-track
    _, Cm, _, _, _ = bin_stat(fr["alt"], cprof, edges)
    res.update(prof=Pm, prof_lo=Plo, prof_hi=Phi, cprof=Cm)
    # (c) contrast per DoG band and channel vs altitude
    _, Km, Klo, Khi, _ = bin_stat(fr["alt"], fr["con"].reshape(len(I), -1), edges)
    res.update(con=Km.reshape(len(ac), -1, 3), con_lo=Klo.reshape(len(ac), -1, 3), con_hi=Khi.reshape(len(ac), -1, 3))
    # (d) colour ratios at the centre
    lr = np.log(I[:, [0, 2]] / I[:, [1]])
    _, Lm, Llo, Lhi, _ = bin_stat(fr["alt"], lr, edges)
    res.update(logRG=Lm[:, 0], logBG=Lm[:, 1], logRG_ci=(Llo[:, 0], Lhi[:, 0]), logBG_ci=(Llo[:, 1], Lhi[:, 1]))
    if write:
        os.makedirs(out_dir, exist_ok=True)
        with open(f"{out_dir}/optics_rovframe_{tag}_{transfer}_bins.csv", "w") as f:
            f.write("alt_m,n,I_R,I_G,I_B,I_R_lo,I_G_lo,I_B_lo,I_R_hi,I_G_hi,I_B_hi,logRG,logBG," +
                    ",".join(f"con{k}_{ch}" for k in range(len(DOG)) for ch in "RGB") + "\n")
            for i in range(len(ac)):
                row = [ac[i], n[i], *Im[i], *Ilo[i], *Ihi[i], Lm[i, 0], Lm[i, 1], *res["con"][i].ravel()]
                f.write(",".join(f"{v:.5g}" for v in row) + "\n")
        with open(f"{out_dir}/optics_rovframe_{tag}_{transfer}_fits.csv", "w") as f:
            f.write("band,model_term,gamma_fixed,c_fit_per_m,gamma,rms_log\n")
            for d in fits:
                f.write(f"{d['band']},{d['key']},{int(d['gamma_fixed'])},{d['c']:.4f},{d['gamma']:.3f},{d['rms']:.4f}\n")
    return res


def label_slope(fr, y, fixed_effects=True):
    """d y / d altitude with one intercept per seabed label (or one overall); returns (slope, s.e.)."""
    a = fr["alt"]
    ok = np.isfinite(y)
    D = (fr["label"][:, None] == np.unique(fr["label"])[None, :]).astype(float) if fixed_effects \
        else np.ones((len(a), 1))
    A = np.c_[D[ok], a[ok]]
    sol, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    r = y[ok] - A @ sol
    return float(sol[-1]), float(np.sqrt(np.mean(r ** 2) * np.linalg.inv(A.T @ A)[-1, -1]))


def report(site, frames_npz, geom_npz, water_npz, labels, out_dir="results/real", rho=(0.1, 0.25),
           fixed_effects=True):
    """Measured observables vs lumen predictions for every water type in water_npz -> one CSV per site."""
    fr = load_frames(frames_npz, "srgb", labels)
    gm = dict(np.load(geom_npz))
    I = fr["blk"][:, CEN[0], CEN[1], :].mean(axis=(1, 2))
    meas = {}
    for b in range(3):
        meas[f"K_{'RGB'[b]}"] = keff_fit(fr, gm, b)
        for k in range(len(DOG)):
            meas[f"dlnC{k}_{'RGB'[b]}"] = label_slope(fr, np.log(fr["con"][:, k, b]), fixed_effects)
    meas["dlnRG"] = label_slope(fr, np.log(I[:, 0] / I[:, 1]), fixed_effects)
    meas["dlnBG"] = label_slope(fr, np.log(I[:, 2] / I[:, 1]), fixed_effects)
    keys = list(meas)
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/optics_rovframe_{site}_observables.csv"
    with open(path, "w") as f:
        f.write("source,rho,c_R,c_G,c_B," + ",".join(keys) + "\n")
        f.write(f"measured(n={len(I)};alt {fr['alt'].min():.2f}-{fr['alt'].max():.2f} m),,,,," +
                ",".join(f"{meas[k][0]:.4f}+-{meas[k][1]:.4f}" for k in keys) + "\n")
        for r in rho:
            obs = model_observables(water_npz, geom_npz, fr["alt"], r)
            for wn, d in obs.items():
                vals = {**{f"K_{'RGB'[b]}": d["K"][b] for b in range(3)},
                        **{f"dlnC{k}_{'RGB'[b]}": d["dlnC"][k, b] for k in range(len(DOG)) for b in range(3)},
                        "dlnRG": d["dRG"], "dlnBG": d["dBG"]}
                f.write(f"lumen:{wn},{r},{d['c'][0]:.3f},{d['c'][1]:.3f},{d['c'][2]:.3f}," +
                        ",".join(f"{vals[k]:.4f}" for k in keys) + "\n")
    print("wrote", path)
    return meas


def plot(site, frames_npz, geom_npz, water_npz, labels, waters, rho=0.25, out_dir="results/real"):
    """4 panels: centre intensity vs altitude (each band normalised at 2 m), along-track ends/centre index (relative
    to 2 m), fine-texture contrast, colour ratios; measured medians (dots, 95 % bootstrap CI) vs lumen (lines)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fr = load_frames(frames_npz, "srgb", labels)
    gm, w = dict(np.load(geom_npz)), dict(np.load(water_npz))
    names = [str(x) for x in w["names"]]
    a = fr["alt"]
    edges = np.arange(1.3, 4.75, 0.2)
    I = fr["blk"][:, CEN[0], CEN[1], :].mean(axis=(1, 2))
    # remove per-label albedo before binning (label fixed effects at the median altitude)
    lab = fr["label"]
    lI = np.log(I)
    for l in np.unique(lab):
        m = lab == l
        lI[m] -= np.median(lI[m]) - np.median(lI)
    cen = lambda x: x[..., CEN[0], CEN[1]].mean(axis=(-1, -2))
    cols = ["#c0392b", "#27ae60", "#2e6fd8"]
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
    ac, med, lo, hi, n = bin_stat(a, lI, edges)
    j2 = int(np.argmin(np.abs(ac - 2.0)))
    for b in range(3):
        ax[0].errorbar(ac, med[:, b] - med[j2, b], yerr=[med[:, b] - lo[:, b], hi[:, b] - med[:, b]], fmt="o",
                       color=cols[b], ms=4, label=f"measured {'RGB'[b]}")
    ls = ["-", "--", ":"]
    for k, wn in enumerate(waters):
        for b in range(3):
            i = names.index(f"{wn}|{'RGB'[b]}")
            y = np.log(rho * cen(w["S_ext"][i]) + cen(w["B"][i]))
            ax[0].plot(w["alts"], y - np.interp(2.0, w["alts"], y), ls[k % 3], color=cols[b], lw=1,
                       label=f"lumen {wn}" if b == 1 else None)
    ax[0].set(xlabel="DVL altitude (m)", ylabel="ln centre intensity (rel. 2 m)", title=f"{site}: fall-off")
    ax[0].legend(fontsize=6)
    U = np.log(0.5 * (fr["blk"][:, 0, 3:7, 1].mean(-1) + fr["blk"][:, 7, 3:7, 1].mean(-1)) / I[:, 1])
    ac2, mu, ulo, uhi, _ = bin_stat(a, U, edges)
    j2 = int(np.argmin(np.abs(ac2 - 2.0)))
    ax[1].errorbar(ac2, mu - mu[j2], yerr=[mu - ulo, uhi - mu], fmt="o", color="k", ms=4, label="measured G")
    for ci in [int(np.argmin(np.abs(gm["cs"] - c))) for c in (0.1, 0.3, 0.6)]:
        Sv = gm["S_ext"][ci] * rho + gm["B"][ci]
        u = np.log(0.5 * (Sv[:, 0, 3:7].mean(-1) + Sv[:, 7, 3:7].mean(-1)) / cen(Sv))
        ax[1].plot(gm["alts"], u - np.interp(2.0, gm["alts"], u), label=f"lumen c={gm['cs'][ci]:.2f}")
    ax[1].set(xlabel="DVL altitude (m)", ylabel="ln(along-track ends / centre), rel. 2 m",
              title="strobe pattern (vignetting cancels)")
    ax[1].legend(fontsize=7)
    lc = np.log(fr["con"][:, 0, :])
    for l in np.unique(lab):
        m = lab == l
        lc[m] -= np.nanmedian(lc[m], axis=0) - np.nanmedian(lc, axis=0)
    ac3, cm, clo, chi, _ = bin_stat(a, lc, edges)
    j2 = int(np.argmin(np.abs(ac3 - 2.0)))
    for b in range(3):
        ax[2].errorbar(ac3, cm[:, b] - cm[j2, b], yerr=[cm[:, b] - clo[:, b], chi[:, b] - cm[:, b]], fmt="o",
                       color=cols[b], ms=4)
    for k, wn in enumerate(waters):
        for b in range(3):
            i = names.index(f"{wn}|{'RGB'[b]}")
            C = np.log((cen(w["S_dir"][i]) + cen(w["G_s"][i][:, 0])) / (cen(w["S_ext"][i]) + cen(w["B"][i]) / rho))
            ax[2].plot(w["alts"], C - np.interp(2.0, w["alts"], C), ls[k % 3], color=cols[b], lw=1)
    ax[2].set(xlabel="DVL altitude (m)", ylabel="ln texture contrast 4-8 mm (rel. 2 m)", title="contrast transfer")
    for b, nm in ((0, "R/G"), (2, "B/G")):
        ac4, rm, rlo, rhi, _ = bin_stat(a, lI[:, b] - lI[:, 1], edges)
        j2 = int(np.argmin(np.abs(ac4 - 2.0)))
        ax[3].errorbar(ac4, rm - rm[j2], yerr=[rm - rlo, rhi - rm], fmt="o", color=cols[b], ms=4, label=nm)
        for k, wn in enumerate(waters):
            yb = np.log(rho * cen(w["S_ext"][names.index(f"{wn}|{'RGB'[b]}")]) + cen(w["B"][names.index(f"{wn}|{'RGB'[b]}")]))
            yg = np.log(rho * cen(w["S_ext"][names.index(f"{wn}|G")]) + cen(w["B"][names.index(f"{wn}|G")]))
            d = yb - yg
            ax[3].plot(w["alts"], d - np.interp(2.0, w["alts"], d), ls[k % 3], color=cols[b], lw=1)
    ax[3].set(xlabel="DVL altitude (m)", ylabel="ln colour ratio (rel. 2 m)", title="spectral attenuation")
    ax[3].legend(fontsize=7)
    for x in ax:
        x.set_xlim(1.3, 4.7)
        x.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(f"{out_dir}/optics_rovframe_{site}.png", dpi=90)
    print("wrote", f"{out_dir}/optics_rovframe_{site}.png")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "measure":
        measure(sys.argv[2], sys.argv[3], sys.argv[4], int(os.environ.get("NPROC", "4")))
    elif cmd in ("geom", "water"):          # model grids: geom <out.npz> [omega] [kwargs]; water <out.npz> [kwargs]
        alts = np.round(np.arange(1.2, 4.61, 0.2), 2)
        if cmd == "geom":
            cs = np.round(np.concatenate([np.arange(0.02, 0.4, 0.02), np.arange(0.4, 1.21, 0.05)]), 3)
            om = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
            kw = eval(sys.argv[4]) if len(sys.argv) > 4 else {}
            o = model_grid(alts, cs, np.full(len(cs), om), **kw)
        else:
            sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
            from lumen.phys import medium as M
            cgrid = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8)
            # W8: default = Petzold-regression albedo, R 630 nm; 'jerlovom' = Solonenko & Mobley albedo; albedo sweep
            # 0.45-0.85 at c 0.4-0.8; red-centre sweep 600/650 nm
            ws = [(f"coastal_c{c}", M.water_from_c530(c, "coastal")) for c in cgrid]
            ws += [(f"coastal_jerlovom_c{c}", M.water_from_c530(c, "coastal", omega_g="jerlov")) for c in cgrid]
            ws += [(f"coastal_c{c}_om{o}", M.water_from_c530(c, "coastal", omega_g=o)) for c in (0.4, 0.5, 0.6, 0.8)
                   for o in (0.45, 0.55, 0.65, 0.75, 0.85)]
            ws += [(f"coastal_c{c}_red{r}", M.water_from_c530(c, "coastal", red_nm=r)) for c in (0.4, 0.6)
                   for r in (600.0, 615.0, 645.0, 660.0)]
            ws += [(f"jerlov_{t}", M.water_jerlov(t)) for t in ("I", "IB", "1C", "3C", "5C")]
            ws += [(f"petzold_{n}", M.water_petzold(n)) for n in ("coastal", "harbour")]
            names = [f"{n}|{'RGB'[b]}" for n, _ in ws for b in range(3)]
            kw = eval(sys.argv[3]) if len(sys.argv) > 3 else {}
            o = model_grid(alts, [float(m.c[b]) for _, m in ws for b in range(3)],
                           [float(m.omega[b]) for _, m in ws for b in range(3)], **kw)
            o["names"] = np.array(names)
        np.savez_compressed(sys.argv[2], **o)
    elif cmd == "report":
        report(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], eval(sys.argv[6]),
               fixed_effects=os.environ.get("FIXED_EFFECTS", "1") == "1")
    elif cmd == "plot":
        plot(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], eval(sys.argv[6]), sys.argv[7].split(","))
    elif cmd == "dark":
        measure_dark(sys.argv[2], sys.argv[3], sys.argv[4], int(os.environ.get("NPROC", "4")))
    else:
        raise SystemExit(f"unknown stage {cmd}")
