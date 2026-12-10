"""ROV lamp-camera arrangement atlas (SYSTEM.md D13, capability level): where should the lamps sit relative to the
camera as a function of water turbidity, target range and lamp level?

    python -m lumen.design.arrangement   -> results/arr_rov_lamps.{csv,png}, results/arr_rov_sstar.{csv,png}

Method. ROV robot variants are built from mounts (platform.specs.mount / stack_mounts, run.suites.robot_from); the
camera, hull and sonar are the BlueROV2 ones of specs.layout_rov. Each variant's camera capability is evaluated with
the planner's own recipe (plan/tables.build: believed medium from sense.measure.medium_from, nominal grey target per
shape from belief.model.NOMINAL, lamps from sense.measure.robot_lights at a uniform level, phys.camera.capability),
on a fine range grid so the 50 % ranges are resolved. `eval_caps(..., origin="camera", aim="parallel")` reproduces
plan/tables.build for fixed lamps exactly (tests/test_arrangement.py); the study itself measures range from the camera
(origin="camera"), because tables.build measures it from the robot origin while tables.eval_points measures it from
the sensor (0.2 m shift for the ROV camera; see docs/knowledge/ARR_rov_lamps.md).

Lamp aim modes: "target" = toe-in onto the target at every range (a lamp on a pan/tilt that tracks the target),
"parallel" = fixed forward lamps (the real BlueROV2 layout, what truth sensing uses when the lamp mounts have no
pan/tilt), "converge" = fixed toe-in onto a point R_CONV ahead of the camera. plan/tables.build aims each lamp within
its own pan/tilt limits (since 2026-12-06), i.e. "parallel" for fixed lamps and "target" for a tracking pan/tilt.
"""
from __future__ import annotations

import csv
import math
import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..belief.model import NOMINAL
from ..core.types import SensorPose
from ..phys import camera, lamp, optics
from ..platform import robot as RB
from ..platform import specs as P
from ..run import suites
from ..sense.measure import medium_from, robot_lights
from ..world import catalog as C

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
Z_ROV = -6.0                                  # depth of the canonical robot (as viz/atlas.py)
S_GRID = (0.17, 0.3, 0.5, 0.75, 1.0, 1.5)     # lamp-camera offset (m); 0.17 = BlueROV2 frame (SOURCES ROV lamps)
C_GRID = (0.15, 0.4, 0.8, 1.5, 2.2)           # beam attenuation at 530 nm (1/m): Petzold clear .. harbour
LEVELS = (0.25, 0.5, 1.0)
SHAPES = {"ball": C.BALL, "person": C.PERSON}
R_FINE = np.geomspace(0.3, 60.0, 200).astype(np.float32)   # camera r_max = 60 m (UW_LOWLIGHT_HD)
A_GRID = np.array([0.0], np.float32)          # boresight; off-axis targets: pass a_grid
R_CONV = 2.0                                  # convergence distance of the fixed toe-in variant (m)
LAMP = lamp.LUMEN_R2
CAM_OFF = (0.2, 0.0, 0.0)                     # specs.layout_rov camera offset (body FLU)
LAMP_X = 0.15                                 # specs.layout_rov lamp x (5 cm behind the camera)
LAMP_Z = 0.05                                 # specs.layout_rov lamp height above the camera


# ------------------------------------------------------------------------------------------------- variants
def rov_robot(lamps, flux_lm=None):
    """BlueROV2 hull/camera/sonar with custom lamp mounts. lamps: [(y, z, present)] x NL (body-frame lateral and
    vertical position of each lamp; x = LAMP_X), flux_lm: per-lamp max flux (default Lumen R2 1500 lm)."""
    assert len(lamps) == RB.NL
    base = P.layout_rov()
    ms = [P.mount(present=bool(on), offset=(LAMP_X, y, z)) for (y, z, on) in lamps]
    lay = dict(base, lamps=P.stack_mounts(ms))
    fl = [float(LAMP.flux_lm_max)] * RB.NL if flux_lm is None else list(flux_lm)
    w = [float(LAMP.power_w_max) * f / float(LAMP.flux_lm_max) for f in fl]   # PWM: P proportional to flux
    return suites.robot_from(P.hull_rov(), lay, fl, [math.degrees(float(LAMP.half_water))] * RB.NL, w)


def variants(s_grid=S_GRID):
    """name -> (robot, meta). meta: family, s (m), total max flux (lm), electrical W at level 1."""
    F = float(LAMP.flux_lm_max)
    out = {"baseline": (rov_robot([(0.17, LAMP_Z, 1), (-0.17, LAMP_Z, 1)]), dict(family="baseline", s=0.17))}
    for s in s_grid:
        out[f"sym_{s:g}"] = (rov_robot([(s, LAMP_Z, 1), (-s, LAMP_Z, 1)]), dict(family="sym", s=s))
        # one lamp on a boom, the other off: (a) one Lumen (half the flux and power of the pair); (b) two Lumens on
        # the same boom = same total flux AND same electrical power as the pair (P proportional to flux, droop 0)
        out[f"one_{s:g}"] = (rov_robot([(s, LAMP_Z, 1), (-0.17, LAMP_Z, 0)]), dict(family="one_half", s=s))
        out[f"one2x_{s:g}"] = (rov_robot([(s, LAMP_Z, 1), (-0.17, LAMP_Z, 0)], [2 * F, F]),
                               dict(family="one_matched", s=s))
        # both lamps above the camera at height s, side by side at the frame width
        out[f"vert_{s:g}"] = (rov_robot([(0.17, s, 1), (-0.17, s, 1)]), dict(family="vert", s=s))
    for name, (rob, meta) in out.items():
        on = np.asarray(rob.lamps.present) > 0
        meta["flux_lm"] = float(np.sum(np.asarray(rob.lamp_flux) * on))
        meta["power_w"] = float(np.sum(np.asarray(rob.lamp_w) * on))
    return out


# ----------------------------------------------------------------------------------------------- evaluation
def bt709_oetf(x):
    """ITU-R BT.709-6 opto-electronic transfer function (scene-linear [0, 1] -> signal [0, 1])."""
    x = jnp.clip(x, 0.0, 1.0)
    return jnp.where(x < 0.018, 4.5 * x, 1.099 * jnp.power(jnp.maximum(x, 0.018), 0.45) - 0.099)


def _redetect(spec, cap, d, quant):
    """p_det and p_id (above chance) rebuilt from the camera's diagnostics, with the DN gate evaluated on linear
    (camera.py) or BT.709-encoded 8-bit data (what-if: UVC H.264/MJPEG streams are gamma-encoded). With
    quant='linear' this reproduces camera.capability (tested). Quantization noise is left at its linear value."""
    e_sat = spec.fw_e / d["gain"]
    et = jnp.minimum(d["e_t"], e_sat)
    eb = jnp.minimum(d["e_b"], e_sat)
    levels = 2.0 ** spec.out_bits
    if quant == "bt709":
        dn = jnp.max(jnp.abs(bt709_oetf(et / e_sat) - bt709_oetf(eb / e_sat)) * levels)   # = camera.py (oetf=1)
    else:
        dn = jnp.max(d["de"] / (e_sat / levels))
    p_dn = camera._ncdf((dn - spec.c_min_dn) / (0.3 * spec.c_min_dn + 1e-6))
    p_snr = camera._p_snr(cap.snr, d["z_fa"]) * p_dn
    p_det = d["p_max"] * optics.ttpf(d["cycles"], d["n50_det"]) * p_snr * cap.in_fov
    p_id = optics.ttpf(d["cycles"], d["n50_id"]) * p_snr * cap.in_fov
    return p_det, p_id, dn


@partial(jax.jit, static_argnames=("aim", "origin", "diag", "quant", "tgt"))
def eval_caps(robot, c530, r_grid, a_grid, levels, shape_idx, aim="target", origin="camera", r_conv=R_CONV,
              diag=False, spec=None, quant=None, tgt="level"):
    """Camera capability of the ROV `robot` for nominal shapes shape_idx [NS] at ranges r_grid [NR] and horizontal
    off-axis angles a_grid [NA], lamp levels [NLV], believed water c530 (dark, 1 mlx ambient as viz/atlas.py).
    Returns dict of [NS, NR, NA, NLV] arrays: p_det, p_shape (with chance floor), p_id (identification above
    chance = TTPF(6.4 cycles) x P(SNR)), snr, and with diag: contrast_g, veil_g (background veil radiance, green),
    rad_g (target radiance before water transmission), dn (best-band target-background difference in DN).
    spec: camera spec (default UW_LOWLIGHT_HD; pass spec._replace(...) for sweeps). quant: None = camera.py as is;
    'linear' / 'bt709' = detection rebuilt by _redetect with that quantization of the DN gate.
    tgt: 'level' = target at the camera's depth on its axis (pure arrangement study); 'seabed' = target on the seabed
    at plan/tables.ROV_ALT below the robot with the tilt camera aimed at it (= plan/tables.build geometry)."""
    spec = camera.UW_LOWLIGHT_HD if spec is None else spec
    m = robot.cam
    medium = medium_from(1.0, c530, 1e-5, 0.001)
    rs = RB.init_state(robot.hull, jnp.array([0.0, 0.0, Z_ROV]))
    st = rs._replace(lamp_duty=jnp.ones_like(rs.lamp_duty))
    Rb = RB.body_R(st)
    cam_pos = Rb @ m.offset + st.pos
    pose = SensorPose(pos=cam_pos, R=Rb)
    org = cam_pos if origin == "camera" else st.pos
    gs = 1.0 / spec.n_shape

    def at(k, r, a, lev):
        ph = jax.tree.map(lambda x: x[k], NOMINAL)
        if tgt == "seabed":
            from ..plan import tables as _TB
            zt = Z_ROV - _TB.ROV_ALT + 0.5 * ph.height
            elev = jnp.arctan2(zt - cam_pos[2], r)
            tilt = jnp.clip(elev - m.pitch0, m.tilt_lim[0], m.tilt_lim[1])
            pose_k = RB.mount_pose(st, m, jnp.array([0.0, tilt]), believed=True)
        else:
            zt, pose_k = Z_ROV, pose
        p3 = jnp.array([org[0] + r * jnp.cos(a), org[1] + r * jnp.sin(a), zt])
        lights = robot_lights(robot, st._replace(lamp_level=jnp.full_like(st.lamp_level, lev)))
        if aim == "target":
            ax = p3 - lights.pos
        elif aim == "converge":
            ax = (cam_pos + jnp.array([r_conv, 0.0, 0.0]))[None, :] - lights.pos
        else:                                   # parallel: mount axis (forward)
            ax = lights.axis
        lights = lights._replace(axis=ax / jnp.maximum(jnp.linalg.norm(ax, axis=1, keepdims=True), 1e-6))
        cap, d = camera.capability(spec, pose_k, lights, jnp.ones(lights.pos.shape[0]), p3, ph, medium,
                                   return_diag=True)
        out = dict(p_det=cap.p_det, p_shape=cap.p_attr[0], p_id=(cap.p_attr[0] - gs) / (1.0 - gs) * (cap.p_det > 0),
                   snr=cap.snr)
        p_det2, p_id2, dn = _redetect(spec, cap, d, quant or "linear")
        if quant is not None:
            out.update(p_det=p_det2, p_id=p_id2)
        if diag:
            out.update(contrast_g=d["contrast"][1], veil_g=d["B_f"][1], rad_g=d["rad"][1], dn=dn,
                       gain=d["gain"])
        return out

    f = jax.vmap(jax.vmap(jax.vmap(jax.vmap(at, (None, None, None, 0)), (None, None, 0, None)),
                          (None, 0, None, None)), (0, None, None, None))
    return f(shape_idx, r_grid, a_grid, levels)


def r50(r, p, thr=0.5):
    """Largest range where p >= thr, linearly interpolated to the crossing; 0 if never; r[-1] if never below."""
    r = np.asarray(r, float)
    p = np.asarray(p, float)
    ok = np.nonzero(p >= thr)[0]
    if ok.size == 0:
        return 0.0
    i = ok[-1]
    if i == r.size - 1:
        return float(r[-1])
    w = (p[i] - thr) / max(p[i] - p[i + 1], 1e-12)
    return float(r[i] + w * (r[i + 1] - r[i]))


def closed_form_sstar(r, c, omega):
    """Old closed form s* = r / sqrt(3 + sigma tau), two readings: (A) sigma tau = c r (tau = optical depth,
    sigma = 1); (B) sigma tau = b r = omega c r (scattering optical depth)."""
    return r / np.sqrt(3.0 + c * r), r / np.sqrt(3.0 + omega * c * r)


def green(medium_field):
    v = np.asarray(medium_field).reshape(-1)
    return float(v[1] if v.size > 1 else v[0])


# ------------------------------------------------------------------------------------------------- studies
def run_atlas(aims=("target", "parallel", "converge"), r_grid=R_FINE):
    """r50 table over variants x aim x water x level x shape. Returns list of row dicts."""
    V = variants()
    shapes = jnp.asarray(list(SHAPES.values()))
    lv = jnp.asarray(LEVELS, jnp.float32)
    rg = jnp.asarray(r_grid)
    rows = []
    base_r50 = {}
    for aim in aims:
        for name in ["baseline"] + [k for k in V if k != "baseline"]:
            rob, meta = V[name]
            for c in C_GRID:
                out = eval_caps(rob, jnp.float32(c), rg, jnp.asarray(A_GRID), lv, shapes, aim=aim, diag=True)
                out = {k: np.asarray(v)[:, :, 0, :] for k, v in out.items()}       # [NS, NR, NLV]
                for si, sn in enumerate(SHAPES):
                    for li, lev in enumerate(LEVELS):
                        rd = r50(r_grid, out["p_det"][si, :, li])
                        ri = r50(r_grid, out["p_id"][si, :, li])
                        key = (aim, c, sn, lev)
                        if name == "baseline":
                            base_r50[key] = (rd, ri)
                        rref = max(base_r50[key][0], float(r_grid[0]))
                        at = lambda k: float(np.interp(rref, r_grid, out[k][si, :, li]))
                        rows.append(dict(variant=name, family=meta["family"], s=meta["s"], aim=aim, c530=c,
                                         level=lev, shape=sn, flux_lm=meta["flux_lm"],
                                         power_w=meta["power_w"] * lev, r50_det=round(rd, 3), r50_id=round(ri, 3),
                                         gain_det=round(rd / max(base_r50[key][0], 1e-9), 3),
                                         gain_id=round(ri / max(base_r50[key][1], 1e-9), 3),
                                         r_ref=round(rref, 3), snr_at_ref=at("snr"),
                                         contrast_g_at_ref=at("contrast_g"),
                                         veil_over_signal_at_ref=at("veil_g") / max(at("rad_g") * math.exp(-c * rref),
                                                                                    1e-30),
                                         dn_at_ref=at("dn")))
    return rows


def run_sstar(s_fine=np.geomspace(0.05, 4.0, 36), r_list=(1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0),
              aims=("target", "parallel"), level=1.0):
    """Empirical best symmetric offset per (water, range): s maximizing the ball SNR at range r, and s maximizing
    the ball detection r50 (on the fine s grid). Returns (rows, r50 curves)."""
    lv = jnp.asarray([level], jnp.float32)
    shp = jnp.asarray([C.BALL])
    rows, curves = [], {}
    med = {c: medium_from(1.0, jnp.float32(c), 1e-5, 0.001) for c in C_GRID}
    for aim in aims:
        for c in C_GRID:
            snr = np.zeros((len(s_fine), len(r_list)))
            rr = np.zeros(len(s_fine))
            for k, s in enumerate(s_fine):
                rob = rov_robot([(float(s), LAMP_Z, 1), (-float(s), LAMP_Z, 1)])
                o = eval_caps(rob, jnp.float32(c), jnp.asarray(r_list, jnp.float32), jnp.asarray(A_GRID), lv, shp,
                              aim=aim)
                snr[k] = np.asarray(o["snr"])[0, :, 0, 0]
                o2 = eval_caps(rob, jnp.float32(c), jnp.asarray(R_FINE), jnp.asarray(A_GRID), lv, shp, aim=aim)
                rr[k] = r50(R_FINE, np.asarray(o2["p_det"])[0, :, 0, 0])
            curves[(aim, c)] = rr
            om = green(med[c].omega)
            cg = green(med[c].c)
            k50 = int(np.argmax(rr))
            for j, r in enumerate(r_list):
                kk = int(np.argmax(snr[:, j]))
                sa, sb = closed_form_sstar(r, cg, om)
                interior = 0 < kk < len(s_fine) - 1
                rows.append(dict(aim=aim, c530=c, c_green=round(cg, 4), omega_green=round(om, 4), r=r,
                                 s_star_snr=round(float(s_fine[kk]), 3), interior=int(interior),
                                 snr_at_sstar=float(snr[kk, j]), snr_at_017=float(np.interp(0.17, s_fine, snr[:, j])),
                                 s_cf_A=round(float(sa), 3), s_cf_B=round(float(sb), 3),
                                 s_star_r50=round(float(s_fine[k50]), 3), r50_at_sstar=round(float(rr[k50]), 3)))
    return rows, curves, s_fine


SENS = (("camera.py: linear 8-bit, gate 2 DN", {}, None),
        ("gate 1 DN", dict(c_min_dn=1.0), "linear"),
        ("gate 5 DN", dict(c_min_dn=5.0), "linear"),
        ("no DN gate (SNR only)", dict(c_min_dn=1e-3), "linear"),
        ("BT.709 8-bit, gate 2 DN", {}, "bt709"),
        ("k_struct 0.03", dict(k_struct=0.03), None),
        ("k_struct 0.003", dict(k_struct=0.003), None))


def run_sensitivity(sens=SENS, r_grid=R_FINE, shape="ball", aim="target"):
    """r50 of baseline vs symmetric booms under the camera-model choices that decide whether geometry matters:
    the DN gate (c_min_dn, SWEPT 1-5 in SOURCES), linear vs gamma-encoded quantization, k_struct (SWEPT)."""
    V = {k: v for k, v in variants().items() if v[1]["family"] in ("baseline", "sym")}
    lv = jnp.asarray(LEVELS, jnp.float32)
    rows = []
    for label, kw, quant in sens:
        spec = camera.UW_LOWLIGHT_HD._replace(**{k: jnp.float32(v) for k, v in kw.items()})
        for c in C_GRID:
            base = None
            for name in ["baseline"] + [k for k in V if k != "baseline"]:
                rob, meta = V[name]
                o = eval_caps(rob, jnp.float32(c), jnp.asarray(r_grid), jnp.asarray(A_GRID), lv,
                              jnp.asarray([SHAPES[shape]]), aim=aim, spec=spec, quant=quant)
                pd = np.asarray(o["p_det"])[0, :, 0, :]
                r5 = [r50(r_grid, pd[:, li]) for li in range(len(LEVELS))]
                if name == "baseline":
                    base = r5
                for li, lev in enumerate(LEVELS):
                    rows.append(dict(model=label, c530=c, level=lev, variant=name, s=meta["s"], shape=shape,
                                     aim=aim, r50_det=round(r5[li], 3), gain_det=round(r5[li] / max(base[li], 1e-9), 3)))
    return rows


# ------------------------------------------------------------------------------------------------- outputs
def _write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_atlas(rows, path, aim="target"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = [("sym", "-", "o", "symmetric booms, 2 x 1500 lm"), ("one_matched", "--", "s", "one boom, 3000 lm (same flux & W)"),
            ("vert", ":", "^", "both lamps above camera")]
    cols = plt.cm.viridis(np.linspace(0.0, 0.85, len(C_GRID)))
    fig, ax = plt.subplots(2, len(LEVELS), figsize=(4.6 * len(LEVELS), 7.6), sharex=True, squeeze=False)
    for li, lev in enumerate(LEVELS):
        for mi, metric in enumerate(("r50_det", "r50_id")):
            a = ax[mi, li]
            for ci, c in enumerate(C_GRID):
                for fam, ls, mk, lbl in fams:
                    sel = sorted([r for r in rows if r["family"] == fam and r["aim"] == aim and r["c530"] == c
                                  and r["level"] == lev and r["shape"] == "ball"], key=lambda r: r["s"])
                    a.plot([r["s"] for r in sel], [r[metric] for r in sel], ls, marker=mk, ms=3.5, color=cols[ci],
                           lw=1.4, label=(f"c530 = {c}" if fam == "sym" else None))
                b = [r for r in rows if r["family"] == "baseline" and r["aim"] == aim and r["c530"] == c
                     and r["level"] == lev and r["shape"] == "ball"][0]
                a.plot([0.17], [b[metric]], "x", color="k", ms=7)
            a.grid(alpha=0.3)
            a.set_title(f"lamp level {lev:g}: ball {'detect' if mi == 0 else 'identify shape'} r50", fontsize=10)
            if li == 0:
                a.set_ylabel("50 % range from camera (m)")
            if mi == 1:
                a.set_xlabel("lamp-camera offset s (m)")
    h = [plt.Line2D([], [], color="0.3", ls=ls, marker=mk, label=lbl) for _, ls, mk, lbl in fams]
    h.append(plt.Line2D([], [], color="k", ls="", marker="x", label="BlueROV2 baseline (+-0.17 m)"))
    leg1 = ax[0, 0].legend(fontsize=7, loc="upper left")
    ax[0, 0].add_artist(leg1)
    ax[0, -1].legend(handles=h, fontsize=7, loc="upper right")
    fig.suptitle(f"ROV camera 50 % range vs lamp offset (BR low-light HD + Lumen R2, dark, lamp aim = {aim})", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)


def plot_sstar(srows, curves, s_fine, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = plt.cm.viridis(np.linspace(0.0, 0.85, len(C_GRID)))
    aims = sorted({r["aim"] for r in srows}, key=lambda a: a != "target")
    fig, ax = plt.subplots(1, 1 + len(aims), figsize=(4.8 * (1 + len(aims)), 4.2), squeeze=False)
    for ai, aim in enumerate(aims):
        a = ax[0, ai]
        for ci, c in enumerate(C_GRID):
            sel = [r for r in srows if r["aim"] == aim and r["c530"] == c]
            rr = [r["r"] for r in sel]
            ss = [r["s_star_snr"] if r["interior"] else np.nan for r in sel]   # grid-edge optima not shown
            a.plot(rr, ss, "-o", ms=3.5, color=cols[ci], label=f"c530 = {c}")
            a.plot(rr, [r["s_cf_A"] for r in sel], "--", color=cols[ci], lw=1)
        a.set_xlabel("target range r (m)")
        a.set_ylabel("best symmetric offset s* (m)")
        a.set_title(f"empirical s* (max SNR, solid) vs r/sqrt(3+cr) (dashed)\nlamp aim = {aim}", fontsize=9)
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    a = ax[0, -1]
    for ci, c in enumerate(C_GRID):
        a.plot(s_fine, curves[("target", c)], "-", color=cols[ci], label=f"c530 = {c} (toe-in)")
        if ("parallel", c) in curves:
            a.plot(s_fine, curves[("parallel", c)], ":", color=cols[ci])
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("symmetric lamp offset s (m)")
    a.set_ylabel("ball detect r50 (m), level 1")
    a.set_title("r50 vs s (solid toe-in, dotted parallel)", fontsize=9)
    a.grid(alpha=0.3, which="both")
    a.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)


def plot_sens(rows, path, level=1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(dict.fromkeys(r["model"] for r in rows))
    cols = plt.cm.viridis(np.linspace(0.0, 0.85, len(C_GRID)))
    n = len(models)
    fig, ax = plt.subplots(1, n, figsize=(3.1 * n, 3.6), sharey=True, squeeze=False)
    for mi, m in enumerate(models):
        a = ax[0, mi]
        for ci, c in enumerate(C_GRID):
            sel = sorted([r for r in rows if r["model"] == m and r["c530"] == c and r["level"] == level],
                         key=lambda r: (r["s"], r["variant"] != "baseline"))
            a.plot([r["s"] for r in sel], [r["gain_det"] for r in sel], "-o", ms=3, color=cols[ci],
                   label=f"c530 = {c}")
        a.axhline(1.0, color="0.5", lw=0.8)
        a.set_title(m, fontsize=8)
        a.set_xlabel("offset s (m)")
        a.grid(alpha=0.3)
    ax[0, 0].set_ylabel(f"ball detect r50 / BlueROV2 r50 (level {level:g})")
    ax[0, 0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)


def main():
    res = os.path.join(ROOT, "results")
    os.makedirs(res, exist_ok=True)
    rows = run_atlas()
    _write_csv(os.path.join(res, "arr_rov_lamps.csv"), rows)
    plot_atlas(rows, os.path.join(res, "arr_rov_lamps.png"), aim="target")
    plot_atlas(rows, os.path.join(res, "arr_rov_lamps_parallel.png"), aim="parallel")
    srows, curves, s_fine = run_sstar()
    _write_csv(os.path.join(res, "arr_rov_sstar.csv"), srows)
    plot_sstar(srows, curves, s_fine, os.path.join(res, "arr_rov_sstar.png"))
    sens = run_sensitivity()
    _write_csv(os.path.join(res, "arr_rov_lamps_sens.csv"), sens)
    plot_sens(sens, os.path.join(res, "arr_rov_lamps_sens.png"))
    print("wrote results/arr_rov_lamps.{csv,png}, arr_rov_lamps_parallel.png, arr_rov_sstar.{csv,png}")


if __name__ == "__main__":
    main()
