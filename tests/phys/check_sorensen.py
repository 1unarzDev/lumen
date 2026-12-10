"""Does 'about 50 % lamp power beats 100 %' (Sorensen et al. 2023, Sensors 23:6575) emerge from the camera model?

Their geometry (PMC10384515): 1.8 x 2.6 m pool, tap water + kaolin at 0.31 / 1.03 / 2.11 / 5.99 FTU (Aanderaa 4296),
Intel RealSense D435i in a transparent container (stereo imagers OV9282: 1280x800, 3 um, global shutter, 10-bit),
'4 pcs. LED lights' on the frame exterior (model, flux and positions NOT reported), light levels 25/50/75/100 %,
ISO 12233 eSFR chart at 0.43-2.0 m, darkened lab. The '50 % optimal' statement is illustrated at 1.03 m; exposure
settings are not reported (RealSense default: auto-exposure on).

Unknowns are swept, not tuned: lamp flux per unit (Lumen 1500 lm x {0.25, 1, 4}), lamp offset from the camera
{0.15, 0.3, 0.5} m, k_struct {0.003, 0.01, 0.03}. Metric: chart edge SNR in a 7x7 stereo matching window (white 0.8
vs black 0.05 patches; the texture stereo needs), computed from the capability model's own exposure and noise.

    XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.25 .venv/bin/python tests/phys/check_sorensen.py
"""
from __future__ import annotations

import itertools
import math
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.25")

import jax
import jax.numpy as jnp
import numpy as np

from lumen.core.types import SensorPose, TargetPhys
from lumen.phys import camera as C
from lumen.phys import lamp as LP
from lumen.phys import medium as M

f32 = jnp.float32
D435_IR = C.make_spec(pixel_um=3.0, n_h=1280, n_v=800, focal_mm=1.93, f_number=2.0, qe=C.QE_IMX462,
                      fw_e=12000.0, out_bits=10, read_e=2.0, fps=30.0, t_min=2e-5, t_max=1 / 30, g_max=16.0,
                      power_w=3.5, flat_port=1.0, tau=0.9 * 0.92, cfa=(1 / 3, 1 / 3, 1 / 3))
# focal 1.93 mm: D435 depth module (Intel datasheet); f/2.0, FW, read noise, gain range: ASSUMED (OV9282 values not
# published by OmniVision). Mono sensor modelled as three equal bands.
FTU = (0.31, 1.03, 2.11, 5.99)
LEVELS = (0.25, 0.5, 0.75, 1.0)
DISTS = (0.53, 1.03, 1.4, 2.0)


def chart(rho):
    return TargetPhys(f32(0.40), f32(0.225), jnp.full(3, rho, f32), f32(0.3), f32(0.0), f32(0.0), f32(0.0),
                      jnp.int32(0), jnp.int32(0), jnp.int32(0))


def lamps(level, off, flux_scale):
    pos = jnp.array([[0, off, off * 0.6], [0, -off, off * 0.6], [0, off, -off * 0.6], [0, -off, -off * 0.6]], f32)
    spec = LP.LUMEN_R2._replace(flux_lm_max=f32(1500.0 * flux_scale))
    return LP.lights_from(LP.stack([spec] * 4), pos, jnp.tile(jnp.array([[1.0, 0, 0]], f32), (4, 1)),
                          jnp.full(4, level), jnp.ones(4), jnp.zeros(4, jnp.int32), jnp.ones(4))


@jax.jit
def edge_snr(spec, lights, r, med):
    pose = SensorPose(jnp.zeros(3, f32), jnp.eye(3, dtype=f32))
    x = jnp.array([r, 0.0, 0.0], f32)
    vis = jnp.ones(4, f32)
    _, dw = C.capability(spec, pose, lights, vis, x, chart(0.8), med, return_diag=True)
    # black patch under the SAME exposure: the white run's AE meters the brightest region of the frame
    _, dk = C.capability(spec._replace(ae_manual=f32(1.0), t_fixed=dw["t"], g_fixed=dw["gain"]), pose, lights,
                         vis, x, chart(0.05), med, return_diag=True)
    e_sat = spec.fw_e / dw["gain"]
    ew = jnp.minimum(dw["e_t"], e_sat)
    ek = jnp.minimum(dk["e_t"], e_sat)
    var = ew + spec.read_e ** 2 + (e_sat / 2 ** spec.out_bits) ** 2 / 12 + (spec.prnu * ew) ** 2
    nwin = 49.0 / 3.0
    snr_b = (ew - ek) * jnp.sqrt(nwin) / jnp.sqrt(var + nwin * (spec.k_struct * dw["e_b"]) ** 2)
    contrast = (ew - ek) / jnp.maximum(ew + ek, 1e-9)
    return jnp.sqrt(jnp.sum(snr_b ** 2)), jnp.mean(contrast), dw["t"], dw["gain"], jnp.max(dw["clip"])


def run(manual=False):
    rows = []
    for ftu in FTU:
        med = M.water_from_turbidity(ftu)
        for r, fs, off, ks in itertools.product(DISTS, (0.25, 1.0, 4.0), (0.15, 0.3, 0.5), (0.003, 0.01, 0.03)):
            spec = D435_IR._replace(k_struct=f32(ks))
            if manual:   # fixed exposure chosen by the AE at 50 % power (the operator sets it once)
                _, _, t50, g50, _ = edge_snr(spec, lamps(0.5, off, fs), r, med)
                spec = spec._replace(ae_manual=f32(1.0), t_fixed=t50, g_fixed=g50)
            out = [edge_snr(spec, lamps(lv, off, fs), r, med) for lv in LEVELS]
            snr = [float(o[0]) for o in out]
            rows.append(dict(ftu=ftu, r=r, flux=fs, off=off, ks=ks, snr=snr, best=LEVELS[int(np.argmax(snr))],
                             t=[float(o[2]) for o in out], g=[float(o[3]) for o in out],
                             clip=[float(o[4]) for o in out], con=[float(o[1]) for o in out]))
    return rows


def summarize(rows, label):
    print(f"\n=== {label} ===")
    for ftu in FTU:
        for r in DISTS:
            sel = [x for x in rows if x["ftu"] == ftu and x["r"] == r]
            ratio = np.array([x["snr"][1] / max(x["snr"][3], 1e-9) for x in sel])
            n50 = sum(1 for x in sel if x["best"] == 0.5)
            lo = sum(1 for x in sel if x["snr"][3] < 0.97 * max(x["snr"]))
            base = [x for x in sel if x["flux"] == 1.0 and x["off"] == 0.3 and x["ks"] == 0.01][0]
            print(f"FTU {ftu:4.2f} r {r:4.2f}: SNR(50%)/SNR(100%) median {np.median(ratio):.3f} "
                  f"[{ratio.min():.3f}, {ratio.max():.3f}]; 100% worse than best by >3% in {lo}/{len(sel)}; "
                  f"nominal SNR {['%.1f' % s for s in base['snr']]} t {['%.1e' % t for t in base['t']]} "
                  f"g {['%.1f' % g for g in base['g']]} clip {base['clip']} C {base['con'][3]:.3f}")


if __name__ == "__main__":
    summarize(run(False), "auto-exposure (brightest significant region at 0.8 FS)")
    summarize(run(True), "fixed exposure set by AE at 50 % power")
