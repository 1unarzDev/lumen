"""TURBID (milk subset) check of the medium + ambient-imaging model.

Data: TURBID (Duarte et al. 2016 OCEANS; Codevilla et al. 2015 BMVC). Official site amandaduarte.com.br/turbid is
unreachable (DNS, 2026-12-06); images taken from the public GitHub mirror image03-pixel/TURBID-Underwater-Dataset
(Milk/ref.jpg, 2..9.jpg, a10..a19.jpg, b20.jpg; no licence file). Setup (BMVC 2015 sect. 4): 1000 L tank of fresh
water, printed seabed photo on the bottom, two 30 W fluorescent strips OUTSIDE the water (ambient-type light),
GoPro Hero3; whole milk added per Table 1 (5 ml steps to 30 ml, 6, 8, 10 ml steps, last +60 ml: 190 ml total).
Camera-to-print distance is not reported. File -> dose mapping assumed: k.jpg / ak.jpg / bk.jpg = T_{k-1}
(19 turbid images; the 'b' file is the +60 ml step). Milk optics: Narasimhan et al. 2006 (whole milk sigma_t).

Model (ambient / Duntley, the passive part of camera.py): I_k = T_k J + A_k (1 - T_k), T_k = exp(-c_k L_eff), with
c_k = milk sigma_t x dose / 1000 L per band and L_eff the effective path (camera->print + light->print, unknown).
Per image, T_k and A_k are fitted by linear regression of the linearised image on the reference image (block-
averaged 16x16 to suppress forward-scatter blur). Checks: (1) ln T linear in dose (Beer-Lambert regime);
(2) R:G:B ratio of the ln T slopes vs Narasimhan's sigma_t ratios (distance-free); (3) L_eff fitted on G for doses
<= 50 ml, then predicting R, B and the higher doses.

    .venv/bin/python -I tests/phys/check_turbid.py .tmp/data/turbid_milk
"""
from __future__ import annotations

import os
import sys

import numpy as np

DOSE_ML = [5, 10, 15, 20, 25, 30, 36, 42, 50, 58, 66, 74, 82, 90, 100, 110, 120, 130, 190]   # BMVC 2015 Table 1
FILES = [str(k) for k in range(2, 10)] + [f"a{k}" for k in range(10, 20)] + ["b20"]
TANK_L = 1000.0


def load(path, block=16):
    from PIL import Image
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
    lin = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)     # sRGB -> linear
    h, w = (lin.shape[0] // block) * block, (lin.shape[1] // block) * block
    return lin[:h, :w].reshape(h // block, block, w // block, block, 3).mean(axis=(1, 3))


def fit_TA(J, I):
    """Per band least squares I = T J + K (K = A (1 - T))."""
    T, K, r2 = [], [], []
    for b in range(3):
        x, y = J[..., b].ravel(), I[..., b].ravel()
        X = np.c_[x, np.ones_like(x)]
        (t, k), res, *_ = np.linalg.lstsq(X, y, rcond=None)
        T.append(t); K.append(k)
        r2.append(1 - res[0] / np.sum((y - y.mean()) ** 2) if res.size else np.nan)
    return np.array(T), np.array(K), np.array(r2)


def main(data_dir):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from lumen.phys import medium as M
    J = load(os.path.join(data_dir, "ref.jpg"))
    rows = []
    for f, ml in zip(FILES, DOSE_ML):
        I = load(os.path.join(data_dir, f + ".jpg"))
        T, K, r2 = fit_TA(J, I)
        rows.append((ml, T, K, r2))
    dose = np.array([r[0] for r in rows], float)
    T = np.array([r[1] for r in rows])
    lnT = np.log(np.clip(T, 1e-4, None))
    conc = dose / TANK_L                                       # ml per litre
    c_milk = np.outer(conc, M.MILK_SIGMA_T)                    # 1/m per band R, G, B
    print("dose_ml  T_R    T_G    T_B    fitR2_G   c_G(pred,1/m)")
    for (ml, t, k, r2), cg in zip(rows, c_milk[:, 1]):
        print(f"{ml:6.0f}  {t[0]:.3f}  {t[1]:.3f}  {t[2]:.3f}  {r2[1]:.3f}    {cg:.3f}")
    low = dose <= 50
    slopes = np.array([np.polyfit(c_milk[low, b], lnT[low, b], 1)[0] for b in range(3)])  # = -L_eff per band
    L_eff = -slopes
    lin_r2 = []
    for b in range(3):
        p = np.polyfit(dose[low], lnT[low, b], 1)
        pred = np.polyval(p, dose[low])
        lin_r2.append(1 - np.sum((lnT[low, b] - pred) ** 2) / np.sum((lnT[low, b] - lnT[low, b].mean()) ** 2))
    meas_ratio = np.array([np.polyfit(dose[low], lnT[low, b], 1)[0] for b in range(3)])
    meas_ratio = meas_ratio / meas_ratio[1]
    pred_ratio = M.MILK_SIGMA_T / M.MILK_SIGMA_T[1]
    print(f"\nlinearity of ln T vs dose (<= 50 ml) R^2 per band: {np.round(lin_r2, 3)}")
    print(f"ln T slope ratio R:G:B measured {np.round(meas_ratio, 3)} vs Narasimhan sigma_t {np.round(pred_ratio, 3)}")
    print(f"L_eff fitted per band (m): {np.round(L_eff, 3)}")
    Lg = L_eff[1]
    pred_T = np.exp(-c_milk * Lg)
    err = (np.log(np.clip(T, 1e-4, None)) - np.log(pred_T))
    print(f"using L_eff(G) = {Lg:.3f} m for all bands and doses: ln T residual by dose (R, G, B):")
    for ml, e in zip(dose, err):
        print(f"  {ml:5.0f} ml  {e[0]:+.3f} {e[1]:+.3f} {e[2]:+.3f}")
    return dict(L_eff=L_eff, meas_ratio=meas_ratio, pred_ratio=pred_ratio, lin_r2=lin_r2, T=T, dose=dose)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".tmp/data/turbid_milk")
