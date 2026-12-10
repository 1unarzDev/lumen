r"""H6 composition proxy: one rule combining T2 (pair counting), T12 (detect-confirm routes) and T11 (occlusion
compression) into a predicted optimal composition CLASS at fixed $.   STATUS: sketch (derived pieces, the
combination rule itself is a conjecture to be tested by H6).

RULE (sweep/travel-limited regime, fluid LP => the optimum is a pure "production route"; LIT_D C2 / T2(b) dense
pair-count regime handled separately):

  1. Regime test (T2).  nu = N_team * pi r_pair^2 / A  (how many pair footprints tile the map).
     nu >= ~1 and open (OI(r_pair) small): DENSE -- any light can serve any camera, coverage ~ n_L n_C:
        T2(b) (Washburn & Karatas; known): specialists win iff (u+v-c0)^2 >= 4uv, optimum n_C/n_L = u/v.
     otherwise: RANGE-LIMITED -- useful pairs ~ min(n_L, n_C), pairs must co-travel (T2(c), derived sketch):
        specialist pair route k_pair = (c_L + c_C) / (W_pair v),  combo route k_LC = c_LC / (W_LC v),
        with W_pair <= W_LC * G_bs (T0 E2 bound), so pairs win only if G_bs > (c_L + c_C)/c_LC.
  2. Detect/confirm routes (T12): k_split, k_combo(SC), k_conly(LC sweeping) with occluded widths.
  3. Occlusion (T11): every width W(r) -> sweep_width(r, mu); a one-camera-many-lamps route additionally
     needs camera LOS to each lamp patch (multiply by 1 - OI(r_pair, mu)) and its group swath is capped by
     the camera's resolving range: W_group = min(m W(r_pair), W(r_cam_max)) -- by T0(b) a lamp's patch is
     never larger than a combo's at the lamp position, so the lamp route can only win through E1 (cost)
     or E2 (backscatter, r_pair > r_LC).
  4. Class = argmin of k over routes, mapped to H6's classes:
        all-combination  <- LC camera-only sweep, SC combo, LC combo
        mixed            <- S + C split (detectors + confirmers)
        specialist-rich  <- L + C pairs, 1 camera + m lamps
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

from .t11_occlusion import sweep_width, occlusion_index_mu
from .t12_detect_confirm import DCParams, route_coefficients

CLASS_OF = {"c_only": "all-combination", "combo": "all-combination", "lc_combo": "all-combination",
            "split": "mixed", "lc_pair": "specialist-rich", "lamps": "specialist-rich"}


@dataclass
class LightCamParams:
    c_L: float = 2500.0       # lamp robot (platform + nav + light)
    c_LC: float = 4500.0      # camera + light robot
    c_Cam: float = 4000.0     # camera-only robot (no light)
    r_LC: float = 3.0         # combo detection range in this medium (with own backscatter)
    r_pair: float = 3.6       # separated pair camera range when the lamp is near the target (<= G_bs * r_LC)
    m_lamps: int = 3          # lamps served by one camera in the lamp route
    r_cam_max: float | None = None  # farthest range at which the camera resolves a well-lit target (default r_pair)


def composition_proxy(dc: DCParams, lc: LightCamParams, r_S: float, mu: float, n_team: int | None = None) -> dict:
    """Predicted class and route coefficients ($ * s / m^2). dc.r_C is the confirm range in this medium."""
    pp = DCParams(**{**asdict(dc), "W_S": sweep_width(r_S, mu)})
    k = route_coefficients(pp)
    k["c_only"] = dc.c_C / (sweep_width(dc.r_C, mu) * dc.vc())
    W_LC = sweep_width(lc.r_LC, mu)
    W_pair = sweep_width(lc.r_pair, mu)
    k["lc_combo"] = lc.c_LC / (W_LC * dc.vc())
    k["lc_pair"] = (lc.c_L + lc.c_Cam) / (W_pair * dc.vc())
    vis = 1.0 - occlusion_index_mu(lc.r_pair, mu)
    # lamp patches must lie inside the camera's resolving range: group swath <= W(r_cam_max)
    W_group = min(lc.m_lamps * W_pair, sweep_width(lc.r_cam_max or lc.r_pair, mu)) * vis
    k["lamps"] = (lc.c_Cam + lc.m_lamps * lc.c_L) / (W_group * dc.vc())
    n_team = n_team or int(dc.B // lc.c_LC)
    nu = n_team * math.pi * lc.r_pair**2 / dc.A
    regime = "dense" if (nu >= 1.0 and occlusion_index_mu(lc.r_pair, mu) < 0.2) else "range-limited"
    if regime == "dense":
        # T2(b): pair-count proxy; specialists favoured iff (u+v-c0)^2 >= 4uv. Approximate c0 by c_L+c_Cam-c_LC.
        u, v = lc.c_L, lc.c_Cam
        c0 = u + v - lc.c_LC
        spec = (u + v - c0) ** 2 >= 4 * u * v
        cls = "specialist-rich" if spec else "all-combination"
        return {"class": cls, "regime": regime, "nu": nu, "k": k}
    route = min(k, key=k.get)
    return {"class": CLASS_OF[route], "route": route, "regime": regime, "nu": nu, "k": k}
