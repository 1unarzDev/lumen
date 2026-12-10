r"""T0 -- mechanism completeness under the F0 model (statement, proof of the domination part, escape bounds).

STATEMENT (F0 model: flux-conserving beams, shot-limited Poisson noise, single scattering, LOS occlusion for
every modality, robots occupy free cells, equal mobility unless the domain YAML says otherwise)

  Hardware-monotonicity (M): adding a light, camera or sensor to any robot, at any time, never lowers any
  detection probability (and so never raises TTF under an optimal policy).

  T0(a) [equal count; PROVED, trivial superset]. Under (M), a team of m all-capability robots following the
  trajectories of ANY team of m robots reproduces every light, camera and sensor at the same place and time
  and adds more; TTF(all-capability) <= TTF(any team). (= LIT_D C2(a); control K5/K13.)

  T0(b) [equal count, nearest-position form; PROVED; holds with occlusion]. If detection of y by light l and
  camera c requires LOS(p_l, y), LOS(p_c, y) and F(r_l, r_c) >= tau with F non-increasing in both ranges, then
  the combo at whichever of p_l, p_c is nearer to y detects y:  F(r_min, r_min) >= F(r_l, r_c), and LOS holds
  because both positions have it. So the separated pair's detection set is contained in the union of the two
  combos' sets (even ONE combo suffices per event). This covers the unresolved law e^{-s(rl+rc)}/(rl^2 rc^2)
  and the resolved/Johnson-saturated law e^{-s(rl+rc)}/rl^2 -- i.e. T10's "move the light, not the camera"
  asymmetry gives NO equal-count team gain; it only re-labels which robot should be close, so its team value
  is pure cost (cheap lamps). MC check: t11_mc.check_domination -> 0 violations.

  T0(c) [equal $; derived]. At budget B, TTF ratio G = TTF(best all-capability team)/TTF(best team) can exceed 1
  only through an escape below. In the sweep-limited (fluid) regime G = k_hom / k_het with the $-weighted route
  coefficients of t12 (LP vertex); with no escape except cost, G <= max_type c_hom / c_type (the cheapest
  useful body), and G -> min(c_C, c_SC)/c_S in heavily occluded clutter (all sweep widths compressed equally).

ESCAPE MECHANISMS (each violates (M), or prices hardware), with gain bounds
  E1 cost / mass / endurance  [derived]: G <= c_hom / c_useful_min (bodies);  exact fluid value from t12.
  E2 backscatter (extra light inside the camera's ray adds B; violates M)  [derived bound]:
       a separated pair can at best remove B, so its detection set is inside that of a HYPOTHETICAL
       backscatter-free combo at the nearer position (T0(b) applied to the B=0 model). Hence
       G_bs <= (r_combo^{B=0}(sigma) / r_combo^{B}(sigma))^d,  d = 1 sweep-limited, d = 2 static/area-limited.
       MC check: check_domination(backscatter=True) -> violations of T0(b) > 0 but 0 violations of this bound.
  E3 glare / flare from a teammate light in FOV (violates M): same form, G <= (r^{no glare}/r^{glare})^d; sign
       is AGAINST separation (lights in view hurt), so it caps E2.
  E4 retroreflective targets: (M) holds and the retro lobe favours co-location: G_sep <= 1 (sign flip, K8).
  E5 shape observability (normals need a light-view angle alpha; info ~ sin^2 alpha) [sketch]: a combo emulates
       the pair by moving between two vantages; G_shape <= 1 + t_move(s)/t_dwell, s = required baseline.
  E6 mobility / size asymmetry (a type is faster or fits gaps others cannot) [derived]: G <= v_fast / v_slow in
       sweep-limited regimes; unbounded for cells reachable only by the small type (window index).
  E7 occlusion  [proved, by T0(b)]: LOS is a property of position, so occlusion alone gives NO equal-count gain.
       At equal $ it acts only via E1 (more cheap bodies when search is sweep-limited) and by compressing
       range advantages (t11 O3).  It is NOT an independent escape in F0.
  E8 modality complementarity (sonar sees through turbidity, camera confirms)  [derived]: an SC robot is a
       superset (M holds), so heterogeneous gain = E1 "idle capability" cost only: t12 rule
       c_SC(1/(W_S v) + rho h_c) > c_S/(W_S v) + c_C rho h.
  E9 mutual occlusion / acoustic interference between teammates (violates M; hurts big homogeneous teams):
       not modelled in F0 (robots are transparent) -- flagged.

COMPLETENESS CLAIM (conjecture for the full LVT-POMDP; theorem for F0's sensing model): every equal-$ gain of a
heterogeneous team over the best all-capability team in F0 is attributable to E1, E2, E3 (negative), E6 and
E8-as-E1; E4 only flips signs, E5 is task-specific, E7 is not independent. MVE-0 test: freeze each escape
(set equal costs; B=0; equal speeds) and check that G <= 1 + noise in every cell (K5/K13 generalised).
"""
from __future__ import annotations

import math

from scipy.optimize import brentq


def gain_bound_cost(c_hom: float, c_useful_min: float) -> float:
    """E1: upper bound on equal-$ TTF gain from cheaper useful bodies."""
    return c_hom / c_useful_min


def combo_range(sigma: float, r0: float, b: float = 0.0, s0: float = 0.3) -> float:
    """Toy co-located range with backscatter: shot-limited SNR^2 ~ S^2/(S+B) >= S0 (clear-range threshold),
    S = e^{-2 sigma r}/r^2 (resolved), B = b*sigma/s0 (co-located single-scatter floor ~ sigma/s0).
    b = 0 gives the backscatter-free range. Units: m, 1/m. Returns r with SNR(r) = SNR(r0, sigma=0)."""
    S0 = 1.0 / r0**2
    thr = S0  # SNR^2 threshold equals clear-water SNR^2 at r0 with B=0
    B = b * sigma / s0

    def f(r):
        S = math.exp(-2 * sigma * r) / r**2
        return S * S / (S + B) - thr

    lo, hi = 1e-3, r0
    if f(hi) >= 0:
        return hi
    if f(lo) < 0:
        return 0.0
    return brentq(f, lo, hi)


def gain_bound_backscatter(sigma: float, r0: float, b: float, s0: float = 0.3, d: int = 1) -> float:
    """E2: G_bs <= (r_combo^{B=0}/r_combo^{B})^d."""
    r_nb = combo_range(sigma, r0, 0.0, s0)
    r_b = combo_range(sigma, r0, b, s0)
    return (r_nb / r_b) ** d if r_b > 0 else math.inf


def gain_bound_mobility(v_fast: float, v_slow: float) -> float:
    """E6 (sweep-limited)."""
    return v_fast / v_slow


def gain_bound_shape(t_move: float, t_dwell: float) -> float:
    """E5 (sketch)."""
    return 1.0 + t_move / t_dwell


ESCAPES = [
    dict(id="E1", name="cost/mass/endurance", violates_M=False, bound="c_hom/c_useful_min; exact: t12 route LP",
         status="derived"),
    dict(id="E2", name="backscatter", violates_M=True, bound="(r_combo^{B=0}/r_combo^{B})^d", status="derived"),
    dict(id="E3", name="glare/flare", violates_M=True, bound="(r^{no glare}/r^{glare})^d, against separation",
         status="derived"),
    dict(id="E4", name="retroreflective", violates_M=False, bound="G_sep <= 1", status="known (K8)"),
    dict(id="E5", name="shape observability", violates_M=False, bound="1 + t_move/t_dwell", status="sketch"),
    dict(id="E6", name="mobility/size asymmetry", violates_M=False, bound="v_fast/v_slow; window index",
         status="derived"),
    dict(id="E7", name="occlusion (LOS)", violates_M=False, bound="none at equal count (T0(b)); via E1 at equal $",
         status="proved"),
    dict(id="E8", name="modality complementarity", violates_M=False, bound="E1 idle-capability rule (t12)",
         status="derived"),
    dict(id="E9", name="mutual occlusion/interference", violates_M=True, bound="not in F0", status="conjecture"),
]
