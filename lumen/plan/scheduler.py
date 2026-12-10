"""The lumen scheduler (SYSTEM.md D8, D9): batched lookahead over macro-action sequences on capability tables.

Decision every epoch. Candidates: goals = frontiers, undetected-intensity peaks, standoff points of tracks that need
identity/existence/localization, hold-and-scan, previous goal; x gaze mode (look along travel | look at the goal's
object | sweep when holding) x lamp level (tables.LEVELS); depth 2 (second segment from a short goal list, same gaze
and level). Each sequence is rolled forward with expected-belief updates on a coarse planning grid:
  undetected intensity  lam <- lam (1 - pD_mix)   ; the removed mass becomes a per-cell pool of discovered targets
  discovered pool        identity evidence (log-odds of the MAP class being right) += pD * KL(look)
  tracks                 miss factor m <- m (1 - pD); identity evidence += pD * KL; position variance grows / shrinks
and scored by the integral of Q_hat (the belief's own expected class-aware DetA: E[TP] / (E[TP] + E[FN] + E[FP]),
with the same reporting rule as the picture) minus mu * energy, mu = the battery's dual price (0 unless energy binds).
No hand-set weights: Q_hat is the scored metric's own estimate (D8).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..belief import model as BM
from ..belief import pmb
from ..platform.robot import NL, Command
from ..world import catalog as C
from ..world.raycast import ray_pclear
from . import macro, nav
from . import tables as TB

KS, KC = C.N_SHAPE, C.N_COLOUR


class SchedParams(NamedTuple):
    speed: float = 0.7
    seg_max_s: float = 30.0
    n_pts: int = 8
    k_front: int = 8
    k_lam: int = 8
    k_trk: int = 8
    k_second: int = 6
    report_rq: float = 0.35     # picture reporting rule on r * q (must match pmb picture threshold for this method)
    report_tau: float = 0.0     # > 0: report indicator -> sigmoid((rq - thr) / tau), the probability future evidence
                                #   carries the track over the threshold (a hard step gives no gradient when none can)
    pool: int = 2               # planning grid = intensity grid pooled by this factor
    d0: float = 3.0
    temp: float = 0.5           # Gumbel temperature for candidate diversity
    commit: float = 0.15        # relative margin a new plan must beat the current macro-action's continuation by
    obj: int = 0                # 0 = Q_hat (lumen); 1 = expected mean-square GOSPA (Hernandez et al. TAES 2023 baseline)
    fixed_level: int = -1       # >= 0: lamp level index fixed (no light control); -1: level is a decision
    gospa_c: float = 3.0        # GOSPA cut-off c (m) for obj = 1 (= d0 of the scored metric)
    look_m: bool = True         # rollout points count the sensor looks they stand for (False: old 1 look/point)
    sticky_arrived: bool = False  # True: old behaviour, an arrived goal keeps the commitment margin
    gaze_free: bool = True      # False (ablation): the camera looks along the heading (no gaze decision)
    depth2: bool = True         # False (ablation, myopic): score the first macro-action only
    # --- 2026-12-06 method sprint (each False/0 = the behaviour before; compare.method turns them on for lumen) ---
    report_match: bool = False  # True: Q-hat reports a track by the picture's own rule (pmb.picture: r >= pic_r and
                                #   r * q_class >= pic_rq). Before: r * q_class * q_loc >= report_rq (0.35 vs 0.2 in the
                                #   picture), so the planner counted reported tracks as missed and over-paid for identity
    pic_r: float = 0.5          # = BeliefCfg.report_r of this method's picture (set by compare.method)
    pic_rq: float = 0.2         # = BeliefCfg.report_rq
    score_form: int = 0         # 0: mean Q-hat uplift over the sequence's own duration, minus mu * energy / T (before)
                                # 1: anytime index: persistent Q-hat gain / sequence cost on the headline's own clock,
                                #    cost = T / t_max + w_energy * E / e_ref (+ E / E_left when the battery binds).
                                #    Ordering jobs by gain / duration maximises the area under Q(t) (Smith 1956, WSPT);
                                #    the headline integrates Q over time AND energy (auc + auc_e), so a sequence's
                                #    duration is measured on both axes, each normalised as the metric normalises it
    w_energy: float = 1.0       # weight of the energy axis in the cost (1 = auc and auc_e count equally; swept 0-2)
    e_ref: float = 0.0          # Wh, the energy axis of the headline (batch.E_BUDGET); 0 -> battery capacity
    standoff_time: bool = False  # True: a track's standoff is the range minimising the expected time to identify it
                                #   (travel saved r / v against the looks needed: L / (pD KL per look x looks/s), from
                                #   the robot's own camera table, both attributes); False: argmax of single-look
                                #   pD x p_shape (1.5 m on the ASV night camera, where 3-6 m identifies sooner)
    id_q: float = 0.9           # MAP-class probability counted as identified for standoff_time (SOURCES: swept 0.8-0.95)
    # --- planner = filter (predcheck, lead 2026-12-06: rollout pD 1.8x the filter's, predicted Q gain 5-40x realised) ---
    exec_gaze: bool = False     # True: one gaze model for rollout and execution (gaze_point). Travel looks ahead along
                                #   the path at the camera's detection-weighted range on the seabed / waterline, interest
                                #   looks at the object (a track's believed depth), hold sweeps at the vehicle's yaw rate
                                #   (ROV) or keeps its heading (ASV, fixed camera). The rollout points each sensor where
                                #   the hardware will (pan/tilt limits; a fixed camera looks along the hull) and uses the
                                #   filter's pD: table lower envelope x vertical-FOV factor (tables.vfov_factor) at the
                                #   elevation the gimbal reaches, clipped at pd_max. Before: tilt to every target, a 360
                                #   deg sweep in 8 s while the executed gaze was fixed, and a goal < 1 m away replaced the
                                #   gaze by a level look 10 m ahead (camera-only ROVs parked)
    exec_motion: bool = False   # True: rollout positions follow the hull's turn-rate and acceleration limits from the
                                #   current heading and speed (an ASV turns before it makes way; both accelerate at a_max).
                                #   Before: straight line at commanded speed from t = 0 (ASV 7.1 m predicted vs 4.2 m
                                #   realised per 4 s epoch)
    roll_predict: bool = False  # True: the rollout applies the filter's predict step per point (pmb.predict: lam
                                #   diffuses at move_speed, births at birth_rate), so cleared cells refill as in the filter
    id_mix: bool = False        # True: a track's expected identity evidence is weighted by P(its MAP class is the
                                #   true one) = sigma(tl): a report of the true class raises the MAP's log-odds only
                                #   when the MAP is right; when it is wrong the MAP first loses evidence until the true
                                #   class overtakes (first-order expectation over the track's class belief). Before:
                                #   every look added the full KL to the MAP's log-odds, which over-predicted the
                                #   identification of unidentified real tracks ~2x (shape) / ~3x (colour) vs the filter
                                #   (qdec, ASV 6 seeds) and the planner's Q-hat gain ~4.5x (predcheck)
    e_price: float = 0.0        # score_form 0: energy priced always (weight of auc_e vs auc; 1 = the headline's equal
                                #   weighting; see energy_price), so at equal predicted gain the lower lamp level / speed
                                #   wins. 0 = old (energy priced only through mu when the battery binds)
    hold_keep: bool = False     # True: an ASV hold (or a goal already within 1 m) is commanded as speed 0 toward a point
                                #   10 m ahead on the current heading, so the hull keeps its heading as the rollout
                                #   assumes. Before: goal = the robot's own position; robot.step yaws an ASV to its goal,
                                #   so a hold turned the hull (and the fixed camera) to atan2(0, 0) = east, or back
                                #   toward the hold point once the boat glided past it
    nav_q: bool = False         # True (dead-reckoning hulls): the picture's true-frame localisation includes the robot's
                                #   expected nav drift, var = nav_drift^2 x sum(step^2) (platform.robot.step's random
                                #   walk: per-step std nav_drift x step length), which grows with speed x distance; the
                                #   rollout adds nav_drift^2 dt v per metre moved, so long fast transits cost picture
                                #   quality as they do in the score (ROV |nav err| rms 0.80 m lumen vs 0.43 m stack,
                                #   model 0.81 / 0.44; d0 = 1.5 m). Looks do not reduce it (pmb: ck omits frame drift)
    roll_beam: bool = False     # with exec_gaze: the rollout's pD is the filter's after the 2026-12-06 robot-model fix
                                #   (pmb._tab_caps / lam_pd): the in-beam table (tables.beam_view, linear in range when
                                #   it exists) x the sensor-frame vertical-FOV gate (tables.vfov_gate) at the rollout
                                #   pose's boresight, and a track's pD mixes the grey / black colour modes by its own
                                #   P(black). Before: the seabed-gated table's lower envelope x the old world-frame soft
                                #   factor (tables.vfov_factor), i.e. the beam applied twice with the geometry the
                                #   model fix replaced in the filter
    roll_mart: bool = False     # True: identity value as a Bayesian expects it. Under the track's own belief the posterior
                                #   class probability is a martingale, so looks do not move its mean; the predictive of
                                #   the class log-odds after the planned looks is Gaussian, variance = 2 x expected
                                #   evidence (sum pD x KL; LLR walk), mean scaled so E[q] stays q now (probit
                                #   approximation of the logistic-normal mean), and a look is worth the expected change of
                                #   q x report(q) over it (qhat_terms, Gauss-Hermite). A track at q 0.98 gains ~0; one
                                #   near the report threshold gains most; holds use the same form. The discovered
                                #   pool keeps the old form (roll_mart_pool). Before: deterministic log-odds growth by
                                #   KL x pD (id_mix: x sigma(l)), which over-predicted identification 2.5-3x (qdec)
    roll_ball: bool = False     # True: a track's expected per-report evidence (p_shape / p_colour KL) and fix noise use the
                                #   table row the filter applies to every detection (BALL at the point, pmb.update_sensor
                                #   cap_d), so planner and filter agree by construction. False: the track's MAP-shape row
    roll_mart_pool: bool = False  # with roll_mart: the discovered pool too (mean at the class prior); see qhat_terms
    roll_colour: bool = True    # with roll_beam: the per-track colour-mode part (False: the table's colour-prior pD,
                                #   in-beam table and sensor-frame gate only; isolates the two parts of roll_beam)
    pd_max: float = 0.95        # = BeliefCfg.pd_max (the filter's per-look pD ceiling), used with exec_gaze
    epoch_s: float = 4.0        # executed window per decision (EpisodeCfg.epoch_steps x dt): hold sweep per epoch
    speed_opts: tuple = ()      # speed fractions of v_max the planner may choose per sequence (() = fixed sp.speed).
                                #   Detection pays per look (m looks per rollout point) and propulsion grows as v^3, so
                                #   the speed at which a look is worth its energy is a decision, not a constant
    # --- cue-and-identify (detect far, identify near; owner 12-06). False = the behaviour before ---
    view_cands: bool = False    # True: each track candidate's identification pose comes from the robot's own camera
                                #   table for THAT track: its MAP shape's row and the evidence it still needs (looks to
                                #   take both attributes from their current log-odds to id_q), standoff = the range
                                #   minimising time-to-identify minus travel saved (view_poses). Plus a pass-by pose for
                                #   the k_view most needed tracks: the same range, lateral to the approach line on the
                                #   side of the next frontier sample, so a close look can be taken on the way out
                                #   (pass_by).
                                #   False: one nominal-ball standoff for every track, on the robot's side
    k_view: int = 4             # tracks that also get a pass-by pose (view_cands + pass_by) / a transit look
    pass_by: bool = False       # with view_cands: also propose the pass-by poses. Only sound where the rollout knows the
                                #   camera cannot look sideways from a fixed hull mount (exec_gaze), else it promises
                                #   looks at the track during the lateral transit that a fixed ASV camera never takes
    revisit: bool = False       # True: the track-candidate need proxy also counts a track's expected localisation loss
                                #   by the time the robot could reach it (r x q_class x (1 - q_loc at arrival), variance
                                #   grown by the track's velocity variance), so identified tracks drifting off their
                                #   believed position (moving targets) are proposed for a re-look; the rollout's own
                                #   Q-hat (which has q_loc) decides. False: need = r (1 - q_class) + r (1 - r)
    transit_look: bool = False  # True (vehicles whose camera can look off the path: ROV, which yaws to its gaze while
                                #   translating): extra candidates "go to frontier j while the camera watches track j"
                                #   (k_view pairs), so a contact can be confirmed without a detour. False: a frontier
                                #   goal always looks along the path
    roll_motion: bool = False   # True: rollout tracks move as the filter predicts them (pmb.predict: OU velocity, tau =
                                #   v_decay_tau). Per rollout point the track mean advances along its velocity estimate
                                #   (tr.x[:, 2:4]; x += v tau (1 - a), v *= a, a = exp(-dt / tau)) and each class
                                #   hypothesis's (pos var, pos-vel cov, vel var) follows the filter's OU model over the
                                #   elapsed step, discretised exactly (roll_motion_step; with c = q = 0, tau -> inf:
                                #   p0 + vv t_k^2); position fixes update all three (as pmb._ck_update); a track's
                                #   interest / gaze point is its predicted mean at look time. False (before): each point
                                #   added vv dt^2 with the step dt (variance growth vv T^2 / n over n points, ~n x too
                                #   little) and track means stood still
    roll_mean: bool = True      # with roll_motion: False keeps track means (and gaze points) at the plan-time estimate and
                                #   only grows the variance (predcheck loc forecast, ASV 6 seeds: extrapolating the
                                #   filter's velocity estimate 20-40 s gave larger errors than the fixed mean)
    blur_roll: bool = False     # True (with exec_gaze; blur-aware tables, TB.blur_aware): a rollout look is scored at the
                                #   camera rotation rate its executed motion implies: the hull (ASV: and its fixed
                                #   camera; ROV: yawing to its gaze) turns at its yaw-rate limit for |d psi| / yaw_rate of
                                #   the point's dt, so the point's table is (1 - f) x table(0) + f x table(yaw_rate),
                                #   f = clip(|d psi| / (yaw_rate dt), 0, 1); a hold or a straight leg scores at rate ~0.
                                #   False: every look at the nominal rate (no turn, no slew: the tables before)


def _rep_shape(pb, sp):
    """Table row of a track's per-report model (p_shape, p_colour, position noise): roll_ball = the row the filter
    applies (pmb.update_sensor evaluates per-detection quantities on the BALL row at the detection point); else the
    track's MAP shape."""
    return C.BALL if sp.roll_ball else pb.tshape


class SchedState(NamedTuple):
    mu: jnp.ndarray
    prev_goal: jnp.ndarray      # [2]
    key: jnp.ndarray


def init_state(home):
    return SchedState(mu=jnp.zeros(()), prev_goal=jnp.asarray(home)[:2], key=jax.random.PRNGKey(0))


def _kl(p, K):
    p = jnp.clip(p, 1.0 / K, 0.999)
    w = (1 - p) / (K - 1)
    return (p - w) * jnp.log(p / w)


def _q_from(l):
    return jax.nn.sigmoid(l)


# 5-point Gauss-Hermite (probabilists') nodes for a standard normal; 2-D product weights (roll_mart)
_GH_X_NP, _GH_W_NP = np.polynomial.hermite_e.hermegauss(5)
_GH_W_NP = _GH_W_NP / _GH_W_NP.sum()
_GH_X = jnp.asarray(_GH_X_NP, jnp.float32)
_GH_W2 = jnp.asarray(np.outer(_GH_W_NP, _GH_W_NP), jnp.float32)


def _logit(q):
    q = jnp.clip(q, 1e-4, 1 - 1e-4)
    return jnp.log(q / (1 - q))


class PlanBelief(NamedTuple):
    cen: jnp.ndarray       # [Np, 2]
    lam: jnp.ndarray       # [Np] expected undetected count (free-weighted)
    nd: jnp.ndarray        # [Np] discovered pool count
    ld_s: jnp.ndarray      # [Np] pool shape evidence (log-odds)
    ld_c: jnp.ndarray
    tx: jnp.ndarray        # [NB, 2] track mean
    tr: jnp.ndarray        # [NB] existence
    tm: jnp.ndarray        # [NB] miss factor during rollout
    tdet: jnp.ndarray      # [NB] expected detection count during rollout (for the confirm branch)
    tl_s: jnp.ndarray      # [NB] shape evidence
    tl_c: jnp.ndarray
    ts2: jnp.ndarray       # [NB, KS] position variance per class hypothesis
    tshape: jnp.ndarray    # [NB] MAP shape
    tvv: jnp.ndarray       # [NB, KS] velocity variance per class hypothesis (belief tr.ck)
    tps: jnp.ndarray       # [NB, KS] class probabilities (localisation value is a class mixture)
    tz: jnp.ndarray        # [NB] believed track depth/height (vertical reachability of each sensor)
    nav_var: jnp.ndarray = 0.0   # expected dead-reckoning frame variance per axis (m^2), nav_q only
    tdark: jnp.ndarray = 0.0     # [NB] track's P(black) from its colour posterior (roll_beam: colour-mode pD)
    tpb: jnp.ndarray = None      # [NB] track's P(sight line blocked | exists) (pmb Tracks.pb, losmix); None: model off
    p0: jnp.ndarray = 0.0        # [2] robot position at plan time (losmix: LOS decorrelation by lateral displacement)
    tl0_s: jnp.ndarray = 0.0     # [NB] class log-odds at plan time (roll_mart: predictive mean)
    tl0_c: jnp.ndarray = 0.0
    tv: jnp.ndarray = None       # [NB, 2] track velocity mean (roll_motion)
    tc: jnp.ndarray = None       # [NB, KS] pos-vel covariance per class hypothesis (belief tr.ck[..., 1], roll_motion)
    tq: jnp.ndarray = None       # [KS] OU velocity process noise per class, v_shape^2 x 2 / tau (roll_motion)
    ta: jnp.ndarray = None       # OU velocity decorrelation time tau (s) (roll_motion)


def plan_belief(b, bc, cfg_w, sp: SchedParams):
    f = sp.pool
    lam = b.lam * pmb.coarse_free(b, bc)
    my, mx = lam.shape
    lam = lam[: my // f * f, : mx // f * f].reshape(my // f, f, mx // f, f).sum(axis=(1, 3))
    s = cfg_w.h * bc.lam_f * f
    ys, xs = jnp.meshgrid((jnp.arange(lam.shape[0]) + 0.5) * s, (jnp.arange(lam.shape[1]) + 0.5) * s, indexing="ij")
    cen = jnp.stack([xs.ravel(), ys.ravel()], 1)
    tr = b.tr
    Np = cen.shape[0]
    z = jnp.zeros(Np)
    tl_s, tl_c = _logit(jnp.max(tr.ps, 1)), _logit(jnp.max(tr.pc, 1))
    return PlanBelief(cen=cen, lam=lam.ravel(), nd=z, ld_s=z + _logit(1.0 / KS), ld_c=z + _logit(1.0 / KC),
                      tx=tr.x[:, :2], tr=tr.r, tm=jnp.ones_like(tr.r), tdet=jnp.zeros_like(tr.r),
                      tl_s=tl_s, tl_c=tl_c, tl0_s=tl_s, tl0_c=tl_c,
                      ts2=tr.ck[..., 0], tshape=jnp.argmax(tr.ps, 1), tvv=tr.ck[..., 2], tps=tr.ps, tz=tr.z,
                      tdark=tr.pc[:, C.BLACK], tpb=getattr(tr, "pb", None),
                      tv=tr.x[:, 2:4], tc=tr.ck[..., 1],
                      tq=jnp.asarray(bc.v_shape, jnp.float32) ** 2 * (2.0 / bc.v_decay_tau),
                      ta=jnp.asarray(bc.v_decay_tau, jnp.float32))


def roll_motion_step(pb: PlanBelief, dt, move=True):
    """roll_motion: the filter's predict (pmb.predict, pmb._ck_predict: OU velocity, intensity q = v_shape^2 2 / tau)
    for the rollout's tracks over dt s, discretised exactly so a coarse rollout step equals many 0.5 s filter steps:
    a = exp(-dt / tau), b = tau (1 - a); x += b v, v *= a; P <- F P F' + Qd with F = [[1, b], [0, a]],
    Qd = q [tau^3 g(dt / tau), tau^2 (1 - a)^2 / 2, tau (1 - a^2) / 2], g(u) = u - 2 (1 - e^-u) + (1 - e^-2u) / 2."""
    tau = pb.ta
    u = dt / tau
    om = -jnp.expm1(-u)                                  # 1 - a, exact in float32 for tau >> dt
    a, b = 1.0 - om, tau * om
    g = jnp.where(u < 0.05, u ** 3 / 3 - u ** 4 / 4 + 7 * u ** 5 / 60, u - 2 * om - 0.5 * jnp.expm1(-2 * u))
    tx = pb.tx + pb.tv * b if move else pb.tx
    p, c, v, q = pb.ts2, pb.tc, pb.tvv, pb.tq[None, :]
    p2 = p + 2 * b * c + b * b * v + q * tau ** 3 * g
    c2 = a * (c + b * v) + q * tau ** 2 * om ** 2 / 2
    v2 = a * a * v - q * tau * jnp.expm1(-2 * u) / 2
    return pb._replace(tx=tx, tv=pb.tv * a, ts2=p2, tc=c2, tvv=v2)


def roll_motion_fix(pb: PlanBelief, ts2_new):
    """roll_motion: carry the rollout's expected position fixes (pb.ts2 -> ts2_new) into the cross-covariance and the
    velocity variance as the scalar Kalman update does (pmb._ck_update): gain k = 1 - p'/p, c' = c (1 - k),
    v' = v - c^2 k / p (sequential fixes compose, so one combined update is exact)."""
    p = jnp.maximum(pb.ts2, 1e-9)
    k = jnp.clip(1.0 - ts2_new / p, 0.0, 1.0)
    return pb._replace(ts2=ts2_new, tc=pb.tc * (1.0 - k), tvv=jnp.maximum(pb.tvv - pb.tc ** 2 * k / p, 0.0))


def q_hat(pb: PlanBelief, sp: SchedParams):
    """Expected class-aware DetA of the picture implied by the planning belief."""
    TP, FP, FN = qhat_terms(pb, sp)
    return TP / jnp.maximum(TP + FP + FN, 1e-6)


def qhat_terms(pb: PlanBelief, sp: SchedParams):
    """Expected (TP, FP, FN) of the picture implied by the planning belief (q_hat = TP / (TP + FP + FN))."""
    d0 = sp.d0
    # P(reported mean within d0/2) as a mixture over class hypotheses: the belief's moment-matched variance is
    # dominated by a small probability of a fast class, which made leaving any found target look costly
    s2 = pb.ts2 + (pb.nav_var if sp.nav_q else 0.0)
    qloc = jnp.sum(pb.tps * (1.0 - jnp.exp(-(0.5 * d0) ** 2 / (2 * jnp.maximum(s2, 1e-4)))), axis=1)
    q = _q_from(pb.tl_s) * _q_from(pb.tl_c) * qloc
    # branch A: detected at least once during the rollout (existence ~ 1)
    pa = pb.tr * (1 - pb.tm)
    # branch B: never detected: existence after misses
    rb = pb.tr * pb.tm / jnp.maximum(1 - pb.tr + pb.tr * pb.tm, 1e-9)
    rep = lambda x: jnp.where(sp.report_tau > 0, jax.nn.sigmoid((x - sp.report_rq) / jnp.maximum(sp.report_tau, 1e-6)),
                              (x >= sp.report_rq).astype(jnp.float32))
    qc = _q_from(pb.tl_s) * _q_from(pb.tl_c)          # MAP-class confidence (the picture's q, without q_loc)

    def rep_pic(r, qcl):                               # the picture's rule (pmb.picture), smoothed like rep()
        step = lambda x, thr: jnp.where(sp.report_tau > 0, jax.nn.sigmoid((x - thr) / jnp.maximum(sp.report_tau, 1e-6)),
                                        (x >= thr).astype(jnp.float32))
        r = jnp.asarray(r, jnp.float32) + 0.0 * qcl
        return step(r, sp.pic_r) * step(r * qcl, sp.pic_rq)
    if sp.roll_mart:
        # martingale identity (roll_mart): the class log-odds after the planned looks are a Gaussian predictive with
        # mean = the log-odds at plan time and variance = 2 x the accumulated expected evidence (the rollout's
        # sum of pD x KL per look; a log-likelihood-ratio walk with drift KL has variance 2 KL per look). Value comes
        # only through the reporting rule: E[q rep(q)] over the predictive (5 x 5 Gauss-Hermite, shape x colour)
        def gh(l_s, l_c, l0_s, l0_c, extra):
            vs, vc = 2.0 * jnp.maximum(l_s - l0_s, 0.0), 2.0 * jnp.maximum(l_c - l0_c, 0.0)
            # logit mean scaled so the predictive keeps E[sigma(L)] = sigma(l0) (probit approximation,
            # E sigma(L) ~ sigma(mu / sqrt(1 + pi v / 8))): the class probability, not its logit, is the martingale
            ms, mc = l0_s * jnp.sqrt(1.0 + jnp.pi * vs / 8.0), l0_c * jnp.sqrt(1.0 + jnp.pi * vc / 8.0)
            Ls = ms[:, None, None] + jnp.sqrt(vs)[:, None, None] * _GH_X[None, :, None]
            Lc = mc[:, None, None] + jnp.sqrt(vc)[:, None, None] * _GH_X[None, None, :]
            qcn = _q_from(Ls) * _q_from(Lc)
            return qcn, qcn * extra[:, None, None]
        E = lambda x: jnp.sum(x * _GH_W2[None], axis=(1, 2))
        qcn, qn = gh(pb.tl_s, pb.tl_c, pb.tl0_s, pb.tl0_c, qloc)
        rA = jnp.where(sp.report_match, rep_pic(1.0, qcn), rep(qn))
        rB = jnp.where(sp.report_match, rep_pic(rb[:, None, None], qcn), rep(rb[:, None, None] * qn))
        EqA, ErA, EqB, ErB = E(qn * rA), E(rA), E(qn * rB), E(rB)
        tp = pa * EqA + (1 - pa) * rb * EqB
        fp = pa * (ErA - EqA) + (1 - pa) * (ErB - rb * EqB)
        fn = pa * (1 - EqA) + (1 - pa) * rb * (1 - EqB)
        # discovered pool: a fresh target's MAP-class probability starts at the prior and its first reports make one
        # class the MAP (the max over classes is a submartingale), so its expected evidence stays as before
        # (roll_mart_pool True: the same martingale, mean at the class prior; it valued discovery at ~0 and the ROV
        # stopped searching: coverage -0.10, x14 FMk1)
        if sp.roll_mart_pool:
            l0p_s, l0p_c = jnp.full_like(pb.ld_s, _logit(1.0 / KS)), jnp.full_like(pb.ld_c, _logit(1.0 / KC))
            qpn, _ = gh(pb.ld_s, pb.ld_c, l0p_s, l0p_c, jnp.ones_like(pb.ld_s))
            rP = jnp.where(sp.report_match, rep_pic(1.0, qpn), rep(qpn))
            EqP, ErP = E(qpn * rP), E(rP)
        else:
            qp = _q_from(pb.ld_s) * _q_from(pb.ld_c)
            rP = jnp.where(sp.report_match, rep_pic(1.0, qp), rep(qp))
            EqP, ErP = qp * rP, rP
        tp_p = pb.nd * EqP
        fp_p = pb.nd * (ErP - EqP)
        fn_p = pb.nd * (1 - EqP)
    else:
        repA = jnp.where(sp.report_match, rep_pic(1.0, qc), rep(q))
        repB = jnp.where(sp.report_match, rep_pic(rb, qc), rep(rb * q))
        tp = pa * q * repA + (1 - pa) * rb * q * repB
        fp = pa * (1 - q) * repA + (1 - pa) * (1 - rb * q) * repB
        fn = pa * (1 - q * repA) + (1 - pa) * rb * (1 - q * repB)
        qp = _q_from(pb.ld_s) * _q_from(pb.ld_c)
        repP = jnp.where(sp.report_match, rep_pic(1.0, qp), rep(qp))
        tp_p = pb.nd * qp * repP
        fp_p = pb.nd * (1 - qp) * repP
        fn_p = pb.nd * (1 - qp * repP)
    TP = tp.sum() + tp_p.sum()
    FP = fp.sum() + fp_p.sum()
    FN = fn.sum() + fn_p.sum() + pb.lam.sum()
    return TP, FP, FN


def gospa_hat(pb: PlanBelief, sp: SchedParams):
    """Expected mean-square GOSPA (alpha = 2) of the optimal multi-Bernoulli estimate implied by the planning belief.
    Per Bernoulli (r, s2): report -> r min(2 s2, c^2) + (1 - r) c^2/2 ; omit -> r c^2/2 ; take the cheaper (this is the
    estimator of Garcia-Fernandez et al. 2019 used by Hernandez et al. 2023). Undetected mass costs c^2/2 per target.
    Class-blind, as in the published objective."""
    c2 = sp.gospa_c ** 2

    def cost(r, s2):
        return jnp.minimum(r * jnp.minimum(2 * s2, c2) + (1 - r) * c2 / 2, r * c2 / 2)

    pa = pb.tr * (1 - pb.tm)
    rb = pb.tr * pb.tm / jnp.maximum(1 - pb.tr + pb.tr * pb.tm, 1e-9)
    cr = lambda r: jnp.sum(pb.tps * cost(r[:, None], pb.ts2), axis=1)       # class-mixture expectation
    trk = pa * cr(jnp.ones_like(pa)) + (1 - pa) * cr(rb)
    pool = pb.nd * cost(1.0, 0.5)
    return trk.sum() + pool.sum() + pb.lam.sum() * c2 / 2


def _value(pb, sp):
    return q_hat(pb, sp) if sp.obj == 0 else -gospa_hat(pb, sp)


def _look(pb, p, bore, lev, tabs, sp, dt, vis_c=1.0, vis_t=1.0, m=1.0, look=None, rate=None):
    """Expected update of the planning belief for one rollout point: robot at p, sensor boresight angle bore.
    vis_c [Np] / vis_t [NB]: believed line-of-sight probability from p to planning cells / tracks.
    m: sensor looks this point stands for (its share of the segment / the sensor step). The filter applies one miss
    update per look (lam <- lam (1 - pD) every step), so the rollout must too: detection 1 - (1 - pD)^m, expected
    information m pD KL. Before 2026-12-06 every point counted as one look whatever the segment length, so an 8 s
    hold got 8 looks and a 90 s transit also 8: holding was over-valued ~11x per second (LOG)."""
    if sp.roll_motion:                  # the filter's predict over the elapsed step (means move, variance ~ t^2)
        pb = roll_motion_step(pb, dt, sp.roll_mean)
    lam, nd, lds, ldc = pb.lam, pb.nd, pb.ld_s, pb.ld_c
    tm, tdet, tls, tlc = pb.tm, pb.tdet, pb.tl_s, pb.tl_c
    ts2 = pb.ts2 if sp.roll_motion else pb.ts2 + pb.tvv * dt * dt
    dc = pb.cen - p[None]
    rc = jnp.linalg.norm(dc, axis=1)
    ac = jnp.abs(jnp.arctan2(jnp.sin(jnp.arctan2(dc[:, 1], dc[:, 0]) - bore), jnp.cos(jnp.arctan2(dc[:, 1], dc[:, 0]) - bore)))
    dt_ = pb.tx - p[None]
    rt = jnp.linalg.norm(dt_, axis=1)
    at = jnp.abs(jnp.arctan2(jnp.sin(jnp.arctan2(dt_[:, 1], dt_[:, 0]) - bore), jnp.cos(jnp.arctan2(dt_[:, 1], dt_[:, 0]) - bore)))
    from ..belief.model import LAM_SHAPES, LAM_W
    for name, (tab, omni, el_lo, el_hi, z_s) in tabs.items():
        if look is not None:            # exec_gaze: this slot's own boresight and the filter's pD model
            tab_r = tab if rate is None else TB.rate_mix(tab, *rate)     # blur_roll: turning share of the point
            upd = _look_slot(pb, p, lev, tab_r, omni, z_s, look[name], sp, vis_c, vis_t, m)
            lam, nd, lds, ldc, tm, tdet, tls, tlc, ts2 = upd(lam, nd, lds, ldc, tm, tdet, tls, tlc, ts2)
            continue
        # tracks: can this sensor point at the track's actual elevation? The tables assume seabed targets and a tilt
        # gimbal aimed at each; a moored marker level with the robot is outside a down-tilted camera's reach, and the
        # rollout kept promising looks that never came (both ROV planners parked beside one, LOG 2026-12-06)
        el_t = jnp.arctan2(pb.tz - z_s, jnp.maximum(rt, 0.3))
        out_t = jnp.maximum(jnp.maximum(el_lo - el_t, el_t - el_hi), 0.0)
        reach_t = jnp.where(omni, 1.0, jnp.exp(-(out_t / 0.05) ** 2))
        ac_s = jnp.where(omni, 0.0, ac)
        at_s = jnp.where(omni, 0.0, at)
        # undetected: prior mixture over nominal shapes
        pdm = vis_c * sum(LAM_W[i] * TB.lookup(tab, "pd", int(LAM_SHAPES[i]), rc, ac_s, lev) for i in range(len(LAM_SHAPES)))
        psh = sum(LAM_W[i] * TB.lookup(tab, "p_shape", int(LAM_SHAPES[i]), rc, ac_s, lev) for i in range(len(LAM_SHAPES)))
        pco = sum(LAM_W[i] * TB.lookup(tab, "p_colour", int(LAM_SHAPES[i]), rc, ac_s, lev) for i in range(len(LAM_SHAPES)))
        pagg = 1.0 - (1.0 - jnp.clip(pdm, 0.0, 1.0)) ** m
        dl = lam * pagg
        e_s = jnp.where(psh > 0, _logit(1.0 / KS) + _kl(psh, KS), _logit(1.0 / KS))
        e_c = jnp.where(pco > 0, _logit(1.0 / KC) + _kl(pco, KC), _logit(1.0 / KC))
        lds = lds + m * pdm * _kl(psh, KS)
        ldc = ldc + m * pdm * _kl(pco, KC)
        tot = nd + dl
        lds = jnp.where(tot > 0, (nd * lds + dl * e_s) / jnp.maximum(tot, 1e-9), lds)
        ldc = jnp.where(tot > 0, (nd * ldc + dl * e_c) / jnp.maximum(tot, 1e-9), ldc)
        nd = tot
        lam = lam - dl
        # tracks: MAP-shape tables
        if losmix_on(pb):               # the filter's persistent occlusion, as in _look_slot (every planner, e.g. hernandez)
            pb_r = losmix_pb(pb, p, vis_t)
            pdv = reach_t * TB.lookup(tab, "pd", pb.tshape, rt, at_s, lev) * (pb.tr > 0)
            pdt = (1.0 - pb_r) * pdv
            tm = tm * (pb_r + (1.0 - pb_r) * (1 - jnp.clip(pdv, 0.0, 1.0)) ** m)
        else:
            pdt = vis_t * reach_t * TB.lookup(tab, "pd", pb.tshape, rt, at_s, lev) * (pb.tr > 0)
            tm = tm * (1 - jnp.clip(pdt, 0.0, 1.0)) ** m
        tdet = tdet + m * pdt
        ws, wc = (jax.nn.sigmoid(tls), jax.nn.sigmoid(tlc)) if sp.id_mix and not sp.roll_mart else (1.0, 1.0)
        tls = tls + ws * m * pdt * _kl(TB.lookup(tab, "p_shape", _rep_shape(pb, sp), rt, at_s, lev), KS)
        tlc = tlc + wc * m * pdt * _kl(TB.lookup(tab, "p_colour", _rep_shape(pb, sp), rt, at_s, lev), KC)
        R = jnp.maximum(TB.lookup(tab, "sig_xr", _rep_shape(pb, sp), rt, at_s, lev), 0.05) ** 2 + 0.01
        # m pdt expected position fixes of variance R: posterior 1 / (1/s2 + m pdt / R)
        ts2 = ts2 / (1.0 + (m * pdt)[:, None] * ts2 / R[:, None])
    if sp.roll_motion:
        pb = roll_motion_fix(pb, ts2)
    return pb._replace(lam=lam, nd=nd, ld_s=lds, ld_c=ldc, tm=tm, tdet=tdet, tl_s=tls, tl_c=tlc, ts2=ts2)


def losmix_on(pb):
    """The filter's persistent-occlusion model is active (pmb Tracks.pb present and LUMEN_MODEL_OLD lacks losmix): the
    rollout follows the same switch, so planner and filter never disagree on it."""
    return pb.tpb is not None and not BM.old("losmix")


def losmix_pb(pb, p, vis_t):
    """P(sight line to each track blocked) at rollout pose p: the track's own pb relaxed toward this pose's believed-LOS
    prior (1 - vis_t) by exp(-lateral displacement / LOS_DECORR_M), the displacement of p from the plan pose across the
    track's bearing (pmb's per-step relaxation summed over the path)."""
    L = getattr(pmb, "LOS_DECORR_M", 2.0)
    d = pb.tx - pb.p0[None]
    u = d / jnp.maximum(jnp.linalg.norm(d, axis=1, keepdims=True), 1e-3)
    s = p - pb.p0
    lat = jnp.abs(s[0] * u[:, 1] - s[1] * u[:, 0])
    prior = 1.0 - vis_t
    return prior + (pb.tpb - prior) * jnp.exp(-lat / L)


def beam_rot(bore, el):
    """Sensor rotation (columns: boresight, left, up) for boresight azimuth `bore` and elevation `el`, zero roll."""
    cb, sb, ce, se = jnp.cos(bore), jnp.sin(bore), jnp.cos(el), jnp.sin(el)
    return jnp.array([[ce * cb, -sb, -se * cb], [ce * sb, cb, -se * sb], [se, 0.0, ce]])


def _look_slot(pb, p, lev, tab, omni, z_s, lk, sp, vis_c, vis_t, m):
    """One sensor's expected update with the filter's own pD model at this pose (exec_gaze): table lower envelope x
    believed LOS x vertical-FOV factor at the boresight the hardware reaches, clipped at pd_max (as pmb.update_sensor and
    pmb.lam_pd). lk = (bore_yaw, el_b, half_v, z_cell): boresight azimuth and elevation, half vertical FOV, believed
    height of an undetected target (seabed / waterline)."""
    from ..belief.model import LAM_SHAPES, LAM_W
    bore, el_b, half_v, z_cell = lk
    dc = pb.cen - p[None]
    rc = jnp.linalg.norm(dc, axis=1)
    wrap = lambda x: jnp.abs(jnp.arctan2(jnp.sin(x), jnp.cos(x)))
    ac = jnp.where(omni, 0.0, wrap(jnp.arctan2(dc[:, 1], dc[:, 0]) - bore))
    dt_ = pb.tx - p[None]
    rt = jnp.linalg.norm(dt_, axis=1)
    at = jnp.where(omni, 0.0, wrap(jnp.arctan2(dt_[:, 1], dt_[:, 0]) - bore))
    sp3 = jnp.concatenate([p, jnp.reshape(z_s, (1,))])
    cen3 = jnp.concatenate([pb.cen, jnp.full((pb.cen.shape[0], 1), z_cell)], 1)
    trk3 = jnp.concatenate([pb.tx, pb.tz[:, None]], 1)
    lo = True
    if sp.roll_beam:
        # the filter's model: in-beam table x sensor-frame gate at this boresight (zero roll), colour modes per track
        lo = tab.pd_beam is None
        Rb = beam_rot(bore, el_b)
        vf_c = jnp.where(omni, 1.0, TB.vfov_gate(sp3, Rb, half_v, cen3))
        vf_t = jnp.where(omni, 1.0, TB.vfov_gate(sp3, Rb, half_v, trk3))
        tab = TB.beam_view(tab)
    else:
        vf_c = jnp.where(omni, 1.0, TB.vfov_factor(sp3, el_b, half_v, cen3))
        vf_t = jnp.where(omni, 1.0, TB.vfov_factor(sp3, el_b, half_v, trk3))

    def pd_trk():
        if sp.roll_beam and sp.roll_colour and tab.pd_dark is not None:
            pn = TB.lookup(tab._replace(pd=tab.pd_nom), "pd", pb.tshape, rt, at, lev, lo=lo)
            pk = TB.lookup(tab._replace(pd=tab.pd_dark), "pd", pb.tshape, rt, at, lev, lo=lo)
            return (1.0 - pb.tdark) * pn + pb.tdark * pk
        return TB.lookup(tab, "pd", pb.tshape, rt, at, lev, lo=lo)

    def upd(lam, nd, lds, ldc, tm, tdet, tls, tlc, ts2):
        pdm = sum(LAM_W[i] * TB.lookup(tab, "pd", int(LAM_SHAPES[i]), rc, ac, lev, lo=lo) for i in range(len(LAM_SHAPES)))
        pdm = jnp.clip(vis_c * vf_c * pdm, 0.0, sp.pd_max)
        psh = sum(LAM_W[i] * TB.lookup(tab, "p_shape", int(LAM_SHAPES[i]), rc, ac, lev) for i in range(len(LAM_SHAPES)))
        pco = sum(LAM_W[i] * TB.lookup(tab, "p_colour", int(LAM_SHAPES[i]), rc, ac, lev) for i in range(len(LAM_SHAPES)))
        dl = lam * (1.0 - (1.0 - pdm) ** m)
        e_s = jnp.where(psh > 0, _logit(1.0 / KS) + _kl(psh, KS), _logit(1.0 / KS))
        e_c = jnp.where(pco > 0, _logit(1.0 / KC) + _kl(pco, KC), _logit(1.0 / KC))
        lds = lds + m * pdm * _kl(psh, KS)
        ldc = ldc + m * pdm * _kl(pco, KC)
        tot = nd + dl
        lds = jnp.where(tot > 0, (nd * lds + dl * e_s) / jnp.maximum(tot, 1e-9), lds)
        ldc = jnp.where(tot > 0, (nd * ldc + dl * e_c) / jnp.maximum(tot, 1e-9), ldc)
        nd, lam = tot, lam - dl
        if losmix_on(pb):
            # persistent occlusion as the filter models it (pmb losmix): a look sees the track with (1 - pb) pD',
            # pD' without line of sight; pb relaxes from the track's own P(blocked) toward this pose's believed-LOS
            # prior with the lateral displacement since the plan pose (LOS decorrelation length); the m looks of one
            # point share the blockage: miss = pb + (1 - pb)(1 - pD')^m
            pb_r = losmix_pb(pb, p, vis_t)
            pdv = jnp.clip(vf_t * pd_trk(), 0.0, sp.pd_max) * (pb.tr > 0)
            pdt = (1.0 - pb_r) * pdv
            tm = tm * (pb_r + (1.0 - pb_r) * (1.0 - pdv) ** m)
        else:
            pdt = jnp.clip(vis_t * vf_t * pd_trk(), 0.0, sp.pd_max) * (pb.tr > 0)
            tm = tm * (1 - pdt) ** m
        tdet = tdet + m * pdt
        ws, wc = (jax.nn.sigmoid(tls), jax.nn.sigmoid(tlc)) if sp.id_mix and not sp.roll_mart else (1.0, 1.0)
        tls = tls + ws * m * pdt * _kl(TB.lookup(tab, "p_shape", _rep_shape(pb, sp), rt, at, lev), KS)
        tlc = tlc + wc * m * pdt * _kl(TB.lookup(tab, "p_colour", _rep_shape(pb, sp), rt, at, lev), KC)
        R = jnp.maximum(TB.lookup(tab, "sig_xr", _rep_shape(pb, sp), rt, at, lev), 0.05) ** 2 + 0.01
        ts2 = ts2 / (1.0 + (m * pdt)[:, None] * ts2 / R[:, None])
        return lam, nd, lds, ldc, tm, tdet, tls, tlc, ts2
    return upd


class RollGeo(NamedTuple):
    """Per-decision geometry of the executed-gaze rollout (exec_gaze / exec_motion / roll_predict)."""
    psi0: jnp.ndarray       # believed vehicle yaw now
    v0: jnp.ndarray         # speed now (m/s)
    yaw_rate: jnp.ndarray   # hull yaw-rate limit (rad/s)
    a_max: jnp.ndarray      # hull acceleration limit (m/s^2)
    is_rov: jnp.ndarray     # 1: ROV (yaws to its gaze, translates in any direction); 0: ASV (yaws to its path)
    r_look: jnp.ndarray     # travel / hold look-ahead range (m)
    z_look: jnp.ndarray     # height of the travel / hold gaze point (seabed or waterline)
    z_cell: jnp.ndarray     # believed height of undetected targets (vertical-FOV factor of cells)
    sweep_w: jnp.ndarray    # hold sweep rate (rad/s); 0 = the hold keeps its heading
    slots: dict             # name -> (yaw0, pan_lo, pan_hi, el_lo, el_hi, half_v): boresight limits on the hull
    grid: tuple = ()        # (gy, gx, cell_m, move_speed, birth_rate) for roll_predict; () = off
    nav_dr: float = 0.0     # nav_q: frame variance added per metre moved per (m/s): nav_drift^2 x dt (0 = GNSS)
    brake_L: float = 0.0    # robot.step's braking distance max(1, 2 v_max) (m); 0 = no braking in the rollout


def _wrapa(x):
    return jnp.arctan2(jnp.sin(x), jnp.cos(x))


def gaze_point(geo: RollGeo, p, heading, mode, hold, interest, iz, t_hold):
    """THE gaze model (exec_gaze), shared by the rollout and the executed command. mode 1: look at the interest point
    (at height iz); otherwise look ahead along `heading` at r_look on the seabed / waterline. A hold sweeps the heading
    at sweep_w (t_hold s into the hold). An interest point closer than 1 m (horizontal) falls back to the look-ahead."""
    az_h = jnp.where(hold, heading + geo.sweep_w * t_hold, heading)
    ahead = p + geo.r_look * jnp.array([jnp.cos(az_h), jnp.sin(az_h)])
    near = jnp.linalg.norm(interest - p) < 1.0
    use_int = (mode == 1) & ~near
    return jnp.where(use_int, interest, ahead), jnp.where(use_int, iz, geo.z_look)


def _slot_look(geo: RollGeo, name, p, z_s, psi_v, gxy, gz):
    """Boresight (azimuth, elevation) slot `name` reaches when the gaze point is (gxy, gz) and the hull points at psi_v:
    pan and tilt clipped to the mount's limits (a fixed mount keeps its own axis)."""
    yaw0, pan_lo, pan_hi, el_lo, el_hi, half_v = geo.slots[name]
    d = gxy - p
    az = jnp.arctan2(d[1], d[0])
    bore = psi_v + yaw0 + jnp.clip(_wrapa(az - psi_v - yaw0), pan_lo, pan_hi)
    el = jnp.clip(jnp.arctan2(gz - z_s, jnp.maximum(jnp.linalg.norm(d), 0.3)), el_lo, el_hi)
    return bore, el, half_v, geo.z_cell


def _travel(geo: RollGeo, dist, v, psi_in, v_in, heading, t):
    """Distance travelled by time t (exec_motion): an ASV turns toward `heading` before it makes way (robot.step thrust
    ~ cos(heading error); counted from 60 deg), then the hull accelerates at a_max from its speed component along the
    new heading up to v. With brake_L > 0 the last brake_L m follow robot.step's brake (commanded speed x remaining /
    brake_L): an exponential approach at rate v / brake_L, counted as arrived 0.5 m short.
    Returns (s(t), time to cover dist)."""
    err = jnp.abs(_wrapa(heading - psi_in))
    t_d = jnp.where(geo.is_rov > 0, 0.0, jnp.maximum(err - jnp.pi / 3, 0.0) / jnp.maximum(geo.yaw_rate, 1e-3))
    v0 = jnp.clip(v_in * jnp.maximum(jnp.cos(err), 0.0), 0.0, v)
    a = jnp.maximum(geo.a_max, 1e-3)
    vv = jnp.maximum(v, 1e-3)
    t_a = (v - v0) / a
    s_a = v0 * t_a + 0.5 * a * t_a ** 2
    tau = jnp.maximum(t - t_d, 0.0)
    s_t = jnp.where(tau < t_a, v0 * tau + 0.5 * a * tau ** 2, s_a + v * (tau - t_a))

    def t_cover(d):
        tau_acc = (-v0 + jnp.sqrt(v0 ** 2 + 2 * a * jnp.minimum(d, s_a))) / a
        return t_d + jnp.where(d <= s_a, tau_acc, t_a + (d - s_a) / vv)

    L = geo.brake_L
    if isinstance(L, (int, float)) and L <= 0:
        return s_t, t_cover(dist)
    L = jnp.maximum(L, 1e-3)
    d_b = jnp.maximum(dist - L, 0.0)                 # where the brake starts
    rem = dist - d_b
    t_b = t_cover(d_b)
    s_br = d_b + rem * (1.0 - jnp.exp(-jnp.maximum(t - t_b, 0.0) * vv / L))
    s_t = jnp.where(t < t_b, jnp.minimum(s_t, d_b), s_br)
    T = t_b + (L / vv) * jnp.log(jnp.maximum(rem / 0.5, 1.0))
    return s_t, T


def _predict_lam(lam, grid, dt):
    """pmb.predict's undetected-intensity step on the planning grid: diffusion at move_speed, births at birth_rate."""
    gy, gx, cell, mv, br = grid
    kd = jnp.minimum(0.24, mv * dt / cell)
    L = lam.reshape(gy, gx)
    lp = jnp.pad(L, 1, mode="edge")
    nb4 = (lp[:-2, 1:-1] + lp[2:, 1:-1] + lp[1:-1, :-2] + lp[1:-1, 2:]) / 4.0
    return ((1 - kd) * L + kd * nb4 + br * cell * cell * dt).ravel()


def _hull_heading(geo: RollGeo, psi_in, psi_des, t):
    """Hull heading t s into a segment: it turns toward psi_des at the platform's yaw-rate limit from psi_in (the
    executed heading controller saturates at yaw_rate), so a look behind the hull takes |err|/yaw_rate s."""
    return psi_in + jnp.clip(_wrapa(psi_des - psi_in), -geo.yaw_rate * t, geo.yaw_rate * t)


def _segment_x(pb, p0, goal, interest, iz, gaze_mode, lev, tabs, sp, v, hold, vis0, vis1, dt_step, geo: RollGeo,
               psi_in, v_in, ts=None, itr=-1):
    """Segment rollout with the executed-gaze / motion / predict models (exec_gaze, exec_motion, roll_predict; each
    off reproduces _segment's model for that part). ts: optional [n] look times from the segment start (predcheck's
    executed window, one look per step); default n_pts points spread over the segment. itr: the interest's track
    index (-1: none); with roll_motion the gaze aims at that track's predicted mean at look time. Returns (pb, Q-area,
    T, p_end, heading_end, v_end, positions [n, 2])."""
    d = goal - p0
    dist = jnp.linalg.norm(d)
    u = jnp.where(dist > 1e-3, d / jnp.maximum(dist, 1e-3), jnp.array([jnp.cos(psi_in), jnp.sin(psi_in)]))
    heading = jnp.where(dist > 1e-3, jnp.arctan2(u[1], u[0]), psi_in)
    T_cov = _travel(geo, dist, v, psi_in, v_in, heading, 0.0)[1] if sp.exec_motion else dist / v
    T = jnp.where(hold, 8.0, jnp.clip(T_cov, 2.0, sp.seg_max_s))
    n = sp.n_pts if ts is None else ts.shape[0]
    ts = (jnp.arange(n) + 1.0) * T / n if ts is None else ts
    dts = jnp.diff(jnp.concatenate([jnp.zeros(1), ts]))
    nv0 = pb.nav_var

    def body(carry, k):
        pb, qacc, psi_prev = carry
        t, dt = ts[k], dts[k]
        frac = jnp.clip(t / T, 0.0, 1.0)
        s_t = _travel(geo, dist, v, psi_in, v_in, heading, t)[0] if sp.exec_motion else v * t
        p = jnp.where(hold, p0, p0 + u * jnp.minimum(s_t, dist))
        if sp.nav_q:                                    # dead-reckoning drift: + nav_drift^2 dt v per metre moved
            pb = pb._replace(nav_var=nv0 + geo.nav_dr * v * jnp.where(hold, 0.0, jnp.minimum(s_t, dist)))
        if sp.roll_predict and len(geo.grid):
            pb = pb._replace(lam=_predict_lam(pb.lam, geo.grid, dt))
        wv = jnp.where(hold, 0.0, frac)
        vis_c = (1 - wv) * vis0[0] + wv * vis1[0]
        vis_t = (1 - wv) * vis0[1] + wv * vis1[1]
        m = jnp.where(sp.look_m, dt / dt_step, 1.0)
        dt_look = dt
        it_k = interest
        if sp.roll_motion:              # tracks move to look time first, so the gaze aims at the predicted mean
            pb = roll_motion_step(pb, dt, sp.roll_mean)
            dt_look = 0.0
            it_k = jnp.where(itr >= 0, pb.tx[jnp.maximum(itr, 0)], interest)
        if sp.exec_gaze:
            hdg = jnp.where(hold | (dist <= 1.0), psi_in, heading)     # = the executed rule (plan: goal within 1 m)
            gxy, gz = gaze_point(geo, p, hdg, gaze_mode, hold, it_k, iz, t)
            dg = gxy - p
            az_g = jnp.arctan2(dg[1], dg[0])
            psi_v = jnp.where(geo.is_rov > 0, az_g, hdg)          # ROV yaws to its gaze; ASV to its path
            psi_v = _hull_heading(geo, psi_in, psi_v, t)
            look = {name: _slot_look(geo, name, p, z_s, psi_v, gxy, gz) for name, (_, _, _, _, z_s) in tabs.items()}
            rate = None
            if sp.blur_roll:            # share of this point's looks taken while the hull turns at its yaw-rate limit
                yr = jnp.maximum(geo.yaw_rate, 1e-3)
                f_turn = jnp.clip(jnp.abs(_wrapa(psi_v - psi_prev)) / (yr * jnp.maximum(dt, 1e-3)), 0.0, 1.0)
                rate = (yr, f_turn)
            pb = _look(pb, p, az_g, lev, tabs, sp, dt_look, vis_c, vis_t, m=m, look=look, rate=rate)
        else:
            di = it_k - p
            bore = jnp.where(hold, heading + 2 * jnp.pi * frac, jnp.where(gaze_mode == 1, jnp.arctan2(di[1], di[0]), heading))
            pb = _look(pb, p, bore, lev, tabs, sp, dt_look, vis_c, vis_t, m=m)
            psi_v = psi_prev
        return (pb, qacc + _value(pb, sp) * dt, psi_v), p

    (pb, qacc, _), ps = jax.lax.scan(body, (pb, 0.0, jnp.asarray(psi_in, jnp.float32)), jnp.arange(n))
    s_T = _travel(geo, dist, v, psi_in, v_in, heading, T)[0] if sp.exec_motion else v * T
    p_end = jnp.where(hold, p0, p0 + u * jnp.minimum(s_T, dist))
    v_end = jnp.where(hold | (s_T >= dist - 0.05), 0.0, v)
    return pb, qacc, T, p_end, jnp.where(hold, psi_in, heading), v_end, ps


def _segment(pb, p0, goal, interest, gaze_mode, lev, tabs, sp, v, hold, vis0=(1.0, 1.0), vis1=(1.0, 1.0), dt_step=0.5):
    d = goal - p0
    dist = jnp.linalg.norm(d)
    T = jnp.where(hold, 8.0, jnp.clip(dist / v, 2.0, sp.seg_max_s))
    dt = T / sp.n_pts
    u = jnp.where(dist > 1e-3, d / jnp.maximum(dist, 1e-3), jnp.array([1.0, 0.0]))
    heading = jnp.arctan2(u[1], u[0])

    def body(carry, k):
        pb, qacc = carry
        frac = (k + 1.0) / sp.n_pts
        p = jnp.where(hold, p0, p0 + u * jnp.minimum(v * T * frac, dist))
        di = interest - p
        bore_int = jnp.arctan2(di[1], di[0])
        bore = jnp.where(hold, heading + 2 * jnp.pi * frac, jnp.where(gaze_mode == 1, bore_int, heading))
        wv = jnp.where(hold, 0.0, frac)
        pb = _look(pb, p, bore, lev, tabs, sp, dt, (1 - wv) * vis0[0] + wv * vis1[0], (1 - wv) * vis0[1] + wv * vis1[1],
                   m=jnp.where(sp.look_m, dt / dt_step, 1.0))
        return (pb, qacc + _value(pb, sp) * dt), None

    (pb, qacc), _ = jax.lax.scan(body, (pb, 0.0), jnp.arange(sp.n_pts))
    p_end = jnp.where(hold, p0, p0 + u * jnp.minimum(v * T, dist))
    return pb, qacc, T, p_end


def seq_cost(T, t_move, spd, lev, power_w, prop_w, lamp_w, t_max, e_ref, w_energy, binding=0.0, e_left=1.0):
    """Cost of a macro-action sequence on the headline's clock (score_form 1): its duration as a fraction of the
    mission (auc's axis) plus w_energy x its energy as a fraction of the headline's energy axis (auc_e's), plus its
    share of the remaining battery when the battery binds. Energy = (hotel + devices + lamps) over the whole sequence
    + propulsion prop_w (v / v_max)^3 only while moving (platform.robot.step's power model; a hold draws no v^3).
    Returns (cost, e_wh)."""
    e_wh = ((power_w + lamp_w * lev) * T + prop_w * spd ** 3 * t_move) / 3600.0
    return T / t_max + w_energy * e_wh / e_ref + binding * e_wh / e_left, e_wh


def hold_command(me, goal, hold, yaw, spd):
    """hold_keep (ASV): a hold, or a goal within 1 m, becomes speed 0 toward a point 10 m ahead on the current heading
    (robot.step yaws an ASV toward its goal; speed 0 stops it), so the hull keeps the heading the rollout assumes."""
    keep = hold | (jnp.linalg.norm(goal - me) <= 1.0)
    ahead = me + 10.0 * jnp.array([jnp.cos(yaw), jnp.sin(yaw)])
    return jnp.where(keep, ahead, goal), jnp.where(keep, 0.0, spd)


def energy_price(sp, q0, t, t_max):
    """e_price: price of an option's energy in score_form 0 units, per (Wh / s). Spending dE Wh now shifts the quality
    rise still to come (dq_rest = q0 / t x (t_max - t), the rate so far) right on auc_e's axis: an auc_e loss of
    dq_rest dE / e_ref. score_form 0 counts a quality step d reached mid-horizon as d / 2 while its lasting auc value is
    d (t_max - t) / t_max; putting the energy loss on the same footing as the gain (weight e_price; 1 = auc and auc_e
    weighted equally, as in the headline) gives  e_price x t_max / (2 e_ref) x q0 / t  per (Wh / s)."""
    return sp.e_price * t_max / (2.0 * jnp.maximum(sp.e_ref, 1e-3)) * jnp.maximum(q0, 0.0) / jnp.maximum(t, 60.0)


def _gumbel_topk(key, score, k):
    g = -jnp.log(-jnp.log(jax.random.uniform(key, score.shape, minval=1e-9, maxval=1.0)))
    return jax.lax.top_k(score + g, k)[1]


def standoff_range(tab, sp: SchedParams, v, dt_step):
    """Track standoff range (m) from the robot's own camera table (nominal ball, on axis, full light)."""
    pd = tab.pd[C.BALL, :, 0, -1]
    ps = tab.p_shape[C.BALL, :, 0, -1]
    pc = tab.p_colour[C.BALL, :, 0, -1]
    r_peak = tab.r_grid[jnp.argmax(pd * ps)]
    if not sp.standoff_time:
        return r_peak
    # expected time to identify from range r: looks needed for each attribute's MAP probability to reach id_q, at one
    # look per step, minus the travel time saved by stopping at r instead of closer (the approach continues the same
    # line, so only r / v differs between options)
    need_s = _logit(sp.id_q) - _logit(1.0 / KS)
    need_c = _logit(sp.id_q) - _logit(1.0 / KC)
    rate_s = pd * _kl(ps, KS) / dt_step
    rate_c = pd * _kl(pc, KC) / dt_step
    t_id = jnp.maximum(need_s / jnp.maximum(rate_s, 1e-6), need_c / jnp.maximum(rate_c, 1e-6))
    cost = t_id - tab.r_grid / jnp.maximum(v, 1e-3)
    return jnp.where(jnp.max(pd) > 1e-3, tab.r_grid[jnp.argmin(cost)], r_peak)


def view_poses(tab, pb, i_t, me, g_next, sp: SchedParams, v, dt_step):
    """Identification poses for tracks i_t (view_cands): per-track standoff range r_i from the camera table row of the
    track's MAP shape (on axis, full light), minimising the expected time to identify from the track's current evidence
    (looks for each attribute's log-odds to reach logit(id_q) at pD x KL per look, one look per step) minus the travel
    saved by stopping at r. Returns (standoff goals [k, 2], pass-by goals [k_view, 2], r [k]). The pass-by pose sits
    at r on the perpendicular to the approach line, on the side of g_next."""
    sh = pb.tshape[i_t]
    pd = tab.pd[sh, :, 0, -1]                       # [k, R]
    ps = tab.p_shape[sh, :, 0, -1]
    pc = tab.p_colour[sh, :, 0, -1]
    need_s = jnp.maximum(_logit(sp.id_q) - pb.tl_s[i_t], 0.0)[:, None]
    need_c = jnp.maximum(_logit(sp.id_q) - pb.tl_c[i_t], 0.0)[:, None]
    rate_s = pd * _kl(ps, KS) / dt_step
    rate_c = pd * _kl(pc, KC) / dt_step
    t_id = jnp.maximum(need_s / jnp.maximum(rate_s, 1e-6), need_c / jnp.maximum(rate_c, 1e-6))
    cost = t_id - tab.r_grid[None] / jnp.maximum(v, 1e-3)
    r_peak = tab.r_grid[jnp.argmax(pd * ps, axis=1)]
    r = jnp.where(jnp.max(pd, axis=1) > 1e-3, tab.r_grid[jnp.argmin(cost, axis=1)], r_peak)
    txy = pb.tx[i_t]
    d = jnp.linalg.norm(txy - me[None], axis=1)
    away = (me[None] - txy) / jnp.maximum(d, 1e-3)[:, None]
    g_std = txy + away * jnp.minimum(r, d)[:, None]
    kv = sp.k_view
    n = jnp.stack([-away[:kv, 1], away[:kv, 0]], 1)               # perpendicular to the approach line
    side = jnp.sign(jnp.sum(n * (g_next[None] - txy[:kv]), axis=1) + 1e-6)
    g_pass = txy[:kv] + side[:, None] * n * r[:kv, None]
    return g_std, g_pass, r


def track_need(pb, sp: SchedParams, dist, v):
    """Candidate-selection proxy of how much a track needs a look: r (1 - q_class) + r (1 - r); with sp.revisit also
    r q_class (1 - q_loc) with the position variance the track will have when the robot gets there (dist / v)."""
    qc = _q_from(pb.tl_s) * _q_from(pb.tl_c)
    need = pb.tr * (1 - qc) + pb.tr * (1 - pb.tr)
    if sp.revisit:
        t_arr = dist / jnp.maximum(v, 1e-3)
        s2 = pb.ts2 + pb.tvv * (t_arr ** 2)[:, None]
        qloc = jnp.sum(pb.tps * (1.0 - jnp.exp(-(0.5 * sp.d0) ** 2 / (2 * jnp.maximum(s2, 1e-4)))), axis=1)
        need = need + pb.tr * qc * (1.0 - qloc)
    return need


def _insert_cands(cur, extra):
    """Insert extra (goals, interest, valid, itrk) candidates before the last two (hold, previous goal) slots."""
    ins = lambda x, y: jnp.concatenate([x[:-2], y.astype(x.dtype), x[-2:]], 0)
    return tuple(ins(x, y) for x, y in zip(cur, extra))


def candidates(b, bc, cfg_w, pb, me, tabs_cam, sp: SchedParams, prev_goal, key, v_max_plan=1.0):
    """Goal points [K, 2], interest points [K, 2], hold flags [K], valid [K], interest track index [K] (-1: none)."""
    k1, k2, k3 = jax.random.split(key, 3)
    fr = macro.frontier_mask(b, 2)
    cy, cx = fr.shape
    s = cfg_w.h * 2
    ys, xs = jnp.meshgrid((jnp.arange(cy) + 0.5) * s, (jnp.arange(cx) + 0.5) * s, indexing="ij")
    fxy = jnp.stack([xs.ravel(), ys.ravel()], 1)
    dfr = jnp.linalg.norm(fxy - me[None], axis=1)
    dpath, _ = nav.path_dist_from(b, cfg_w.h, me, 2)          # believed-map path distance; unreachable -> inf
    dpath = dpath.ravel()
    sc_f = jnp.where(fr.ravel() & (dfr > 3.0) & jnp.isfinite(dpath), -dpath / 40.0 / sp.temp, -1e9)
    i_f = _gumbel_topk(k1, sc_f, sp.k_front)
    g_f = fxy[i_f]
    dl = jnp.linalg.norm(pb.cen - me[None], axis=1)
    sc_l = jnp.log(pb.lam + 1e-9) / sp.temp - dl / 60.0 / sp.temp
    i_l = _gumbel_topk(k2, sc_l, sp.k_lam)
    g_l = pb.cen[i_l]
    # tracks needing work: value proxy = r * (1 - q) + undetermined existence (+ localisation loss, revisit)
    dt_ = jnp.linalg.norm(pb.tx - me[None], axis=1)
    need = track_need(pb, sp, dt_, v_max_plan)
    sc_t = jnp.where(pb.tr > 0.02, jnp.log(need + 1e-9) / sp.temp - dt_ / 60.0 / sp.temp, -1e9)
    i_t = _gumbel_topk(k3, sc_t, sp.k_trk)
    txy = pb.tx[i_t]
    # standoff at the camera's best identification range (from its table, nominal ball, full light)
    r_best = jnp.asarray(6.0)
    if tabs_cam is not None:
        r_best = standoff_range(tabs_cam, sp, v_max_plan, cfg_w.dt)
    away = me[None] - txy
    away = away / jnp.maximum(jnp.linalg.norm(away, axis=1, keepdims=True), 1e-3)
    g_t = txy + away * jnp.minimum(r_best, dt_[i_t])[:, None]
    if sp.view_cands and tabs_cam is not None:
        # cue-and-identify: per-track identification pose from the track's own table row and remaining evidence
        g_t, g_pass, _ = view_poses(tabs_cam, pb, i_t, me, g_f[0], sp, v_max_plan, cfg_w.dt)
    goals = jnp.concatenate([g_f, g_l, g_t, me[None], prev_goal[None]], 0)
    interest = jnp.concatenate([g_f, g_l, txy, me[None] + jnp.array([[1.0, 0.0]]), prev_goal[None]], 0)
    valid = jnp.concatenate([sc_f[i_f] > -1e8, jnp.ones(sp.k_lam, bool), sc_t[i_t] > -1e8, jnp.ones(2, bool)])
    itrk = jnp.concatenate([jnp.full(sp.k_front + sp.k_lam, -1), i_t.astype(jnp.int32), jnp.full(2, -1)])
    kv = sp.k_view
    # extra cue-and-identify candidates go in before the hold / previous-goal slots (which stay last), so the
    # second-segment index ranges are unchanged
    if sp.view_cands and sp.pass_by and tabs_cam is not None:     # pass-by poses
        goals, interest, valid, itrk = _insert_cands((goals, interest, valid, itrk),
                                                     (g_pass, txy[:kv], sc_t[i_t[:kv]] > -1e8, i_t[:kv]))
    if sp.transit_look and cfg_w.domain != "asv":       # go to frontier j while watching track j
        goals, interest, valid, itrk = _insert_cands((goals, interest, valid, itrk),
                                                     (g_f[:kv], txy[:kv], (sc_f[i_f[:kv]] > -1e8) & (sc_t[i_t[:kv]] > -1e8),
                                                      i_t[:kv]))
    hold = jnp.zeros(goals.shape[0], bool).at[-2].set(True)
    return goals, interest, hold, valid, itrk


def plan(sp: SchedParams, b, rs, robot, ss: SchedState, key, ctx, suite, bc, cfg_w, power_w, t_max, debug=False,
         pb_hook=None):
    """Return (Command, SchedState). suite: static tuple of SensorSlot; power_w: hotel+devices (W).
    pb_hook: optional f(PlanBelief) -> PlanBelief applied before candidates and scoring (teams: teammates' predicted
    looks, plan/team.py). None = single-robot behaviour, unchanged."""
    is_asv = cfg_w.domain == "asv"
    is_water = 0.0 if is_asv else 1.0
    me3 = rs.pos + rs.nav_err
    me = me3[:2]
    def _reach(slot):                    # elevation band a slot can cover: mount pitch + tilt range, +/- half V-FOV
        m = getattr(robot, slot.mount)
        hv = slot.module.fov(slot.spec)[1]
        tl = m.tilt_lim if slot.pt == "cam" else jnp.zeros(2)
        return m.pitch0 + tl[0] - hv, m.pitch0 + tl[1] + hv, me3[2] + m.offset[2]
    tabs = {slot.name: (ctx.tabs[i], TB.is_omni(slot)) + _reach(slot) for i, slot in enumerate(suite)}
    tab_cam = tabs["cam"][0] if "cam" in tabs else None
    xmode = sp.exec_gaze or sp.exec_motion or sp.roll_predict
    is_rov = 0.0 if is_asv else 1.0
    z_look = jnp.where(is_asv, 0.3, me3[2] - ctx.alt)
    # rollout geometry (the scoring rollout uses it when xmode; the debug replay always)

    def _slotgeo(slot):
        m = getattr(robot, slot.mount)
        pl = m.pan_lim if slot.pt == "cam" else jnp.zeros(2)
        tl = m.tilt_lim if slot.pt == "cam" else jnp.zeros(2)
        return (m.yaw0, pl[0], pl[1], m.pitch0 + tl[0], m.pitch0 + tl[1], slot.module.fov(slot.spec)[1])
    r_look = jnp.asarray(10.0)
    if tab_cam is not None:
        # look-ahead range = identification-weighted mean range of the camera (nominal ball, on axis, full light):
        # weight pD x (p_shape above chance), so the look covers where the camera adds identity (light as attention)
        rg = tab_cam.r_grid
        w = tab_cam.pd[C.BALL, :, 0, -1] * jnp.maximum(tab_cam.p_shape[C.BALL, :, 0, -1] - 1.0 / KS, 0.0) * jnp.gradient(rg)
        r_look = jnp.where(jnp.sum(w) > 1e-6, jnp.sum(w * rg) / jnp.maximum(jnp.sum(w), 1e-9), 10.0)
    gy, gx = (cfg_w.ny // bc.lam_f) // sp.pool, (cfg_w.nx // bc.lam_f) // sp.pool
    geo = RollGeo(psi0=rs.yaw, v0=jnp.linalg.norm(rs.vel[:2]), yaw_rate=robot.hull.yaw_rate, a_max=robot.hull.a_max,
                  is_rov=jnp.asarray(is_rov), r_look=r_look, z_look=z_look,
                  z_cell=jnp.where(is_asv, 0.3, me3[2] - ctx.alt + 0.25),
                  sweep_w=is_rov * jnp.minimum(2 * jnp.pi / 8.0, 0.9 * robot.hull.yaw_rate),
                  slots={slot.name: _slotgeo(slot) for slot in suite},
                  grid=(gy, gx, cfg_w.h * bc.lam_f * sp.pool, bc.move_speed, bc.birth_rate) if sp.roll_predict else (),
                  brake_L=jnp.maximum(1.0, 2.0 * robot.hull.v_max) if sp.exec_motion else 0.0,
                  nav_dr=jnp.where(robot.hull.nav_kind == 1, robot.hull.nav_drift ** 2 * cfg_w.dt, 0.0) if sp.nav_q else 0.0)
    pb0 = plan_belief(b, bc, cfg_w, sp)._replace(p0=me)
    if sp.nav_q:
        # drift so far: nav_drift^2 x sum(step^2) ~ nav_drift^2 x dt x odo^2 / t (equality at constant speed)
        pb0 = pb0._replace(nav_var=jnp.where(robot.hull.nav_kind == 1, robot.hull.nav_drift ** 2 * cfg_w.dt
                                             * rs.odo ** 2 / jnp.maximum(b.t, cfg_w.dt), 0.0))
    if pb_hook is not None:
        pb0 = pb_hook(pb0)
    k1, k2 = jax.random.split(key)
    spd_opts = jnp.asarray(sp.speed_opts if len(sp.speed_opts) else (sp.speed,), jnp.float32)
    goals, interest, hold, valid, itrk = candidates(b, bc, cfg_w, pb0, me, tab_cam, sp, ss.prev_goal, k1,
                                                    jnp.max(spd_opts) * robot.hull.v_max)
    K = goals.shape[0]
    has_lamp = jnp.any(robot.lamps.present > 0)
    lev_opts = jnp.arange(TB.LEVELS.shape[0])
    second = jnp.concatenate([goals[: sp.k_second // 2], goals[sp.k_front + sp.k_lam: sp.k_front + sp.k_lam + sp.k_second - sp.k_second // 2]], 0)
    second_int = jnp.concatenate([interest[: sp.k_second // 2], interest[sp.k_front + sp.k_lam: sp.k_front + sp.k_lam + sp.k_second - sp.k_second // 2]], 0)
    lamp_w_full = jnp.sum(robot.lamp_w * (robot.lamps.present > 0))
    # gaze height per candidate: a track's believed depth (ROV), else the seabed / waterline look height
    iz = jnp.where(is_asv, 0.3, jnp.where(itrk >= 0, pb0.tz[jnp.maximum(itrk, 0)], z_look))
    # believed line of sight from me and from every candidate goal to planning cells and tracks (D2: belief only)
    occ_p = pmb.los_occ(b, bc, cfg_w.h)
    zs = jnp.where(is_asv, 1.0, me3[2])
    zc = jnp.where(is_asv, 0.3, me3[2] - 1.5)
    cen3 = jnp.concatenate([pb0.cen, jnp.full((pb0.cen.shape[0], 1), zc)], 1)
    trk3 = jnp.concatenate([pb0.tx, jnp.full((pb0.tx.shape[0], 1), zc)], 1)

    def vis_from(xy):
        p3 = jnp.concatenate([xy, zs[None]])
        f = jax.vmap(lambda q: ray_pclear(occ_p, cfg_w.h, p3, q, 48))
        return f(cen3), f(trk3)

    vis_me = vis_from(me)
    vis_g = jax.vmap(vis_from)(goals)
    sidx = jnp.concatenate([jnp.arange(sp.k_second // 2),
                            sp.k_front + sp.k_lam + jnp.arange(sp.k_second - sp.k_second // 2)])
    second_iz = iz[sidx]
    q0 = _value(pb0, sp)

    e_ref = jnp.where(sp.e_ref > 0, sp.e_ref, robot.hull.battery_wh)
    e_left = jnp.maximum(robot.hull.battery_wh - rs.energy_wh, 1e-3)

    def first(gi, gm, li, vi):
        v = spd_opts[vi] * robot.hull.v_max
        vg = (vis_g[0][gi], vis_g[1][gi])
        if xmode:
            pb1, qa1, T1, p1, h1, v1, _ = _segment_x(pb0, me, goals[gi], interest[gi], iz[gi], gm, li, tabs, sp, v,
                                                     hold[gi], vis_me, vg, cfg_w.dt, geo, geo.psi0, geo.v0,
                                                     itr=itrk[gi])
            return pb1, qa1, T1, p1, h1, v1
        pb1, qa1, T1, p1 = _segment(pb0, me, goals[gi], interest[gi], gm, li, tabs, sp, v, hold[gi], vis_me, vg, cfg_w.dt)
        return pb1, qa1, T1, p1, jnp.zeros(()), jnp.zeros(())

    def seq(gi, gm, li, si, vi, pb1, qa1, T1, p1, h1, v1):
        spd = spd_opts[vi]
        v = spd * robot.hull.v_max
        vg = (vis_g[0][gi], vis_g[1][gi])
        vs = (vis_g[0][sidx[si]], vis_g[1][sidx[si]])
        if xmode:
            pb2, qa2, T2, _, _, _, _ = _segment_x(pb1, p1, second[si], second_int[si], second_iz[si], gm, li, tabs, sp,
                                                  v, False, vg, vs, cfg_w.dt, geo, h1, v1, itr=itrk[sidx[si]])
        else:
            pb2, qa2, T2, _ = _segment(pb1, p1, second[si], second_int[si], gm, li, tabs, sp, v, False, vg, vs, cfg_w.dt)
        T = jnp.where(sp.depth2, T1 + T2, T1)
        qa2 = jnp.where(sp.depth2, qa2, 0.0)
        lev = TB.LEVELS[li]
        if sp.score_form == 0:
            e_wh = (power_w + robot.hull.prop_w * spd ** 3 + lamp_w_full * lev) * T / 3600.0
            # rate form so sequences of different durations compare fairly: mean Q gain per second minus energy price
            gain = (qa1 + qa2 - q0 * T) / T
            if sp.e_price > 0:
                t_mv = jnp.where(hold[gi], 0.0, T1) + jnp.where(sp.depth2, T2, 0.0)
                e_opt = seq_cost(T, t_mv, spd, lev, power_w, robot.hull.prop_w, lamp_w_full, t_max, 1.0, 0.0)[1]
                gain = gain - energy_price(sp, q0, b.t, t_max) * e_opt / T
            return gain - ss.mu * e_wh / T, T1
        t_move = jnp.where(hold[gi], 0.0, T1) + jnp.where(sp.depth2, T2, 0.0)
        q_end = jnp.where(sp.depth2, _value(pb2, sp), _value(pb1, sp))
        binding = jnp.clip(ss.mu, 0.0, 1.0)            # score_form 1 stores the battery's binding fraction in mu
        cost, _ = seq_cost(T, t_move, spd, lev, power_w, robot.hull.prop_w, lamp_w_full, t_max, e_ref, sp.w_energy,
                           binding, e_left)
        return (q_end - q0) / cost, T1

    NS2 = second.shape[0]
    GI, GM, LI, SI = jnp.meshgrid(jnp.arange(K), jnp.arange(2), lev_opts, jnp.arange(NS2), indexing="ij")
    GI, GM, LI, SI = GI.ravel(), GM.ravel(), LI.ravel(), SI.ravel()
    nV = spd_opts.shape[0]
    # the first macro-action does not depend on the second: roll it out once per (goal, gaze, level, speed) and share
    # it across the NS2 second actions (same values; 1 + NS2 segment rollouts per first action instead of 2 NS2).
    # Speed options are evaluated one after another (lax.map): one vmap over all of them needs ~3x the device memory
    g1, m1, l1 = GI[::NS2], GM[::NS2], LI[::NS2]

    def score_v(vi):
        f1 = jax.vmap(lambda gi, gm, li: first(gi, gm, li, vi))(g1, m1, l1)
        return jax.vmap(lambda gi, gm, li, *f: jax.vmap(lambda si: seq(gi, gm, li, si, vi, *f)[0])(jnp.arange(NS2)))(
            g1, m1, l1, *f1).ravel()

    score = jax.lax.map(score_v, jnp.arange(nV)).ravel()
    VI = jnp.repeat(jnp.arange(nV), GI.shape[0])
    GI, GM, LI, SI = jnp.tile(GI, nV), jnp.tile(GM, nV), jnp.tile(LI, nV), jnp.tile(SI, nV)
    ok = valid[GI] & (has_lamp | (LI == 0)) & (sp.gaze_free | (GM == 0))
    if sp.fixed_level >= 0:
        ok = ok & (LI == sp.fixed_level)
    score = jnp.where(ok, score, -1e9)
    # commitment: continuing the current goal wins near-ties (re-sampled candidates otherwise cause dithering)
    # an arrived goal earns no commitment (it would make staying put sticky)
    cont = (GI == (K - 1)) & (sp.sticky_arrived | (jnp.linalg.norm(ss.prev_goal - me) > 1.0))
    top = jnp.max(score)
    score = jnp.where(cont & (score > -1e8), score + sp.commit * jnp.abs(top) + 1e-6, score)
    best = jnp.argmax(score)
    gi, gm, li = GI[best], GM[best], LI[best]
    spd_best = spd_opts[VI[best]]
    goal = goals[gi]
    int_gi = interest[gi]
    if sp.roll_motion and sp.roll_mean:     # a moving track's gaze point = its predicted mean mid-epoch
        ti_m = jnp.maximum(itrk[gi], 0)
        int_gi = jnp.where(itrk[gi] >= 0, pb0.tx[ti_m] + pb0.tv[ti_m] * (-pb0.ta * jnp.expm1(-0.5 * sp.epoch_s / pb0.ta)),
                           int_gi)
    gz_xy = jnp.where(gm == 1, int_gi, goal + (goal - me) * 0.0 + jnp.where(hold[gi], jnp.array([5.0, 0.0]), 0.0))
    # ROV gaze height: a track's believed depth when looking at a track (a moored marker hangs mid-water), else the
    # believed seabed (tables: same). Before 2026-12-06 it was always the seabed, so the camera stared at the floor
    # under a marker the rollout assumed it was watching, and both planners hovered there (LOG)
    ti = itrk[gi]
    look_trk = (gm == 1) & (ti >= 0)
    gz_z = jnp.where(is_asv, 0.3, jnp.where(look_trk, pb0.tz[jnp.maximum(ti, 0)], me3[2] - ctx.alt))
    # a gaze point too close to the camera to define a direction is replaced by looking ahead (3-D distance: a target
    # overhead is a valid gaze)
    near = jnp.linalg.norm(jnp.concatenate([gz_xy - me, (gz_z - me3[2])[None]])) < 1.0
    gz_xy = jnp.where(near, me + 10.0 * jnp.array([jnp.cos(rs.yaw), jnp.sin(rs.yaw)]), gz_xy)
    gz_z = jnp.where(near, jnp.where(is_asv, 0.3, me3[2] - ctx.alt), gz_z)
    if sp.exec_gaze:         # the rollout's own gaze model (gaze_point): what was scored is what is executed
        dgo = goal - me
        hd_exec = jnp.where(jnp.linalg.norm(dgo) > 1.0, jnp.arctan2(dgo[1], dgo[0]), rs.yaw)
        hd_exec = jnp.where(hold[gi], rs.yaw, hd_exec)
        gz_xy, gz_z = gaze_point(geo, me, hd_exec, gm, hold[gi], int_gi, iz[gi], sp.epoch_s)
    gaze = jnp.concatenate([gz_xy, gz_z[None]])
    lev = TB.LEVELS[li]
    z_goal = jnp.where(is_asv, 0.0, ctx.cruise_z)
    goal_cmd, spd_cmd = goal, jnp.asarray(spd_best)
    if sp.hold_keep and is_asv:
        goal_cmd, spd_cmd = hold_command(me, goal, hold[gi], rs.yaw, spd_cmd)
    cmd = Command(goal=jnp.concatenate([goal_cmd, z_goal[None]]), speed=spd_cmd, gaze=gaze,
                  lamp_aim=jnp.tile(gaze, (NL, 1)), lamp_level=jnp.full(NL, lev), lamp_duty=jnp.ones(NL))
    # battery dual price: positive only when the projected draw would exhaust the battery before t_max
    used = rs.energy_wh
    t = b.t
    e_rem = robot.hull.battery_wh - used
    p_avg = used / jnp.maximum(t, 1.0) * 3600.0
    need = p_avg * jnp.maximum(t_max - t, 0.0) / 3600.0
    # mu [Q*s per Wh]: one Wh at the average draw buys 3600/p_avg seconds of picture at quality ~q0
    binding = jnp.clip((need - e_rem) / jnp.maximum(e_rem, 1e-3), 0.0, 1.0)
    mu = binding * jnp.abs(q0) * 3600.0 / jnp.maximum(p_avg, 1.0)
    mu = mu if sp.score_form == 0 else binding           # score_form 1: the binding fraction (cost term E / E_left)
    if debug:
        return cmd, SchedState(mu=mu, prev_goal=goal, key=k2), dict(score=score, GI=GI, GM=GM, LI=LI, SI=SI, VI=VI,
                                                                     goals=goals, valid=valid, hold=hold, q0=q0,
                                                                     q0_terms=jnp.stack(qhat_terms(pb0, sp)),
                                                                     best=best, interest=interest, itrk=itrk, pb0=pb0,
                                                                     tabs=tabs, vis_me=vis_me, vis_g=vis_g,
                                                                     v=spd_best * robot.hull.v_max, iz=iz,
                                                                     **replay_window(sp, pb0, me, goal, interest[gi],
                                                                                     iz[gi], gm, li, tabs,
                                                                                     spd_best * robot.hull.v_max,
                                                                                     hold[gi], vis_me,
                                                                                     (vis_g[0][gi], vis_g[1][gi]),
                                                                                     cfg_w.dt, geo, q0, itrk[gi]))
    return cmd, SchedState(mu=mu, prev_goal=goal, key=k2)


def replay_window(sp, pb0, me, goal, interest, iz, gm, li, tabs, v, hold, vis_me, vis_g, dt_step, geo, q0, itr=-1):
    """The chosen macro-action rolled with the planner's own model over the executed window (epoch_s, one look per
    step): what the planner predicts the next epoch will bring (run/predcheck.py compares it with the filter and with
    the realised outcome). Same model as the scoring rollout, including exec_gaze / exec_motion / roll_predict."""
    n_w = int(round(sp.epoch_s / dt_step))
    ts = (jnp.arange(n_w) + 1.0) * dt_step
    pbw, _, _, _, _, _, psw = _segment_x(pb0, me, goal, interest, iz, gm, li, tabs, sp, v, hold, vis_me, vis_g, dt_step,
                                         geo, geo.psi0, geo.v0, ts=ts, itr=itr)
    return dict(win_trk=jnp.sum(pb0.tr * pbw.tdet), win_new=jnp.sum(pbw.nd - pb0.nd), win_dq=_value(pbw, sp) - q0,
                win_end=psw[-1], win_terms=jnp.stack(qhat_terms(pbw, sp)),
                win_r=jnp.sum(pbw.tr * (1 - pbw.tm)) - jnp.sum(pb0.tr * (1 - pb0.tm)),
                win_lam=jnp.sum(pbw.lam) - jnp.sum(pb0.lam),
                win_tl=jnp.stack([pbw.tl_s, pbw.tl_c, pbw.tdet, pbw.tm]), win_ts2=pbw.ts2)


def make_policy(suite, bc, cfg_w, power_w, t_max):
    def policy(sp, b, rs, robot, ss, key, ctx):
        return plan(sp, b, rs, robot, ss, key, ctx, suite, bc, cfg_w, power_w, t_max)

    def plan_value(sp, b, rs, robot, ss, key, ctx):
        """Score of the best macro-action sequence with this ctx's tables: the objective's own value of the situation
        (used to choose the ROV altitude by the objective, EpisodeCfg.alt_mode 1)."""
        _, _, dbg = plan(sp, b, rs, robot, ss, key, ctx, suite, bc, cfg_w, power_w, t_max, debug=True)
        return jnp.max(dbg["score"])
    policy.plan_value = plan_value
    return policy
