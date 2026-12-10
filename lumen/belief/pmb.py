"""Per-robot belief: occupancy + Poisson multi-Bernoulli targets (SYSTEM.md D7), in JAX with fixed slots.

Undetected targets: Poisson intensity `lam` [my, mx] (expected count per coarse cell). Detected targets: NB
Bernoulli slots (existence r, 2-D constant-velocity Kalman state with velocity decay, scalar height filter, shape
and colour posteriors, label). Per sensor per step:
  predict -> (per sensor) associate detections greedily by likelihood ratio against clutter + new-target density
  -> Kalman/existence/class updates -> spawn new Bernoullis from unassociated detections (PMB rule
  r = nu / (kappa + nu)) -> missed-detection updates r <- r (1 - pD) / (1 - r pD), lam <- lam (1 - pD).
pD everywhere comes from belief/model.py (believed pose, estimated medium, believed LOS), never from truth.
References: Williams 2015 (TOMB/P), Garcia-Fernandez et al. 2018 (PMBM), Bostrom-Rost et al. 2021/2022 (grid PPP).
Constants: docs/SOURCES.md belief.*.
"""
from __future__ import annotations

import math
import os as _os
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..world import catalog as C
from ..world.raycast import ray_pclear
from . import model as M

L_FREE, L_OCC, L_CLAMP = -0.4, 0.85, 4.0   # inverse sensor model log-odds (SOURCES belief.occ)


@dataclass(frozen=True)
class BeliefCfg:
    nb: int = 48                 # Bernoulli slots
    lam_f: int = 4               # coarse factor of the intensity grid over the map raster
    prior_density: float = 2e-4  # targets per m^2, site-class prior (deliberately not the generator's)
    birth_rate: float = 2e-7     # targets per m^2 per s
    move_speed: float = 0.2      # m/s, spread of undetected targets
    q_acc: float = 0.05          # m/s^2 CV process noise
    # class-conditional target speed spread (m/s) per shape: ball, tall marker, can, person, debris, panel, vehicle.
    # Moored markers swing on a ~1 m watch circle, cans/panels sit still, debris drifts with the current (CV keeps
    # its velocity), people and vehicles manoeuvre. It sets both the birth velocity variance (sum_k ps_k v_k^2) and
    # the OU process noise (q_k = v_k sqrt(2 / v_decay_tau), stationary speed spread v_k). One swimmer-sized noise
    # for every class grew a static can's position variance to metres within a minute of leaving it, so both
    # planners babysat the first find (LOG 2026-12-06). SOURCES belief.v_shape.
    v_shape: tuple = (0.01, 0.01, 0.003, 0.4, 0.1, 0.003, 0.5)
    v_decay_tau: float = 60.0    # s, velocity decorrelation
    r_prune: float = 1e-3
    gate: float = 13.8           # chi2(2) 99.9 %
    report_r: float = 0.5        # picture threshold on existence (tuned per method)
    report_rq: float = 0.2       # and on existence x MAP-class confidence (class-aware picture)
    report_mode: int = 0         # 0: the thresholds above; 1: expected-DetA-optimal reported set (belief/report.py)
    rep_d0: float = 0.0          # report_mode 1: HOTA similarity scale d0 for q_loc (0: q_loc = 1)
    pd_max: float = 0.95         # ceiling on modelled per-look pD (model mismatch: one wrong 'miss' must not erase a track)
    dens_area: float = 2500.0    # m^2: pseudo-area of the density prior (Gamma-Poisson; the prior is worth this much search)
                                 #   OLD (LUMEN_MODEL_OLD=dens); since 2026-12-06 the log-uniform hyperprior below
    dens_lo: float = float(_os.environ.get("LUMEN_DENS_LO", "1e-4"))   # targets/m^2: log-uniform hyperprior on the
    dens_hi: float = float(_os.environ.get("LUMEN_DENS_HI", "1e-2"))   #   site density (two decades of ignorance;
                                 #   prior mean 2.1e-3). ASSUMED, bounds SWEPT. SOURCES belief.dens_hyperprior
    dens_k: float = float(_os.environ.get("LUMEN_DENS_K", "0"))   # > 0: Gamma hyperprior of shape k with the SAME
                                 #   mean as the log-uniform one (CV 1/sqrt(k); worth k / mean m^2 of search, so the
                                 #   first looks dominate sooner). 0: log-uniform (default). Swept, paired (2026-12-07)
    life_s: float = 3600.0
    los_block_m: float = 0.1     # P(an unexplored metre of sight line is blocked): site-class obstacle fraction for
                                 #   believed line of sight (los_occ). ASSUMED, to be swept (0.03-0.3). Since
                                 #   2026-12-06 only the mean of the weak prior of the learned hazard (los_hazard)
    los_prior_n: float = float(_os.environ.get("LUMEN_LOS_PRIOR_N", "400"))   # prior strength in directed cell steps (~100 explored cells); SWEPT
                                 #   {50, 400, 3000}. SOURCES belief.los_hazard


class Tracks(NamedTuple):
    r: jnp.ndarray       # [NB]
    x: jnp.ndarray       # [NB, 4] px py vx vy (believed frame)
    P: jnp.ndarray       # [NB, 4, 4]
    z: jnp.ndarray       # [NB]
    zv: jnp.ndarray      # [NB]
    ps: jnp.ndarray      # [NB, N_SHAPE]
    pc: jnp.ndarray      # [NB, N_COLOUR]
    label: jnp.ndarray   # [NB] int, -1 empty
    t_last: jnp.ndarray  # [NB] last detection time
    seen: jnp.ndarray    # [NB] int bitmask of sensor slots that detected it
    ck: jnp.ndarray      # [NB, N_SHAPE, 3] per-class 1-axis (pos var, pos-vel cov, vel var): each class hypothesis's own
                         #   motion noise (P above is the moment-matched mixture, kept for gating; the planner reads ck)
    pb: jnp.ndarray = None  # [NB] P(sight line to the track is blocked | it exists): persistent occlusion (losmix,
                         #   2026-12-07). 0 after a detection; raised by misses; relaxes to the believed-LOS prior as the
                         #   sight line sweeps (update_sensor). None: not carried (independent per-look misses)


class Belief(NamedTuple):
    occ: jnp.ndarray     # [ny, nx] log-odds
    lam: jnp.ndarray     # [my, mx]
    tr: Tracks
    next_label: jnp.ndarray
    med: M.MediumEst
    t: jnp.ndarray
    stall: jnp.ndarray   # [ny, nx] bool: cells where the robot stalled (persistent keep-out, plan/nav.py)
    dens: jnp.ndarray    # current posterior target density (1/m^2) behind lam (learned online, update_density)


def init(cfg_w, bc: BeliefCfg, med: M.MediumEst):
    ny, nx, h = cfg_w.ny, cfg_w.nx, cfg_w.h
    my, mx = ny // bc.lam_f, nx // bc.lam_f
    cell_a = (h * bc.lam_f) ** 2
    nb = bc.nb
    tr = Tracks(r=jnp.zeros(nb), x=jnp.zeros((nb, 4)), P=jnp.tile(jnp.eye(4), (nb, 1, 1)), z=jnp.zeros(nb),
                zv=jnp.ones(nb), ps=jnp.full((nb, C.N_SHAPE), 1.0 / C.N_SHAPE),
                pc=jnp.full((nb, C.N_COLOUR), 1.0 / C.N_COLOUR), label=jnp.full(nb, -1, jnp.int32),
                t_last=jnp.zeros(nb), seen=jnp.zeros(nb, jnp.int32),
                ck=jnp.tile(jnp.array([1.0, 0.0, 0.0]), (nb, C.N_SHAPE, 1)), pb=jnp.zeros(nb))
    d0 = density_post(bc, 0.0, 0.0)
    return Belief(occ=jnp.zeros((ny, nx)), lam=jnp.full((my, mx), d0 * cell_a), tr=tr,
                  next_label=jnp.zeros((), jnp.int32), med=med, t=jnp.zeros(()),
                  stall=jnp.zeros((ny, nx), bool), dens=jnp.asarray(d0, jnp.float32))


DENS_GRID = 64


def density_post(bc: BeliefCfg, n, a_s):
    """Posterior mean site density (targets/m^2) after finding n targets (sum of existences) in an effectively
    searched area a_s (m^2). Since 2026-12-06: log-uniform hyperprior on [dens_lo, dens_hi] (the robot knows neither
    the site nor its density within two decades), Poisson likelihood rho^n exp(-rho a_s), quadrature on a log grid.
    Before any search it is the hyperprior mean (2.1e-3 /m^2); searched empty water pulls it down within a few
    hundred m^2, finds pull it up. The old Gamma prior (mean prior_density = 2e-4 worth dens_area = 2500 m^2) held the
    ROV estimate 8x below the site for the first minutes (filter predicted new targets at 1/4 of the realised rate).
    LUMEN_MODEL_OLD=dens restores it."""
    if M.old("dens"):
        post = (bc.prior_density * bc.dens_area + n) / (bc.dens_area + a_s)
        return jnp.clip(post, 0.1 * bc.prior_density, 50.0 * bc.prior_density)
    if bc.dens_k > 0:      # weaker prior, mean unchanged (Gamma-Poisson conjugate)
        m0 = (bc.dens_hi - bc.dens_lo) / math.log(bc.dens_hi / bc.dens_lo)
        return (bc.dens_k + n) / (bc.dens_k / m0 + a_s)
    rho = jnp.exp(jnp.linspace(jnp.log(bc.dens_lo), jnp.log(bc.dens_hi), DENS_GRID))
    lw = n * jnp.log(rho) - rho * a_s           # uniform in log rho: the prior is flat on this grid
    w = jax.nn.softmax(lw)
    return jnp.sum(w * rho)


def occ_prob(b):
    return jax.nn.sigmoid(b.occ)


def los_occ(b, bc: BeliefCfg, h):
    """Per-cell blocking probability for believed line of sight. An unexplored cell (log-odds 0) blocks with the
    site-class prior p_u = 1 - (1 - los_block_m)^h; free evidence scales it toward 0, occupied evidence raises it
    toward 1 as the occupancy posterior does (a mapped wall stays opaque: clamp 4 -> 0.97 vs 0.98). The occupancy
    log-odds (frontiers, keep-out) are unchanged. Reading sigmoid(occ) directly treated every unexplored 0.5 m cell
    as a coin-flip wall: believed visibility through 4 m of unexplored water was 0.5^8 (ROV) and a robot without a
    range sensor believed its camera could see nothing it had not already mapped (ROV cam+lamps ablation)."""
    p_u = los_hazard(b, bc, h)
    q = jax.nn.sigmoid(b.occ)
    return jnp.where(b.occ <= 0, 2.0 * q * p_u, p_u + (1.0 - p_u) * (2.0 * q - 1.0))


LOS_EXPLORED = 1.0      # |log-odds| above which a cell counts as mapped for the hazard estimate (p < 0.27 or > 0.73)


def los_hazard(b, bc: BeliefCfg, h):
    """Probability that a sight line entering one unexplored cell is blocked there, learned from the robot's own map
    (2026-12-06; LUMEN_MODEL_OLD=los: the fixed site prior 1 - (1 - los_block_m)^h). Over the mapped part of the
    raster, count directed steps from a mapped-free cell into a mapped neighbour (4-connected) and how many of them
    enter a mapped-occupied cell: hits / steps is the per-cell hazard of a straight line through this site (inverse
    mean free path; clustered obstacles such as a shoreline count once per boundary, not per cell). Beta-binomial with
    a weak prior of mean 1 - (1 - los_block_m)^h worth los_prior_n steps, so an unmapped site starts at the old value.
    Open water (ASV lake): hazard ~0.01 per 1 m cell instead of 0.1."""
    p0 = 1.0 - (1.0 - bc.los_block_m) ** h
    if M.old("los"):
        return p0
    free = b.occ < -LOS_EXPLORED
    occd = b.occ > LOS_EXPLORED
    mapped = free | occd
    steps = jnp.zeros(())
    hits = jnp.zeros(())
    for a_, b_ in ((free[:, :-1], (mapped[:, 1:], occd[:, 1:])), (free[:, 1:], (mapped[:, :-1], occd[:, :-1])),
                   (free[:-1, :], (mapped[1:, :], occd[1:, :])), (free[1:, :], (mapped[:-1, :], occd[:-1, :]))):
        steps = steps + jnp.sum(a_ & b_[0])
        hits = hits + jnp.sum(a_ & b_[1])
    return (hits + bc.los_prior_n * p0) / (steps + bc.los_prior_n)


def lam_centres(cfg_w, bc):
    my, mx = cfg_w.ny // bc.lam_f, cfg_w.nx // bc.lam_f
    s = cfg_w.h * bc.lam_f
    ys, xs = jnp.meshgrid((jnp.arange(my) + 0.5) * s, (jnp.arange(mx) + 0.5) * s, indexing="ij")
    return jnp.stack([xs.ravel(), ys.ravel()], axis=1)       # [my*mx, 2]


def coarse_free(b, bc):
    """Believed free fraction of each coarse cell (targets cannot sit inside obstacles)."""
    p = occ_prob(b)
    ny, nx = p.shape
    f = bc.lam_f
    return 1.0 - p[: ny // f * f, : nx // f * f].reshape(ny // f, f, nx // f, f).mean(axis=(1, 3))


# ------------------------------------------------------------------------------------------------ predict
def update_density(b: Belief, bc: BeliefCfg, cfg_w):
    """Learn the site's target density online (REALITY: the target count is unknown). Gamma-Poisson posterior:
    density = (prior * A0 + targets found) / (A0 + area effectively searched), A0 = bc.dens_area. Searched area = sum
    over free cells of the fraction of the cell's prior intensity already cleared by looks; targets found = sum of
    track existences. lam is rescaled to the posterior, so finding targets in a small searched area raises the value of
    further search (both planners parked after one identification when the fixed prior was 8x below the site)."""
    s = cfg_w.h * bc.lam_f
    cell_a = s * s
    free = coarse_free(b, bc)
    lam0 = b.dens * cell_a
    cleared = jnp.clip(1.0 - b.lam / jnp.maximum(lam0, 1e-12), 0.0, 1.0)
    a_s = jnp.sum(cleared * free) * cell_a
    n = jnp.sum(b.tr.r)
    post = density_post(bc, n, a_s)
    return b._replace(lam=b.lam * post / b.dens, dens=post)


def _ck_predict(ck, bc, dt):
    """Per-class OU-velocity prediction of the 1-axis (p, c, v) covariance; q_k = v_k^2 * 2 / tau."""
    a = jnp.exp(-dt / bc.v_decay_tau)
    qk = (jnp.asarray(bc.v_shape, jnp.float32) ** 2 * (2.0 / bc.v_decay_tau))[None, :]
    p, c, v = ck[..., 0], ck[..., 1], ck[..., 2]
    p2 = p + 2 * dt * c + dt * dt * v + qk * dt ** 3 / 3
    c2 = a * (c + dt * v) + qk * dt ** 2 / 2
    v2 = a * a * v + qk * dt
    return jnp.stack([p2, c2, v2], -1)


def _ck_update(ck, R):
    """Scalar Kalman position update of every class hypothesis; R [N] measurement variance per axis."""
    p, c, v = ck[..., 0], ck[..., 1], ck[..., 2]
    s = p + R[:, None]
    return jnp.stack([p - p * p / s, c - p * c / s, v - c * c / s], -1)


def _ck_birth(R, bc):
    v = jnp.asarray(bc.v_shape, jnp.float32) ** 2
    return jnp.stack([jnp.broadcast_to(R[:, None], (R.shape[0], v.shape[0])), jnp.zeros((R.shape[0], v.shape[0])),
                      jnp.broadcast_to(v[None], (R.shape[0], v.shape[0]))], -1)


def frame_q(hull, rs, dt):
    """Drift rate (m^2/s per horizontal axis) of the robot's own navigation frame, from its nav spec and its own
    odometry. GNSS: OU error, 2 sigma^2 / tau. Dead reckoning: the odometry error model of platform/robot.step, a
    per-step error of nav_drift x step length per axis, i.e. variance (nav_drift |v| dt)^2 per step at the robot's
    measured speed |v| (DVL / odometry), so nav_drift^2 |v|^2 dt per second. Before 2026-12-06 (LUMEN_MODEL_OLD=navq) a
    constant (nav_drift x 0.5 v_max)^2: half the real rate at v_max and too high when slow or holding."""
    gnss = 2 * hull.nav_sigma ** 2 / jnp.maximum(hull.nav_tau, 1.0)
    if M.old("navq"):
        dr = (hull.nav_drift * 0.5 * hull.v_max) ** 2
    else:
        dr = (hull.nav_drift * jnp.linalg.norm(rs.vel)) ** 2 * dt
    return jnp.where(hull.nav_kind == 0, gnss, dr)


def predict(b: Belief, bc: BeliefCfg, cfg_w, dt, frame_q=0.0):
    """frame_q (m^2/s): drift rate of the robot's own navigation frame (from its nav spec). A static object's
    believed position drifts with the nav error, so every track's position variance grows by frame_q dt."""
    tr = b.tr
    a = jnp.exp(-dt / bc.v_decay_tau)
    F = jnp.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, a, 0], [0, 0, 0, a]], jnp.float32)
    q = tr.ps @ (jnp.asarray(bc.v_shape, jnp.float32) ** 2) * (2.0 / bc.v_decay_tau)   # [NB] q_k^2 mixture
    Q1 = jnp.array([[dt ** 3 / 3, 0, dt ** 2 / 2, 0], [0, dt ** 3 / 3, 0, dt ** 2 / 2],
                    [dt ** 2 / 2, 0, dt, 0], [0, dt ** 2 / 2, 0, dt]], jnp.float32)
    x = tr.x @ F.T
    P = jnp.einsum("ij,njk,lk->nil", F, tr.P, F) + q[:, None, None] * Q1[None]
    P = P.at[:, 0, 0].add(frame_q * dt).at[:, 1, 1].add(frame_q * dt)
    r = tr.r * jnp.exp(-dt / bc.life_s)
    W, H = cfg_w.extent
    inside = (x[:, 0] > -5.0) & (x[:, 0] < W + 5.0) & (x[:, 1] > -5.0) & (x[:, 1] < H + 5.0)
    r = jnp.where(inside, r, 0.0)            # targets live in the mapped area; a track leaving it has diverged
    s = cfg_w.h * bc.lam_f
    kd = jnp.minimum(0.24, bc.move_speed * dt / s)
    lam = b.lam
    lp = jnp.pad(lam, 1, mode="edge")                        # reflective edges, no wrap-around
    nb4 = (lp[:-2, 1:-1] + lp[2:, 1:-1] + lp[1:-1, :-2] + lp[1:-1, 2:]) / 4.0
    lam = (1 - kd) * lam + kd * nb4 + bc.birth_rate * s * s * dt
    # ck omits the frame drift: it is common to every track and a re-observation in the drifted frame does not remove
    # it, so it must not make watching a found target look valuable to the planner
    return b._replace(tr=tr._replace(x=x, P=P, r=r, ck=_ck_predict(tr.ck, bc, dt)), lam=lam, t=b.t + dt)


# ------------------------------------------------------------------------------------------------ update
def _horiz_R(sig_r, sig_xr, sensor_xy, z_xy):
    d = z_xy - sensor_xy
    u = d / jnp.maximum(jnp.linalg.norm(d), 1e-6)
    v = jnp.array([-u[1], u[0]])
    return sig_r ** 2 * jnp.outer(u, u) + sig_xr ** 2 * jnp.outer(v, v) + 1e-4 * jnp.eye(2)


def _meas_cov(sig_r, sig_xr, sig_z, spos, p):
    """Horizontal covariance [2, 2] and height variance of one detection at believed point p [3] from a sensor at
    spos [3] (assoc, 2026-12-07). A sensor's range error lies along its 3-D line of sight (sense/measure.look: range
    sigma_r along the slant ray, cross-range horizontal, sigma_z vertical), so a pitched sensor's range error splits
    into horizontal (cos el) and height (sin el). The camera's monocular range sigma (0.3 r) dominates its pixel
    height sigma: projecting it all onto the horizontal plane overstated the horizontal R and left the track's height
    precise to centimetres while it was off by decimetres (ROV dev seeds: camera height error rms 0.37 m, correlation
    with the along-range error -0.76); the sonar's narrow vertical beam then gated those tracks at pD 0."""
    d = p - spos
    dh = jnp.maximum(jnp.linalg.norm(d[:2]), 1e-6)
    r3 = jnp.maximum(jnp.linalg.norm(d), 1e-6)
    ce, se = dh / r3, d[2] / r3
    u = d[:2] / dh
    v = jnp.array([-u[1], u[0]])
    Rh = (sig_r * ce) ** 2 * jnp.outer(u, u) + sig_xr ** 2 * jnp.outer(v, v) + 1e-4 * jnp.eye(2)
    return Rh, sig_z ** 2 + (sig_r * se) ** 2


VF_NODES = jnp.sqrt(3.0) * jnp.array([-1.0, 0.0, 1.0])       # 3-point Gauss-Hermite in height (as C_NODES)
VF_WEIGHTS = jnp.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])


def _vfov_exp(slot, robot, rs, xy, z, zv, hgt, is_asv):
    """Expected vertical-FOV gate over a hypothesis' height uncertainty N(z, zv); xy [N, 2], z, zv, hgt [N] (assoc).
    The gate is a hard edge; at a point estimate a height error of a few decimetres flips it (the sonar's +-10 deg
    beam is +-0.9 m tall at 5 m)."""
    from ..plan import tables as TB
    n = z.shape[0]
    zz = z[None] + jnp.sqrt(jnp.maximum(zv, 0.0))[None] * VF_NODES[:, None]
    p3 = jax.vmap(lambda a, c, hh: M.hyp_point(a, c, is_asv, hh))(jnp.tile(xy, (3, 1)), zz.reshape(-1), jnp.tile(hgt, 3))
    return (VF_WEIGHTS[:, None] * TB.vfov(slot, robot, rs, p3).reshape(3, n)).sum(0)


def _attr_lik(p, report, n, match):
    """Likelihood vector over n values given a report; p clamped to >= 1/n; report -1 -> ones."""
    p = jnp.clip(p, 1.0 / n, 0.999)
    lik = jnp.where(match, p, (1 - p) / (n - 1))
    return jnp.where(report >= 0, lik, 1.0)


def _colour_lik_illum(p, report, share, e_rgb):
    """Colour likelihood [D, N_COLOUR] over the true colour given a report, with the error mass placed by the
    illuminant-biased colour-error law (sense/colour.py wrong_colour_probs): a wrong report of a target whose light is
    a fraction `share` ambient (believed, per detection [D]) leans toward the ambient illuminant's hue (e_rgb [3], the
    ambient's band response relative to the lamp's). share 0 (lamp-lit) gives the uniform law of _attr_lik exactly.
    p [D, 1] believed P(correct colour report); report [D, 1] (-1 -> ones)."""
    from ..sense import colour as COL
    n = C.N_COLOUR
    p = jnp.clip(p, 1.0 / n, 0.999)
    W = jax.vmap(lambda a: jax.vmap(lambda k: COL.wrong_colour_probs(k, e_rgb, a))(jnp.arange(n)))(share)   # [D, true, rep]
    rep = jnp.clip(report[:, 0], 0, n - 1)
    w_rep = jnp.take_along_axis(W, rep[:, None, None], axis=2)[:, :, 0]                                  # [D, true]
    lik = jnp.where(jnp.arange(n)[None] == report, p, (1 - p) * w_rep)
    return jnp.where(report >= 0, lik, 1.0)


def _ambient_share(b, robot, rs, pts, is_water):
    """Believed ambient share of each point's illuminance [N]: the measured ambient lux (b.med.ambient_lux) against the
    robot's own lamp illuminance at the point (its commanded lamps, believed pose, believed extinction; no occluder
    knowledge). Robot-side quantities only."""
    from ..sense import colour as COL
    from ..sense.measure import medium_from, robot_lights
    med = medium_from(is_water, b.med.c530, b.med.inv_vis, b.med.ambient_lux)
    lights = robot_lights(robot, rs, believed=True)
    e_lamp = jax.vmap(lambda q: COL.lamp_lux(lights, jnp.ones(lights.pos.shape[0]), q, med.c[1]))(pts)
    e_amb = jnp.maximum(b.med.ambient_lux, 0.0)
    return e_amb / jnp.maximum(e_amb + e_lamp, 1e-12)


def _hv(slot, robot, rs, omni):
    """Sensor-frame horizontal FOV for table reads (tables.eval_points hv); None: LUMEN_MODEL_OLD=hfov or omni."""
    from ..plan import tables as TB
    on = _os.environ.get("LUMEN_HFOV", "0") == "1" and not M.old("hfov")
    return TB.hview(slot, robot, rs) if (on and omni is not True) else None


def _tab_caps(tab, omni, spos, yaw, lev_idx, pts, shape_idx, occ_p, h, n_los=96, p_dark=None, hv=None):
    """Table capability at believed points pts [N,3] with believed line of sight (occupancy belief).
    p_dark [N]: the hypotheses' own probability of being black (a track's colour posterior); None: the table's
    colour-prior expectation. hv: sensor-frame horizontal FOV (_hv)."""
    from ..plan import tables as TB
    c = TB.belief_points(tab, omni, spos, yaw, pts, shape_idx, lev_idx, hv=hv)
    if p_dark is not None and tab.pd_dark is not None:
        cn = TB.belief_points(tab, omni, spos, yaw, pts, shape_idx, lev_idx, pd=tab.pd_nom, hv=hv)["pd"]
        cd = TB.belief_points(tab, omni, spos, yaw, pts, shape_idx, lev_idx, pd=tab.pd_dark, hv=hv)["pd"]
        c["pd"] = (1.0 - p_dark) * cn + p_dark * cd
    los = jax.vmap(lambda p3: ray_pclear(occ_p, h, spos, p3, n_los))(pts)
    c["pd_vis"] = c["pd"]
    c["pd"] = c["pd"] * los
    c["los"] = los
    for k in ("sig_xr", "sig_r", "sig_z"):
        c[k] = jnp.clip(c[k], 0.02, 10.0)
    return c


# Persistent occlusion (losmix, 2026-12-07). Whether a sight line is blocked is geometry, not a per-look coin: a
# target behind a pier stays behind it while the robot holds its bearing, so k misses are not k independent pieces of
# evidence against existence. Each track carries P(blocked | exists) = pb; a look misses with 1 - (1 - pb) pD' (pD'
# without line of sight), the same marginal as the independent model when pb equals the believed-LOS prior; a miss
# raises pb (Bayes), a detection sets it to 0. The sight line sweeps across obstacles as the robot and the target move
# sideways relative to each other, so pb relaxes to the believed-LOS prior (1 - LOS) with the lateral relative
# displacement at the target: exp(-|v_rel x u| dt / LOS_DECORR_M). LOS_DECORR_M 2 m: the size of the obstacles that
# block a harbour sight line (pier piles to moored hulls) ASSUMED, SWEPT 0.5-8 (env LUMEN_LOS_DECORR).
# LUMEN_MODEL_OLD=losmix: independent misses (pb not used).
LOS_DECORR_M = float(_os.environ.get("LUMEN_LOS_DECORR", "2.0"))


DEBUG_NAN = False          # diagnostic hook (LOG 2026-12-06 NaN hunt); static, off in all runs


def _nan_dump(si, r, x, P, z, ps, pd_tr, cap_pd, vf, hit, r2, kappa, nu, r_new, spawn, valid, dpos, ps0, Rd):
    import numpy as np
    bad = np.where(~np.isfinite(r2))[0]
    if len(bad) == 0 or getattr(_nan_dump, "done", False):
        return
    _nan_dump.done = True
    i = bad[0]
    np.set_printoptions(precision=4, suppress=True)
    print("NaN slot", si, "track", i, "hit", hit[i], "r_in", r[i], "pd_tr", pd_tr[i], "cap_pd", cap_pd[i], "vf", vf[i])
    print(" x", x[i], "z", z[i], "ps", ps[i], "\n P", P[i])
    print(" nonfinite in: r", (~np.isfinite(r)).sum(), "x", (~np.isfinite(x)).sum(), "P", (~np.isfinite(P)).sum(),
          "pd_tr", (~np.isfinite(pd_tr)).sum(), "kappa", (~np.isfinite(kappa[valid])).sum(), "nu", (~np.isfinite(nu[valid])).sum(),
          "r_new", (~np.isfinite(r_new[valid])).sum(), "ps0", (~np.isfinite(ps0[valid])).sum(), "Rd", (~np.isfinite(Rd[valid])).sum())
    print(" kappa", kappa[valid], "nu", nu[valid], "\n dets", dpos[valid])


def track_p_dark(tr, is_asv):
    """P(track is black): the class-conditional colour prior (model.DARK_PRIOR, expected over the shape posterior)
    updated by the track's colour evidence. tr.pc starts uniform over colours, so its likelihood ratio for black is
    (pc_B / (1/NC)) / ((1 - pc_B) / (1 - 1/NC)); a track never colour-classified keeps the class prior, the same
    prior the tables' lambda expectation uses."""
    w = jnp.clip(tr.ps @ jnp.asarray(M.DARK_PRIOR["asv" if is_asv else "rov"]) * M.DARK_PRIOR_SCALE, 0.0, 1.0)
    u = 1.0 / C.N_COLOUR
    pb = jnp.clip(tr.pc[:, C.BLACK], 1e-6, 1.0 - 1e-6)
    lr = (pb / u) / ((1.0 - pb) / (1.0 - u))
    return w * lr / (w * lr + 1.0 - w)


def update_sensor(b: Belief, bc: BeliefCfg, cfg_w, slot, slot_idx, robot, rs, dets, lam_pd, is_water, tab, omni,
                  debug=False):
    """Update the belief with one sensor's detections. lam_pd [my*mx] is this sensor's pD at coarse cells.
    tab: this slot's capability table for the epoch (plan/tables.py), the robot's own sensor model.
    debug (static): also return the association internals (diagnostics; run/assoc.py)."""
    from ..plan import tables as TB
    tab = TB.rate_view(tab, TB.extra_rate(robot, rs))      # blur at the camera's own rotation rate (gyro + encoders)
    is_asv = cfg_w.domain == "asv"
    tr = b.tr
    occ_p = los_occ(b, bc, cfg_w.h)
    pose_xy = (rs.pos + rs.nav_err)[:2]
    spos, yaw = TB.sensor_frame(slot, robot, rs)
    lev = TB.level_index(rs.lamp_level[0])
    # per-track pD and p_attr using the MAP shape's nominal physics
    map_shape = jnp.argmax(tr.ps, axis=1)
    hgt = M.NOMINAL.height[map_shape]
    p3_tr = jax.vmap(lambda xy, z, hh: M.hyp_point(xy, z, is_asv, hh))(tr.x[:, :2], tr.z, hgt)
    # a track's pD conditions on its own colour belief (black vs the rest), not on the colour prior
    hv = _hv(slot, robot, rs, omni)
    cap_tr = _tab_caps(tab, omni, spos, yaw, lev, p3_tr, map_shape, occ_p, cfg_w.h, p_dark=track_p_dark(tr, is_asv),
                       hv=hv)
    # OPT-IN (LUMEN_ASSOC=1) since the 32-seed paired A/B (2026-12-07): ROV stack +0.016 auc [+0.003, +0.030], lumen
    # and hernandez ns; ASV lumen -0.016 [-0.027, -0.004]: the cos(el) horizontal R exposes the BALL-row camera range
    # sigma (small / far targets: monocular range error ~5x the believed sigma). rhoriz variant: ROV gain not held
    assoc = _os.environ.get("LUMEN_ASSOC", "0") == "1" and not M.old("assoc")
    if assoc:
        vf_tr = jnp.where(omni, 1.0, _vfov_exp(slot, robot, rs, tr.x[:, :2], tr.z, tr.zv, hgt, is_asv))
    else:
        vf_tr = jnp.where(omni, 1.0, TB.vfov(slot, robot, rs, p3_tr))
    losmix = tr.pb is not None and not M.old("losmix")
    if losmix:
        los_tr = cap_tr["los"]
        pb_tr = tr.pb
        if slot_idx == 0:       # once per step: the sight line sweeps; relax toward this path's believed-LOS prior
            dxy = tr.x[:, :2] - pose_xy
            u = dxy / jnp.maximum(jnp.linalg.norm(dxy, axis=1, keepdims=True), 1e-3)
            v_rel = rs.vel[None, :2] - tr.x[:, 2:4]
            lat = jnp.abs(v_rel[:, 0] * u[:, 1] - v_rel[:, 1] * u[:, 0]) * cfg_w.dt
            a = jnp.exp(-lat / LOS_DECORR_M)
            pb_tr = (1.0 - los_tr) + (pb_tr - (1.0 - los_tr)) * a
        pd_vis = jnp.clip(cap_tr["pd_vis"] * vf_tr, 0.0, bc.pd_max) * (tr.r > 0)
        pd_tr = (1.0 - pb_tr) * pd_vis
    else:
        pd_tr = jnp.clip(cap_tr["pd"] * vf_tr, 0.0, bc.pd_max) * (tr.r > 0)
    # per-detection model quantities (R, p_attr, clutter, new-target density) at the detection point
    cap_d = _tab_caps(tab, omni, spos, yaw, lev, dets.pos, jnp.full(dets.pos.shape[0], C.BALL), occ_p, cfg_w.h, 8,
                      hv=hv)
    if assoc:
        Rd, zs = jax.vmap(lambda sr, sx, sz, p: _meas_cov(sr, sx, sz, spos, p))(cap_d["sig_r"], cap_d["sig_xr"],
                                                                                 cap_d["sig_z"], dets.pos)
        if M.old("rhoriz"):    # height split only; horizontal R with the whole range sigma, as before
            Rd = jax.vmap(lambda sr, sx, z: _horiz_R(sr, sx, pose_xy, z[:2]))(cap_d["sig_r"], cap_d["sig_xr"], dets.pos)
    else:   # OLD: the whole range sigma on the horizontal plane, height from the pixel sigma alone
        Rd = jax.vmap(lambda sr, sx, z: _horiz_R(sr, sx, pose_xy, z[:2]))(cap_d["sig_r"], cap_d["sig_xr"], dets.pos)
        zs = cap_d["sig_z"] ** 2
    rng_d = jnp.linalg.norm(dets.pos[:, :2] - pose_xy, axis=1)
    from ..core.types import ClutterCtx, SensorPose
    from ..sense.measure import medium_from
    med = medium_from(is_water, b.med.c530, b.med.inv_vis, b.med.ambient_lux)
    ctx = ClutterCtx(jnp.asarray(1.0), jnp.asarray(0.0), jnp.asarray(1e3), jnp.asarray(-27.0), jnp.asarray(0.0),
                     jnp.linalg.norm(rs.vel[:2]))      # own speed is known (nav); sea state: nominal 1 (TODO estimate)
    from ..platform.robot import mount_pose
    m = getattr(robot, slot.mount)
    pose = mount_pose(rs, m, rs.cam_pt if slot.pt == "cam" else jnp.zeros(2), believed=True)
    kappa = slot.module.clutter_density(slot.spec, pose, med, ctx, rng_d) + 1e-7
    s = cfg_w.h * bc.lam_f
    my, mx = b.lam.shape
    ci = jnp.clip((dets.pos[:, 1] / s).astype(jnp.int32), 0, my - 1)
    cj = jnp.clip((dets.pos[:, 0] / s).astype(jnp.int32), 0, mx - 1)
    free = coarse_free(b, bc)
    nu = (b.lam * free)[ci, cj] / (s * s) * lam_pd.reshape(my, mx)[ci, cj] + 1e-9
    # likelihoods [D, NB]
    S = tr.P[None, :, :2, :2] + Rd[:, None]
    y = dets.pos[:, None, :2] - tr.x[None, :, :2]
    Sinv = jnp.linalg.inv(S)
    d2 = jnp.einsum("dni,dnij,dnj->dn", y, Sinv, y)
    g = jnp.exp(-0.5 * d2) / (2 * jnp.pi * jnp.sqrt(jnp.linalg.det(S)))
    if assoc:
        # per-pair pD (assoc): a detection's likelihood under a track integrates pD(x) N(z; x, R) over the track, ~ pD
        # over the pair's fused state. The vertical-FOV gate is the part of pD that varies over a track's height
        # uncertainty, so it is taken in expectation over the pair's fused height (track + detection) rather than at
        # the track's prior height. Misses use the track's own height uncertainty (vf_tr above).
        z_pair = (tr.z[None] * zs[:, None] + dets.pos[:, 2:3] * tr.zv[None]) / (zs[:, None] + tr.zv[None])
        zv_pair = tr.zv[None] * zs[:, None] / (zs[:, None] + tr.zv[None])
        D_, NB_ = z_pair.shape
        vf_pair = _vfov_exp(slot, robot, rs, jnp.broadcast_to(tr.x[None, :, :2], (D_, NB_, 2)).reshape(-1, 2),
                            z_pair.reshape(-1), zv_pair.reshape(-1),
                            jnp.broadcast_to(hgt[None], (D_, NB_)).reshape(-1), is_asv).reshape(D_, NB_)
        vf_pair = jnp.where(omni, 1.0, vf_pair)
        if losmix:
            pd_pair = (1.0 - pb_tr)[None] * jnp.clip(cap_tr["pd_vis"][None] * vf_pair, 0.0, bc.pd_max)
        else:
            pd_pair = jnp.clip(cap_tr["pd"][None] * vf_pair, 0.0, bc.pd_max)
        pd_pair = pd_pair * (tr.r[None] > 0)
    else:
        pd_pair = jnp.broadcast_to(pd_tr[None], d2.shape)
    w = tr.r[None] * pd_pair * g
    ratio = w / (kappa + nu)[:, None]
    ok = dets.valid[:, None] & (tr.r[None] > 0) & (d2 < bc.gate)
    ratio = jnp.where(ok, ratio, 0.0)
    D, NB = ratio.shape

    # parallel greedy: 3 rounds of mutual-best matching (each round: detections pick their best free track,
    # each track keeps its best-ratio claimant); equals sequential greedy unless claims chain beyond 3 rounds
    def round_(st, _):
        rat, assign, t_taken = st
        free_d = assign < 0
        m = jnp.where(free_d[:, None] & ~t_taken[None, :], rat, 0.0)
        best_t = jnp.argmax(m, axis=1)
        best_v = jnp.max(m, axis=1)
        claim = jnp.where(best_v > 0.05, best_t, NB)
        claim_v = jnp.where(best_v > 0.05, best_v, 0.0)
        top_v = jnp.zeros(NB + 1).at[claim].max(claim_v)
        win = (claim < NB) & (claim_v >= top_v[claim]) & (claim_v > 0)
        # break exact ties by lowest detection index
        first = jnp.full(NB + 1, D).at[jnp.where(win, claim, NB)].min(jnp.arange(D))
        win = win & (first[claim] == jnp.arange(D))
        assign = jnp.where(win, claim, assign)
        t_taken = t_taken.at[jnp.where(win, claim, NB)].set(True, mode="drop")
        return (rat, assign, t_taken), None

    (_, assign, _), _ = jax.lax.scan(round_, (ratio, jnp.full(D, -1, jnp.int32), jnp.zeros(NB, bool)), None, length=3)
    # Kalman + existence + class updates for assigned pairs (scatter by track)
    has = assign >= 0
    bi = jnp.where(has, assign, 0)
    H = jnp.array([[1, 0, 0, 0], [0, 1, 0, 0]], jnp.float32)
    Pb = tr.P[bi]
    Sb = jnp.einsum("ij,njk,lk->nil", H, Pb, H) + Rd
    K = jnp.einsum("njk,lk,nlm->njm", Pb, H, jnp.linalg.inv(Sb))
    innov = dets.pos[:, :2] - tr.x[bi, :2]
    x_new = tr.x[bi] + jnp.einsum("nij,nj->ni", K, innov)
    IKH = jnp.eye(4)[None] - jnp.einsum("nij,jk->nik", K, H)       # Joseph form: stays PSD in float32
    P_new = jnp.einsum("nij,njk,nlk->nil", IKH, Pb, IKH) + jnp.einsum("nij,njk,nlk->nil", K, Rd, K)
    P_new = 0.5 * (P_new + jnp.swapaxes(P_new, 1, 2))
    wb = w[jnp.arange(D), bi]
    pi = wb / (wb + kappa + nu)
    r_b = tr.r[bi]
    pd_b = pd_pair[jnp.arange(D), bi]
    r_miss = r_b * (1 - pd_b) / (1 - r_b * pd_b + 1e-9)
    r_post = pi + (1 - pi) * r_miss
    z_new = (tr.z[bi] * zs + dets.pos[:, 2] * tr.zv[bi]) / (zs + tr.zv[bi])
    zv_new = tr.zv[bi] * zs / (zs + tr.zv[bi])
    shapes = jnp.arange(C.N_SHAPE)
    warm_of = jnp.asarray([C.SHAPE_PHYS[k]["warm"] for k in range(C.N_SHAPE)])
    pa = jnp.stack([cap_d["p_shape"], cap_d["p_colour"], cap_d["p_warm"]], 1)
    ls = _attr_lik(pa[:, 0:1], dets.attr[:, 0:1], C.N_SHAPE, shapes[None] == dets.attr[:, 0:1])
    lw = jnp.where(dets.attr[:, 2:3] >= 0,
                   jnp.where(warm_of[None] == dets.attr[:, 2:3], jnp.clip(pa[:, 2:3], 0.5, 0.999),
                             1 - jnp.clip(pa[:, 2:3], 0.5, 0.999)), 1.0)
    if is_asv and _os.environ.get("LUMEN_COLOURLIK", "0") == "1" and not M.old("colourlik"):
        # illuminant-aware colour likelihood (2026-12-07): ambient-lit errors lean toward the ambient hue, as the
        # truth law does, at the believed ambient share and the nominal ambient CCT (camera.AMBIENT_CCT_K). ASV only:
        # underwater the ambient colour also depends on the water's Kd, which the robot does not estimate.
        # LUMEN_MODEL_OLD=colourlik: errors spread uniformly over the other colours (before). OPT-IN (LUMEN_COLOURLIK=1)
        # since the 16-seed paired check (2026-12-07): auc -0.003 lumen / -0.003 stack (ns), class-wrong report steps
        # +40 % (lumen): with p_colour below W/(1+W) the law reads a hue neighbour's report as evidence for the other
        # neighbour, and the believed p_colour is the nominal ball's, not each colour hypothesis's own
        from ..sense import colour as _COLR
        pts_d = jax.vmap(lambda xy, z: M.hyp_point(xy, z, is_asv, M.NOMINAL.height[C.BALL]))(dets.pos[:, :2],
                                                                                              dets.pos[:, 2])
        share_d = _ambient_share(b, robot, rs, pts_d, is_water)
        lc = _colour_lik_illum(pa[:, 1:2], dets.attr[:, 1:2], share_d, _COLR.ambient_rgb(_COLR.CCT_DEFAULT))
    else:
        lc = _attr_lik(pa[:, 1:2], dets.attr[:, 1:2], C.N_COLOUR, jnp.arange(C.N_COLOUR)[None] == dets.attr[:, 1:2])
    ps_new = tr.ps[bi] * ls * lw
    ps_new = ps_new / ps_new.sum(1, keepdims=True)
    pc_new = tr.pc[bi] * lc
    pc_new = pc_new / pc_new.sum(1, keepdims=True)
    bit = jnp.int32(1 << slot_idx)
    tgt = jnp.where(has, bi, NB)          # NB = dropped by scatter (mode='drop')

    def sc(arr, val):
        return arr.at[tgt].set(val, mode="drop")

    hit = jnp.zeros(NB, bool).at[tgt].set(True, mode="drop")
    tr2 = Tracks(r=jnp.where(hit, sc(tr.r, r_post), tr.r * (1 - pd_tr) / (1 - tr.r * pd_tr + 1e-9)),
                 x=sc(tr.x, x_new), P=sc(tr.P, P_new), z=sc(tr.z, z_new), zv=sc(tr.zv, zv_new),
                 ps=sc(tr.ps, ps_new), pc=sc(tr.pc, pc_new), label=tr.label,
                 t_last=jnp.where(hit, b.t, tr.t_last), seen=jnp.where(hit, tr.seen | bit, tr.seen),
                 ck=sc(tr.ck, _ck_update(tr.ck[bi], 0.5 * (Rd[:, 0, 0] + Rd[:, 1, 1]))),
                 pb=(jnp.where(hit, 0.0, pb_tr / jnp.maximum(1.0 - (1.0 - pb_tr) * pd_vis, 1e-9)) if losmix
                     else tr.pb))
    # spawn from unassigned valid detections
    r_new = nu / (kappa + nu)
    spawn = dets.valid & ~has & (r_new > 1e-3)
    prior_s = jnp.full(C.N_SHAPE, 1.0 / C.N_SHAPE)
    ps0 = prior_s[None] * ls * lw
    ps0 = ps0 / ps0.sum(1, keepdims=True)
    pc0 = lc / lc.sum(1, keepdims=True)
    v0 = ps0 @ (jnp.asarray(bc.v_shape, jnp.float32) ** 2)        # [D] class-mixture speed variance

    # parallel spawning: k-th strongest spawning detection -> k-th lowest-existence slot, if it beats that slot
    order_d = jnp.argsort(-jnp.where(spawn, r_new, -1.0))
    order_s = jnp.argsort(tr2.r)
    K = min(D, NB)
    dk = order_d[:K]
    sk = order_s[:K]
    do = spawn[dk] & (tr2.r[sk] < r_new[dk])
    newlab = b.next_label + jnp.cumsum(do) - 1
    tgt_s = jnp.where(do, sk, NB)
    P0 = jnp.zeros((K, 4, 4)).at[:, :2, :2].set(Rd[dk]).at[:, 2, 2].set(v0[dk]).at[:, 3, 3].set(v0[dk])

    def put(a, v):
        return a.at[tgt_s].set(v, mode="drop")

    if DEBUG_NAN:
        jax.debug.callback(_nan_dump, slot_idx, tr.r, tr.x, tr.P, tr.z, tr.ps, pd_tr, cap_tr["pd"], vf_tr, hit, tr2.r,
                           kappa, nu, r_new, spawn, dets.valid, dets.pos, ps0, Rd)
    tr3 = Tracks(r=put(tr2.r, r_new[dk]), x=put(tr2.x, jnp.concatenate([dets.pos[dk, :2], jnp.zeros((K, 2))], 1)),
                 P=put(tr2.P, P0), z=put(tr2.z, dets.pos[dk, 2]), zv=put(tr2.zv, zs[dk] + 0.01),
                 ps=put(tr2.ps, ps0[dk]), pc=put(tr2.pc, pc0[dk]), label=put(tr2.label, newlab),
                 t_last=put(tr2.t_last, jnp.full(K, b.t)), seen=put(tr2.seen, jnp.full(K, bit)),
                 ck=put(tr2.ck, _ck_birth(0.5 * (Rd[dk, 0, 0] + Rd[dk, 1, 1]), bc)),
                 pb=None if tr2.pb is None else put(tr2.pb, jnp.zeros(K)))
    nl = b.next_label + do.sum().astype(jnp.int32)
    # missed-detection update of the undetected intensity
    lam = b.lam * (1 - jnp.clip(lam_pd.reshape(my, mx), 0.0, 0.999))
    tr3 = tr3._replace(r=jnp.where(tr3.r < bc.r_prune, 0.0, tr3.r))
    tr3 = tr3._replace(label=jnp.where(tr3.r > 0, tr3.label, -1))
    b_out = b._replace(tr=tr3, lam=lam, next_label=nl)
    if debug:
        spawned = jnp.zeros(D, bool).at[dk].set(do)
        return b_out, dict(d2=d2, ratio=ratio, w=w, ok=ok, assign=assign, spawned=spawned, pd_tr=pd_tr, vf_tr=vf_tr, pd_pair=pd_pair,
                           kappa=kappa, nu=nu, Rd=Rd, r_new=r_new, slot_of=jnp.zeros(D, jnp.int32).at[dk].set(sk))
    return b_out


def lam_pd(b: Belief, bc: BeliefCfg, cfg_w, slot, robot, rs, tab, omni, n_los=48, alt=None):
    """This sensor's prior-mixture pD at every coarse cell centre (table model, believed LOS, nominal types)."""
    from ..plan import tables as TB
    tab = TB.rate_view(tab, TB.extra_rate(robot, rs))      # blur at the camera's own rotation rate (gyro + encoders)
    is_asv = cfg_w.domain == "asv"
    occ_p = los_occ(b, bc, cfg_w.h)
    cen = lam_centres(cfg_w, bc)
    spos, yaw = TB.sensor_frame(slot, robot, rs)
    lev = TB.level_index(rs.lamp_level[0])
    z_h = (rs.pos + rs.nav_err)[2] - (TB.ROV_ALT if alt is None else alt)   # ROV hypotheses on the believed seabed
    n = cen.shape[0]
    pd = jnp.zeros(n)
    los = None
    for i, k in enumerate(M.LAM_SHAPES):
        hh = M.NOMINAL.height[int(k)]
        pts = jax.vmap(lambda xy: M.hyp_point(xy, z_h, is_asv, hh))(cen)
        if los is None:      # one LOS per cell (shape heights differ by < 1 m)
            los = jax.vmap(lambda p3: ray_pclear(occ_p, cfg_w.h, spos, p3, n_los))(pts)
        c = TB.belief_points(tab, omni, spos, yaw, pts, jnp.full(n, int(k)), lev, hv=_hv(slot, robot, rs, omni))
        vf = jnp.where(omni, 1.0, TB.vfov(slot, robot, rs, pts))
        pd = pd + M.LAM_W[i] * c["pd"] * vf
    return jnp.minimum(pd * los, bc.pd_max)


def merge_duplicates(b: Belief, bc: BeliefCfg):
    """Fuse Bernoullis that describe the same object (e.g. a lidar track with good range and no class and a camera
    track with class and poor range). Same object = Mahalanobis d2 < 4 and compatible class posteriors (Bhattacharyya
    overlap of shape and colour posteriors >= 0.3: uniform vs any one-hot = 0.38, two different one-hots = 0). The
    lower-existence track is fused into its best partner in information form; class posteriors multiply (evidence from
    different looks/sensors); existence = max; seen bitmasks OR."""
    tr = b.tr
    nb = bc.nb
    d = tr.x[:, None, :2] - tr.x[None, :, :2]
    S = tr.P[:, None, :2, :2] + tr.P[None, :, :2, :2]
    d2 = jnp.einsum("abi,abij,abj->ab", d, jnp.linalg.inv(S + 1e-3 * jnp.eye(2)), d)
    bs = jnp.sqrt(tr.ps[:, None, :] * tr.ps[None, :, :]).sum(-1)
    bcol = jnp.sqrt(tr.pc[:, None, :] * tr.pc[None, :, :]).sum(-1)
    compat = (bs >= 0.3) & (bcol >= 0.3)
    both = (tr.r[:, None] > 0.05) & (tr.r[None, :] > 0.05)
    idx = jnp.arange(nb)
    higher = (tr.r[None, :] > tr.r[:, None]) | ((tr.r[None, :] == tr.r[:, None]) & (idx[None, :] < idx[:, None]))
    cand = (d2 < 4.0) & compat & both & higher & (idx[:, None] != idx[None, :])
    kill = jnp.any(cand, axis=1)
    partner = jnp.argmin(jnp.where(cand, d2, jnp.inf), axis=1)
    # a partner that is itself being killed would lose the fused information: only fuse into survivors
    kill = kill & ~kill[partner]
    tgt = jnp.where(kill, partner, nb)
    # fusion: the donors' 2-D positions act as one position measurement of the survivor (information-summed), applied
    # as a full Kalman update so the position-velocity cross-covariance and the velocity block shrink consistently.
    # Replacing only the position block (as before) left |P_pv|^2 > P_pp P_vv: P went indefinite, prediction drove its
    # diagonal negative and the association likelihood NaN (LOG 2026-12-06 NaN hunt).
    Pi = tr.P[:, :2, :2] + 1e-4 * jnp.eye(2)
    Yi = jnp.linalg.inv(Pi)
    yi = jnp.einsum("nij,nj->ni", Yi, tr.x[:, :2])
    Yd = jnp.zeros_like(Yi).at[tgt].add(Yi, mode="drop")          # donor information per receiver
    yd = jnp.zeros_like(yi).at[tgt].add(yi, mode="drop")
    recv = jnp.zeros(nb, bool).at[tgt].set(True, mode="drop")
    Rm = jnp.linalg.inv(Yd + jnp.where(recv, 0.0, 1.0)[:, None, None] * jnp.eye(2))   # identity for non-receivers
    zm = jnp.einsum("nij,nj->ni", Rm, yd)
    Sm = tr.P[:, :2, :2] + Rm
    Km = jnp.einsum("nik,nkj->nij", tr.P[:, :, :2], jnp.linalg.inv(Sm))              # [nb, 4, 2]
    xf = tr.x + jnp.einsum("nij,nj->ni", Km, zm - tr.x[:, :2])
    Pf = tr.P - jnp.einsum("nij,njk->nik", Km, tr.P[:, :2, :])
    Pf = 0.5 * (Pf + jnp.swapaxes(Pf, 1, 2))
    lps = jnp.log(jnp.clip(tr.ps, 1e-6, 1.0))
    lpc = jnp.log(jnp.clip(tr.pc, 1e-6, 1.0))
    lps = lps.at[tgt].add(lps, mode="drop")
    lpc = lpc.at[tgt].add(lpc, mode="drop")
    ps = jax.nn.softmax(lps, axis=1)
    pc = jax.nn.softmax(lpc, axis=1)
    r_max = tr.r.at[tgt].max(tr.r, mode="drop")
    seen = tr.seen | jnp.zeros(nb, jnp.int32).at[tgt].max(tr.seen, mode="drop")   # exact for <= 1 donor per track
    t_last = tr.t_last.at[tgt].max(tr.t_last, mode="drop")
    P = jnp.where(recv[:, None, None], Pf, tr.P)
    x = jnp.where(recv[:, None], xf, tr.x)
    yk = 1.0 / jnp.maximum(tr.ck[..., 0], 1e-6)
    pk = 1.0 / yk.at[tgt].add(yk, mode="drop")
    ck = tr.ck.at[..., 0].set(jnp.where(recv[:, None], pk, tr.ck[..., 0]))
    tr = tr._replace(x=x, P=P, ps=jnp.where(recv[:, None], ps, tr.ps), pc=jnp.where(recv[:, None], pc, tr.pc), ck=ck,
                     r=jnp.where(kill, 0.0, r_max), label=jnp.where(kill, -1, tr.label), seen=seen, t_last=t_last)
    return b._replace(tr=tr)


def update_occupancy(b: Belief, cfg_w, rays, n_samp=None):
    h = cfg_w.h
    ny, nx = b.occ.shape
    rmax = jnp.max(rays.rng) + h
    n = n_samp or int(2 * 120 / h)
    ts = (jnp.arange(n) + 0.5) / n
    s = ts[None, :] * rmax                                                   # [1, n]
    pts = rays.origin[None, None, :2] + s[..., None] * rays.dirs[:, None, :2]  # [B, n, 2]
    j = jnp.clip((pts[..., 0] / h).astype(jnp.int32), 0, nx - 1)
    i = jnp.clip((pts[..., 1] / h).astype(jnp.int32), 0, ny - 1)
    free = (s < (rays.rng[:, None] - h)) & (rays.rng[:, None] > 0)
    delta = jnp.zeros((ny, nx))
    delta = delta.at[jnp.where(free, i, ny), jnp.where(free, j, nx)].min(L_FREE, mode="drop")
    hp = rays.origin[None, :2] + rays.rng[:, None] * rays.dirs[:, :2]
    hj = jnp.clip((hp[:, 0] / h).astype(jnp.int32), 0, nx - 1)
    hi = jnp.clip((hp[:, 1] / h).astype(jnp.int32), 0, ny - 1)
    delta = delta.at[jnp.where(rays.hit, hi, ny), jnp.where(rays.hit, hj, nx)].max(L_OCC, mode="drop")
    return b._replace(occ=jnp.clip(b.occ + delta, -L_CLAMP, L_CLAMP))


def picture(b: Belief, bc: BeliefCfg, is_asv):
    tr = b.tr
    q = jnp.max(tr.ps, 1) * jnp.max(tr.pc, 1)
    rep = (tr.r >= bc.report_r) & (tr.r * q >= bc.report_rq)
    if bc.report_mode == 1:              # reporting as a decision from the objective (belief/report.py)
        from . import report as RP
        rep = RP.decide(b, bc, jnp.sum(b.lam * coarse_free(b, bc)))
    z = jnp.where(is_asv, 0.0, tr.z)
    pos = jnp.concatenate([tr.x[:, :2], z[:, None]], axis=1)
    cls = jnp.stack([jnp.argmax(tr.ps, 1), jnp.argmax(tr.pc, 1)], axis=1)
    return rep, pos, cls, tr.label
