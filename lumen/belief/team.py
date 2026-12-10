"""Team belief: compact messages, track fusion without double counting, and each robot's model of its teammates
(SYSTEM.md D7 "teammates", D9 "Teams"; REALITY §2 bans one perfectly shared belief and instant cues).

Every robot keeps its own pmb.Belief (vmapped over robots). Messages are compact (never images):
  header   sender time, believed position, navigation-frame variance, intent (goal, gaze point, lamp level), medium
  tracks   up to K entries: position (2 x 16 bit), position covariance (3 x 8 bit, log-quantised), existence (7 bit),
           height/depth (8 bit), MAP shape and colour with their probabilities (2 x (3 + 4) bit); the receiver rebuilds a class posterior
           with the MAP value at its probability and the rest spread evenly (the compression loses the shape of the
           tail, as a real 77-bit contact report does)
  digest   optional coarse search digest: per DIG_POOL x DIG_POOL block of the undetected-intensity grid the
           guaranteed cleared fraction (min over the block, quantised DOWN to DIG_LEVELS, 2 bit per block)

Fusion rule and why:
  tracks   covariance intersection (Julier & Uhlmann 1997) on position, applied as a Kalman update with the own
           prior inflated by 1/w and the message covariance by 1/(1 - w), w = tr(P_msg) / (tr(P_own) + tr(P_msg))
           (the trace-weighted fast CI of Franken & Hupper 2005). Class posteriors and existence fuse by the
           discrete analogue (geometric / Chernoff pooling, generalised CI: Mahler 2000, Clark et al. 2010) with
           entropy weights. Reason: a teammate's estimate and mine are correlated in unknown ways (earlier messages
           already merged, the same target seen by both, common process noise); CI is consistent for any
           correlation and fusing the same report twice cannot shrink the covariance below the smaller of the two
           (tests/test_team.py). Information-filter deltas would be exact but need per-pair bookkeeping of what was
           already exchanged, which breaks under the channel's packet loss and multi-hop relaying.
  digest   lam <- min(lam, lam0 (1 - q)): idempotent, so a repeated or relayed digest never clears twice.
  frames   the receiver adds its own and the sender's navigation-frame variance to the message covariance: the
           relative pose error between two dead-reckoning robots enters every shared track.
  age      entries carry no velocity, so the receiver adds v_k^2 (t_rx - t_msg)^2 (class speed prior, pmb
           v_shape) to the message covariance: a late copy of a moving contact gates and weighs as what it is.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..world import catalog as C
from . import pmb

KM = 8                       # track entries per message
HDR_BITS = 16 + 32 + 8 + 32 + 32 + 2 + 16     # id/type/time, pos, nav var, goal, gaze, lamp level, medium = 138
TRK_BITS = 32 + 24 + 7 + 14 + 8                 # pos, cov, existence, class, height/depth = 85
DIG_POOL = 4                 # digest block = DIG_POOL x DIG_POOL intensity cells (ROV 8 m, ASV 16 m)
DIG_LEVELS = jnp.array([0.0, 0.5, 0.75, 0.9])   # 2-bit cleared-fraction levels
DIG_BITS_PER_CELL = 2
SEEN_TEAM = 1 << 8           # Tracks.seen bit for "learned from a teammate"
KS, KC = C.N_SHAPE, C.N_COLOUR


class Msg(NamedTuple):
    t: jnp.ndarray           # creation time (s)
    pos: jnp.ndarray         # [2] sender's believed position
    nav_var: jnp.ndarray     # sender's navigation-frame variance (m^2)
    goal: jnp.ndarray        # [2] intent: current macro-action goal
    gaze: jnp.ndarray        # [2] intent: look/light point
    lev: jnp.ndarray         # lamp level 0..1
    c530: jnp.ndarray
    inv_vis: jnp.ndarray
    tx: jnp.ndarray          # [KM, 2]
    tP: jnp.ndarray          # [KM, 2, 2] incl. the sender's frame variance
    tr: jnp.ndarray          # [KM]
    tz: jnp.ndarray          # [KM] believed height/depth (8 bit, 0.25 m)
    tps: jnp.ndarray         # [KM, KS] (rebuilt from MAP + prob)
    tpc: jnp.ndarray         # [KM, KC]
    tn: jnp.ndarray          # int: valid entries (entries are in priority order)
    dig: jnp.ndarray         # [Nd] guaranteed cleared fraction per digest block
    dval: jnp.ndarray        # bool: digest included


class Mates(NamedTuple):
    """One robot's (stale) model of every teammate, from the last header heard (index = teammate)."""
    pos: jnp.ndarray         # [NR, 2] position when last heard (sender's frame)
    goal: jnp.ndarray        # [NR, 2]
    gaze: jnp.ndarray        # [NR, 2]
    lev: jnp.ndarray         # [NR]
    t: jnp.ndarray           # [NR] time of that information
    valid: jnp.ndarray       # [NR] bool
    tt: jnp.ndarray          # [NB] last time a teammate's message refreshed each of MY track slots (-inf = never)
    tv: jnp.ndarray          # [NB] position variance (per axis, m^2) of that teammate copy, frame errors excluded


class Sent(NamedTuple):
    """What this robot believes its teammates know of it (no acknowledgements on a broadcast acoustic link)."""
    r: jnp.ndarray           # [NB] existence at last send
    x: jnp.ndarray           # [NB, 2]
    q: jnp.ndarray           # [NB] MAP class confidence at last send
    label: jnp.ndarray       # [NB] label at last send (slot reuse -> new)
    goal: jnp.ndarray        # [2] last announced goal
    t: jnp.ndarray           # last send time
    ts: jnp.ndarray          # [NB] time each track was last sent
    sv: jnp.ndarray          # [NB] its position variance (per axis) when sent


def mates_init(starts_xy, t0=0.0, nb=1):
    """Pre-mission briefing: every robot knows the launch positions (goal = hold at launch)."""
    NR = starts_xy.shape[0]
    return Mates(pos=starts_xy, goal=starts_xy, gaze=starts_xy, lev=jnp.zeros(NR), t=jnp.full(NR, t0),
                 valid=jnp.ones(NR, bool), tt=jnp.full(nb, -jnp.inf), tv=jnp.full(nb, 1e6))


def sent_init(nb, start_xy):
    return Sent(r=jnp.zeros(nb), x=jnp.zeros((nb, 2)), q=jnp.zeros(nb), label=jnp.full(nb, -1, jnp.int32),
                ts=jnp.zeros(nb), sv=jnp.full(nb, 1e6),
                goal=start_xy, t=jnp.zeros(()))


def nav_var(hull, t):
    """The robot's own navigation-frame variance estimate (m^2): GNSS error variance, or dead-reckoning drift rate
    x elapsed time (the same rate pmb.predict adds to every track)."""
    q_dr = (hull.nav_drift * 0.5 * hull.v_max) ** 2
    return jnp.where(hull.nav_kind == 0, hull.nav_sigma ** 2, q_dr * t)


def _quant_class(p, K):
    k = jnp.argmax(p, -1)
    pm = jnp.max(p, -1)
    pm = jnp.round(jnp.clip(pm, 1.0 / K, 1.0) * 15.0) / 15.0          # 4-bit probability
    pm = jnp.clip(pm, 1.0 / K, 0.999)
    rest = (1.0 - pm) / (K - 1)
    return jnp.where(jax.nn.one_hot(k, K) > 0, pm[..., None], rest[..., None])


def novelty(b, sent: Sent):
    """How much each own track changed since it was last sent (0 = teammates already know it), or how stale the
    teammates' copy has become: their copy's variance grows with the track's velocity variance since the send, so a
    refresh is worth sending once its variance clearly exceeds this robot's own (1 - v_own / v_mate). Without the
    staleness term a cue was sent once and decayed in the receiver's belief (ROV voi sent ~1/5 of share's entries)."""
    tr = b.tr
    q = jnp.max(tr.ps, 1) * jnp.max(tr.pc, 1)
    newslot = tr.label != sent.label
    dr = jnp.abs(tr.r - jnp.where(newslot, 0.0, sent.r))
    dq = jnp.abs(q - jnp.where(newslot, 0.0, sent.q)) * tr.r
    dx = jnp.linalg.norm(tr.x[:, :2] - sent.x, axis=1)
    moved = jnp.where(newslot, 0.0, jnp.clip(dx / jnp.sqrt(jnp.maximum(tr.P[:, 0, 0] + tr.P[:, 1, 1], 1e-2)) - 2.0, 0.0, 1.0))
    v_own = 0.5 * (tr.P[:, 0, 0] + tr.P[:, 1, 1])
    v_mate = sent.sv + 0.5 * (tr.P[:, 2, 2] + tr.P[:, 3, 3]) * (b.t - sent.ts) ** 2
    stale = jnp.where(newslot, 0.0, jnp.clip(1.0 - v_own / jnp.maximum(v_mate, 1e-6), 0.0, 1.0) * tr.r)
    return jnp.where(tr.r > 0.1, jnp.maximum(jnp.maximum(jnp.maximum(dr, dq), moved * tr.r), stale), 0.0)


def digest(b, bc, cfg_w):
    """Guaranteed cleared fraction per digest block (min over the block), quantised down."""
    s = cfg_w.h * bc.lam_f
    lam0 = b.dens * s * s
    cl = jnp.clip(1.0 - b.lam / jnp.maximum(lam0, 1e-12), 0.0, 1.0)
    my, mx = cl.shape
    f = DIG_POOL
    blk = cl[: my // f * f, : mx // f * f].reshape(my // f, f, mx // f, f).min(axis=(1, 3)).ravel()
    lvl = jnp.sum(blk[:, None] >= DIG_LEVELS[None, 1:], axis=1)
    return DIG_LEVELS[lvl]


def n_digest(cfg_w, bc):
    my, mx = cfg_w.ny // bc.lam_f, cfg_w.nx // bc.lam_f
    return (my // DIG_POOL) * (mx // DIG_POOL)


def make_msg(b, bc, cfg_w, rs, hull, intent, prio, with_digest, has_id=True):
    """Build robot's message: tracks ordered by prio [NB] (entries with prio <= 0 are not included). has_id False
    (no camera/thermal): class fields are sent uniform, the sender has no class evidence of its own."""
    tr = b.tr
    order = jnp.argsort(-prio)[:KM]
    ok = prio[order] > 0
    nv = nav_var(hull, b.t)
    P = tr.P[order][:, :2, :2] + nv * jnp.eye(2)[None]
    # 8-bit log quantisation of the covariance diagonal (factor ~1.07 per step) keeps the matrix PSD
    d = jnp.stack([P[:, 0, 0], P[:, 1, 1]], 1)
    dq = jnp.exp(jnp.round(jnp.log(jnp.maximum(d, 1e-4)) * 16.0) / 16.0)
    rho = P[:, 0, 1] / jnp.sqrt(d[:, 0] * d[:, 1])
    rho = jnp.round(jnp.clip(rho, -0.95, 0.95) * 127) / 127
    off = rho * jnp.sqrt(dq[:, 0] * dq[:, 1])
    Pq = jnp.stack([jnp.stack([dq[:, 0], off], -1), jnp.stack([off, dq[:, 1]], -1)], -2)
    goal, gaze, lev = intent
    me = (rs.pos + rs.nav_err)[:2]
    nd = n_digest(cfg_w, bc)
    dig = digest(b, bc, cfg_w) if with_digest else jnp.zeros(nd)
    return Msg(t=b.t, pos=me, nav_var=nv, goal=goal, gaze=gaze, lev=lev, c530=b.med.c530, inv_vis=b.med.inv_vis,
               tx=jnp.round(tr.x[order, :2] * 100) / 100, tP=Pq, tr=jnp.round(tr.r[order] * 127) / 127, tz=jnp.round(tr.z[order] * 4) / 4,
               tps=jnp.where(has_id, _quant_class(tr.ps[order], KS), 1.0 / KS),
               tpc=jnp.where(has_id, _quant_class(tr.pc[order], KC), 1.0 / KC),
               tn=ok.sum().astype(jnp.int32), dig=dig, dval=jnp.asarray(with_digest))


def msg_bits(n_tracks, with_digest, cfg_w, bc):
    return HDR_BITS + n_tracks * TRK_BITS + jnp.where(with_digest, n_digest(cfg_w, bc) * DIG_BITS_PER_CELL, 0)


def mark_sent(sent: Sent, b, prio, n_sent, goal, t):
    """After sending: the entries actually transmitted count as known to teammates."""
    tr = b.tr
    order = jnp.argsort(-prio)[:KM]
    inc = (jnp.arange(KM) < n_sent) & (prio[order] > 0)
    nb = tr.r.shape[0]
    tgt = jnp.where(inc, order, nb)
    q = jnp.max(tr.ps, 1) * jnp.max(tr.pc, 1)
    return Sent(r=sent.r.at[tgt].set(tr.r[order], mode="drop"), x=sent.x.at[tgt].set(tr.x[order, :2], mode="drop"),
                q=sent.q.at[tgt].set(q[order], mode="drop"), label=sent.label.at[tgt].set(tr.label[order], mode="drop"),
                goal=goal, t=t, ts=sent.ts.at[tgt].set(t, mode="drop"),
                sv=sent.sv.at[tgt].set(0.5 * (tr.P[order, 0, 0] + tr.P[order, 1, 1]), mode="drop"))


def _entropy(p):
    return -jnp.sum(p * jnp.log(jnp.clip(p, 1e-9, 1.0)), -1)


def _gci_cat(pa, pb_, wa):
    lp = wa * jnp.log(jnp.clip(pa, 1e-9, 1.0)) + (1 - wa) * jnp.log(jnp.clip(pb_, 1e-9, 1.0))
    return jax.nn.softmax(lp, -1)


def fuse_track(tr: pmb.Tracks, bc, x_m, P_m, r_m, ps_m, pc_m, ok, t_now, next_label, z_m=0.0, rho_m=None):
    """Fuse one received track entry into the receiver's tracks (CI if associated, else spawn). Exact no-op if ~ok.

    Association by likelihood, not by Mahalanobis distance alone: among gated, class-compatible tracks the one with
    the largest r_j N(x_m; x_j, S_j) wins (cost d2 + ln|S| - 2 ln r), so a stale, broad track no longer captures a
    report that a tight track explains. With rho_m (the receiver's undetected-target density at x_m, per m^2) the
    entry associates only if that likelihood beats the new-target hypothesis rho_m, else it spawns (the PMB rule for
    a measurement, applied to a teammate's report)."""
    nb = tr.r.shape[0]
    S = tr.P[:, :2, :2] + P_m[None]
    y = x_m[None] - tr.x[:, :2]
    d2 = jnp.einsum("ni,nij,nj->n", y, jnp.linalg.inv(S + 1e-6 * jnp.eye(2)), y)
    bs = jnp.sqrt(tr.ps * ps_m[None]).sum(-1)
    bcol = jnp.sqrt(tr.pc * pc_m[None]).sum(-1)
    cand = (tr.r > 0.02) & (d2 < bc.gate) & (bs >= 0.3) & (bcol >= 0.3)
    nll = d2 + jnp.log(jnp.maximum(jnp.linalg.det(S), 1e-12)) - 2.0 * jnp.log(jnp.maximum(tr.r, 1e-6))
    j = jnp.argmin(jnp.where(cand, nll, jnp.inf))
    assoc = ok & jnp.any(cand)
    if rho_m is not None:
        lik = jnp.exp(-0.5 * nll[j]) / (2.0 * jnp.pi)                      # r_j N(x_m; x_j, S_j)
        assoc = assoc & (lik >= rho_m)
    # --- CI update of track j
    Pa = tr.P[j]
    wa = jnp.trace(P_m) / (jnp.trace(Pa[:2, :2]) + jnp.trace(P_m))
    wa = jnp.clip(wa, 0.05, 0.95)
    Pi = Pa / wa
    Rm = P_m / (1 - wa)
    Sm = Pi[:2, :2] + Rm
    K = Pi[:, :2] @ jnp.linalg.inv(Sm)
    xf = tr.x[j] + K @ (x_m - tr.x[j, :2])
    Pf = Pi - K @ Pi[:2, :]
    Pf = 0.5 * (Pf + Pf.T)
    hs_a, hs_m = _entropy(tr.ps[j]), _entropy(ps_m)
    ws = jnp.clip(hs_m / jnp.maximum(hs_a + hs_m, 1e-9), 0.05, 0.95)       # lower entropy gets more weight
    hc_a, hc_m = _entropy(tr.pc[j]), _entropy(pc_m)
    wc = jnp.clip(hc_m / jnp.maximum(hc_a + hc_m, 1e-9), 0.05, 0.95)
    # a message with no class evidence (uniform: a sender without an identity sensor) leaves the class untouched;
    # GCI with any weight on a uniform pmf flattens the receiver's class, and repeated reports compound it
    ws = jnp.where(hs_m >= jnp.log(KS) - 1e-3, 1.0, ws)
    wc = jnp.where(hc_m >= jnp.log(KC) - 1e-3, 1.0, wc)
    psf = _gci_cat(tr.ps[j], ps_m, ws)
    pcf = _gci_cat(tr.pc[j], pc_m, wc)
    rf = _gci_cat(jnp.array([tr.r[j], 1 - tr.r[j]]), jnp.array([r_m, 1 - r_m]), wa)[0]
    pvar = 0.5 * (Pf[0, 0] + Pf[1, 1])
    ckf = tr.ck[j].at[:, 0].set(jnp.minimum(tr.ck[j][:, 0], jnp.maximum(pvar, 1e-4)))
    # --- spawn into the weakest slot
    s = jnp.argmin(tr.r)
    spawn = ok & ~assoc & (r_m > 0.1) & (tr.r[s] < r_m)
    v0 = ps_m @ (jnp.asarray(bc.v_shape, jnp.float32) ** 2)
    P0 = jnp.zeros((4, 4)).at[:2, :2].set(P_m).at[2, 2].set(v0).at[3, 3].set(v0)
    vk = jnp.asarray(bc.v_shape, jnp.float32) ** 2
    ck0 = jnp.stack([jnp.full(KS, 0.5 * (P_m[0, 0] + P_m[1, 1])), jnp.zeros(KS), vk], -1)
    tgt_a = jnp.where(assoc, j, nb)
    tgt_s = jnp.where(spawn, s, nb)

    def put(arr, ia, va, isp, vs):
        return arr.at[ia].set(va, mode="drop").at[isp].set(vs, mode="drop")

    tr2 = pmb.Tracks(
        r=put(tr.r, tgt_a, rf, tgt_s, r_m),
        x=put(tr.x, tgt_a, xf, tgt_s, jnp.concatenate([x_m, jnp.zeros(2)])),
        P=put(tr.P, tgt_a, Pf, tgt_s, P0),
        z=put(tr.z, tgt_a, tr.z[j], tgt_s, jnp.asarray(z_m, jnp.float32)),
        zv=put(tr.zv, tgt_a, tr.zv[j], tgt_s, jnp.asarray(1.0)),
        ps=put(tr.ps, tgt_a, psf, tgt_s, ps_m), pc=put(tr.pc, tgt_a, pcf, tgt_s, pc_m),
        label=put(tr.label, tgt_a, tr.label[j], tgt_s, next_label),
        t_last=tr.t_last, seen=put(tr.seen, tgt_a, tr.seen[j] | SEEN_TEAM, tgt_s, jnp.int32(SEEN_TEAM)),
        ck=put(tr.ck, tgt_a, ckf, tgt_s, ck0),
        # own sight-line blockage state (pmb losmix): kept on association; a teammate's new track starts unblocked
        pb=None if tr.pb is None else put(tr.pb, tgt_a, tr.pb[j], tgt_s, jnp.zeros(())))
    return tr2, next_label + spawn.astype(jnp.int32), jnp.where(assoc, j, jnp.where(spawn, s, nb))


def fuse_msg(b: pmb.Belief, bc, cfg_w, m: Msg, hdr_ok, trk_ok, own_nav_var, tt=None, tv=None):
    """Fuse one delivered message into belief b. hdr_ok scalar bool, trk_ok [KM] bool. With tt, tv [NB] (time each
    own slot was last refreshed by a teammate, and that copy's position variance) returns (b, tt, tv) with the touched
    slots stamped."""
    tt0 = jnp.full(b.tr.r.shape, -jnp.inf) if tt is None else tt
    tv0 = jnp.full(b.tr.r.shape, 1e6) if tv is None else tv

    s = cfg_w.h * bc.lam_f
    my, mx = b.lam.shape

    def body(c, k):
        tr, nl, tt_, tv_ = c
        ok = hdr_ok & trk_ok[k] & (k < m.tn)
        # the entry is the sender's estimate at m.t and carries no velocity: by now the contact has moved by up to
        # its class's speed prior x age, so the copy's covariance grows by v_k^2 age^2 (consistent CI input)
        age = jnp.maximum(b.t - m.t, 0.0)
        vv = m.tps[k] @ (jnp.asarray(bc.v_shape, jnp.float32) ** 2)
        P_m = m.tP[k] + (own_nav_var + vv * age * age) * jnp.eye(2)
        iy = jnp.clip(jnp.floor(m.tx[k, 1] / s).astype(jnp.int32), 0, my - 1)
        ix = jnp.clip(jnp.floor(m.tx[k, 0] / s).astype(jnp.int32), 0, mx - 1)
        rho = b.lam[iy, ix] / (s * s)                                          # undetected targets per m^2 here
        tr, nl, slot = fuse_track(tr, bc, m.tx[k], P_m, m.tr[k], m.tps[k], m.tpc[k], ok, b.t, nl, m.tz[k], rho)
        fresh = tt_.at[slot].get(mode="fill", fill_value=-jnp.inf) < b.t
        v = jnp.maximum(0.5 * jnp.trace(m.tP[k]) - m.nav_var, 1e-4)       # the copy's own (frame-free) variance
        vnew = jnp.where(fresh, v, jnp.minimum(tv_.at[slot].get(mode="fill", fill_value=1e6), v))
        return (tr, nl, tt_.at[slot].set(b.t, mode="drop"), tv_.at[slot].set(vnew, mode="drop")), None

    (tr, nl, tt1, tv1), _ = jax.lax.scan(body, (b.tr, b.next_label, tt0, tv0), jnp.arange(KM))
    # digest: min-fusion of the undetected intensity (idempotent)
    s = cfg_w.h * bc.lam_f
    lam0 = b.dens * s * s
    my, mx = b.lam.shape
    f = DIG_POOL
    by, bx = my // f, mx // f
    q = m.dig.reshape(by, bx)
    qf = jnp.zeros((my, mx)).at[: by * f, : bx * f].set(jnp.repeat(jnp.repeat(q, f, 0), f, 1))
    lam = jnp.where(hdr_ok & m.dval, jnp.minimum(b.lam, lam0 * (1.0 - qf)), b.lam)
    tr = tr._replace(r=jnp.where(tr.r < bc.r_prune, 0.0, tr.r))
    tr = tr._replace(label=jnp.where(tr.r > 0, tr.label, -1))
    b2 = b._replace(tr=tr, next_label=nl, lam=lam)
    return b2 if tt is None else (b2, tt1, tv1)


def update_mates(mt: Mates, i, m: Msg, hdr_ok):
    """Record teammate i's header (position, intent) if it arrived."""
    def upd(a, v):
        return a.at[i].set(jnp.where(hdr_ok, v, a[i]))
    return Mates(pos=upd(mt.pos, m.pos), goal=upd(mt.goal, m.goal), gaze=upd(mt.gaze, m.gaze), lev=upd(mt.lev, m.lev),
                 t=upd(mt.t, m.t), valid=mt.valid.at[i].set(mt.valid[i] | hdr_ok), tt=mt.tt, tv=mt.tv)
