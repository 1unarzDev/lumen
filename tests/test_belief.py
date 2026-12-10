import jax.numpy as jnp
import numpy as np

from lumen.belief import model as M
from lumen.belief import pmb
from lumen.world import catalog as C
from lumen.world import gen


def _belief_with(tracks):
    cfg = gen.ASV_CFG
    bc = pmb.BeliefCfg()
    b = pmb.init(cfg, bc, M.MediumEst(jnp.asarray(0.0), jnp.asarray(1e-4), jnp.asarray(0.01)))
    tr = b.tr
    for i, (r, xy, var, ps, pc) in enumerate(tracks):
        tr = tr._replace(r=tr.r.at[i].set(r), x=tr.x.at[i, :2].set(jnp.asarray(xy)),
                         P=tr.P.at[i, :2, :2].set(var * jnp.eye(2)), ps=tr.ps.at[i].set(ps), pc=tr.pc.at[i].set(pc),
                         label=tr.label.at[i].set(i))
    return cfg, bc, b._replace(tr=tr)


def onehot(k, n):
    return jnp.zeros(n).at[k].set(1.0) * 0.94 + 0.06 / n


def test_lidar_and_camera_tracks_fuse():
    u_s, u_c = jnp.full(C.N_SHAPE, 1 / C.N_SHAPE), jnp.full(C.N_COLOUR, 1 / C.N_COLOUR)
    # lidar track: good position, no class; camera track: class, poor position (range error)
    cfg, bc, b = _belief_with([(0.9, (50.0, 50.0), 0.05, u_s, u_c),
                               (0.95, (51.5, 50.5), 2.0, onehot(1, C.N_SHAPE), onehot(2, C.N_COLOUR))])
    b2 = pmb.merge_duplicates(b, bc)
    r = np.asarray(b2.tr.r)
    assert r[0] == 0.0 and r[1] > 0.9
    x = np.asarray(b2.tr.x[1, :2])
    assert np.linalg.norm(x - np.array([50.0, 50.0])) < 0.2          # position from the precise lidar track
    assert int(np.argmax(b2.tr.ps[1])) == 1 and int(np.argmax(b2.tr.pc[1])) == 2


def test_different_classes_do_not_merge():
    cfg, bc, b = _belief_with([(0.9, (50.0, 50.0), 0.5, onehot(0, C.N_SHAPE), onehot(0, C.N_COLOUR)),
                               (0.95, (50.5, 50.0), 0.5, onehot(1, C.N_SHAPE), onehot(2, C.N_COLOUR))])
    r = np.asarray(pmb.merge_duplicates(b, bc).tr.r)
    assert r[0] > 0 and r[1] > 0


def test_frame_drift_grows_variance_and_offmap_tracks_die():
    u_s, u_c = jnp.full(C.N_SHAPE, 1 / C.N_SHAPE), jnp.full(C.N_COLOUR, 1 / C.N_COLOUR)
    cfg, bc, b = _belief_with([(0.9, (50.0, 50.0), 0.05, u_s, u_c), (0.9, (-50.0, 50.0), 0.05, u_s, u_c)])
    b2 = pmb.predict(b, bc, cfg, 10.0, frame_q=0.075)
    assert float(b2.tr.P[0, 0, 0]) > 0.05 + 0.7
    assert float(b2.tr.r[1]) == 0.0


def test_frontier_exists_between_known_free_and_unknown():
    from lumen.plan import macro
    cfg, bc, b = _belief_with([])
    occ = b.occ.at[10:30, 10:30].set(-2.0)            # a known-free patch inside unknown space
    fr = macro.frontier_mask(b._replace(occ=occ))
    assert int(fr.sum()) > 0
    assert int(macro.frontier_mask(b._replace(occ=jnp.full_like(occ, -2.0))).sum()) == 0   # all known: none


def test_density_learns_from_finds_in_small_searched_area():
    cfg, bc, b = _belief_with([(1.0, (50.0, 50.0), 0.05, jnp.full(C.N_SHAPE, 1 / C.N_SHAPE), jnp.full(C.N_COLOUR, 1 / C.N_COLOUR)),
                               (1.0, (52.0, 50.0), 0.05, jnp.full(C.N_SHAPE, 1 / C.N_SHAPE), jnp.full(C.N_COLOUR, 1 / C.N_COLOUR))])
    lam = b.lam.at[10:16, 10:16].set(0.0)          # ~576 m^2 searched (4 m cells), 2 targets found
    b = b._replace(lam=lam)
    b2 = pmb.update_density(b, bc, cfg)
    d0 = float(pmb.density_post(bc, 0.0, 0.0))                          # hyperprior mean (2026-12-06)
    assert float(b2.dens) > 1.5 * d0
    assert float(b2.lam[40, 40]) > float(b.lam[40, 40]) * 1.5        # unsearched cells now worth more search
    b0 = pmb.update_density(_belief_with([])[2], bc, cfg)              # nothing searched, nothing found: prior
    assert abs(float(b0.dens) - d0) < 1e-9


def test_static_class_track_stays_localised_unobserved():
    """A classified seabed can left alone for 2 min must stay within the picture's localisation scale; a diver's track
    must not (class-conditional motion noise; one swimmer-sized noise made both planners babysit their first find)."""
    u_c = jnp.full(C.N_COLOUR, 1 / C.N_COLOUR)
    cfg, bc, b = _belief_with([(0.95, (40.0, 40.0), 0.05, onehot(C.CAN, C.N_SHAPE), u_c),
                               (0.95, (60.0, 60.0), 0.05, onehot(C.PERSON, C.N_SHAPE), u_c)])
    ck = pmb._ck_birth(jnp.full(bc.nb, 0.05), bc)          # as at birth: detection noise, class speed spread
    b = b._replace(tr=b.tr._replace(ck=ck))
    for _ in range(120):
        b = pmb.predict(b, bc, cfg, 1.0)
    ck = np.asarray(b.tr.ck)
    assert ck[0, C.CAN, 0] < 0.5, ck[0, :, 0]            # the can hypothesis stays within ~0.7 m (ROV d0 = 1.5 m)
    assert ck[1, C.PERSON, 0] > 4.0, ck[1, :, 0]         # a diver hypothesis does not: > (2 m)^2
    # the planner's localisation value is the class mixture: a classified can is still worth ~its class confidence
    from lumen.plan import scheduler as SC
    pb = SC.plan_belief(b, bc, cfg, SC.SchedParams(d0=1.5))
    qloc = np.asarray(jnp.sum(pb.tps * (1 - jnp.exp(-(0.75) ** 2 / (2 * pb.ts2))), axis=1))
    assert qloc[0] > 0.8 and qloc[1] < 0.2, qloc[:2]


def test_merge_keeps_covariance_positive_definite():
    """Fusing a precise donor into a survivor with strong position-velocity correlation must keep P PSD (replacing only
    the position block made P indefinite; prediction then drove its diagonal negative and the likelihood NaN)."""
    u_s, u_c = jnp.full(C.N_SHAPE, 1 / C.N_SHAPE), jnp.full(C.N_COLOUR, 1 / C.N_COLOUR)
    cfg, bc, b = _belief_with([(0.9, (50.0, 50.0), 4.0, u_s, u_c), (0.95, (50.5, 50.2), 0.01, u_s, u_c)])
    P = b.tr.P
    corr = jnp.array([[4.0, 0, 1.9, 0], [0, 4.0, 0, 1.9], [1.9, 0, 1.0, 0], [0, 1.9, 0, 1.0]])   # rho 0.95
    P = P.at[0].set(corr).at[1].set(jnp.diag(jnp.array([0.01, 0.01, 1.0, 1.0])))
    b = b._replace(tr=b.tr._replace(P=P))
    b2 = pmb.merge_duplicates(b, bc)
    for _ in range(30):
        b2 = pmb.predict(b2, bc, cfg, 1.0)
    live = np.asarray(b2.tr.r) > 0
    ev = np.linalg.eigvalsh(np.asarray(b2.tr.P)[live])
    assert live.sum() == 1 and ev.min() > 0, ev
