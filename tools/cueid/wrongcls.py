"""Class-wrong reporting spells: per true target matched by a reported track (nearest reported within d0), how often
and how long the report carries a wrong class, which attribute is wrong (shape / colour), q at the time, robot range,
ambient light, and whether it is corrected later.
    python tools/cueid/wrongcls.py <tag> <domain> <methods> [chunks]"""
import sys
import glob
import numpy as np
from lumen.run import batch as B

tag, dom = sys.argv[1], sys.argv[2]
d0 = B.D0[dom]
for m in sys.argv[3].split(","):
    files = sorted(glob.glob(f"results/tr/cuetrace_{tag}_{dom}_{m}_c*.npz"))
    st = dict(tgt_rep=0, tgt_wrong=0, corrected=0, wrong_end=0, steps_rep=0, steps_wrong=0, steps_ws=0, steps_wc=0)
    spells, q_w, q_r, rng_w, rng_r, lux_w, lux_r = [], [], [], [], [], [], []
    conf_s, conf_c = {}, {}
    wrong_first = []      # was the first reported step wrong?
    for f in files:
        z = np.load(f)
        E, T = z["t"].shape
        lux = z["hk_lux"]                       # [E, steps] env steps (2 per trace step on ASV)
        ratio = lux.shape[1] // T
        for e in range(E):
            ga, gp, gc = z["gt_alive"][e], z["gt_pos"][e][..., :2], z["gt_cls"][e]
            pr, pp, pc, pq = z["pr_rep"][e], z["pr_pos"][e][..., :2], z["pr_cls"][e], z["pr_q"][e]
            rob = z["rob_pos"][e][:, :2]
            nt = gc.shape[1]
            for i in range(nt):
                state = np.zeros(T, np.int8)        # 0 not reported-matched, 1 right, 2 wrong
                for k in range(T):
                    if not ga[k, i]:
                        continue
                    d = np.linalg.norm(pp[k] - gp[k, i][None], axis=1)
                    d = np.where(pr[k], d, np.inf)
                    j = int(np.argmin(d))
                    if not np.isfinite(d[j]) or d[j] > d0:
                        continue
                    ws, wc = pc[k, j, 0] != gc[k, i, 0], pc[k, j, 1] != gc[k, i, 1]
                    state[k] = 2 if (ws or wc) else 1
                    r_ = float(np.linalg.norm(rob[k] - gp[k, i]))
                    lx = float(lux[e, min(k * ratio, lux.shape[1] - 1)])
                    st["steps_rep"] += 1
                    if ws or wc:
                        st["steps_wrong"] += 1
                        st["steps_ws"] += int(ws)
                        st["steps_wc"] += int(wc)
                        q_w.append(pq[k, j]); rng_w.append(r_); lux_w.append(lx)
                        if ws:
                            key = (int(gc[k, i, 0]), int(pc[k, j, 0])); conf_s[key] = conf_s.get(key, 0) + 1
                        if wc:
                            key = (int(gc[k, i, 1]), int(pc[k, j, 1])); conf_c[key] = conf_c.get(key, 0) + 1
                    else:
                        q_r.append(pq[k, j]); rng_r.append(r_); lux_r.append(lx)
                if (state > 0).any():
                    st["tgt_rep"] += 1
                    first = np.argmax(state > 0)
                    wrong_first.append(state[first] == 2)
                    if (state == 2).any():
                        st["tgt_wrong"] += 1
                        last_w = np.where(state == 2)[0][-1]
                        if (state[last_w:] == 1).any():
                            st["corrected"] += 1
                        lastrep = np.where(state > 0)[0][-1]
                        if state[lastrep] == 2:
                            st["wrong_end"] += 1
                        # spells
                        k = 0
                        while k < T:
                            if state[k] == 2:
                                k2 = k
                                while k2 < T and state[k2] == 2:
                                    k2 += 1
                                spells.append(k2 - k)
                                k = k2
                            else:
                                k += 1
    tw = st["tgt_wrong"]
    print(f"--- {m} ({len(files)} chunks)")
    print(f"  targets reported {st['tgt_rep']}, ever wrongly classed {tw} ({tw / max(st['tgt_rep'], 1):.0%}), corrected later"
          f" {st['corrected']} ({st['corrected'] / max(tw, 1):.0%}), wrong at last report {st['wrong_end']}; first report wrong"
          f" {np.mean(wrong_first):.0%}")
    print(f"  reported-matched steps {st['steps_rep']}, wrong {st['steps_wrong']} ({st['steps_wrong'] / max(st['steps_rep'], 1):.0%});"
          f" shape wrong {st['steps_ws']}, colour wrong {st['steps_wc']}")
    if spells:
        print(f"  wrong spells n {len(spells)} mean {np.mean(spells):.1f} s median {np.median(spells):.0f} s max {np.max(spells)}")
    if q_w:
        print(f"  q when wrong: mean {np.mean(q_w):.2f} median {np.median(q_w):.2f} | when right: mean {np.mean(q_r):.2f} median {np.median(q_r):.2f}")
        print(f"  robot range when wrong: median {np.median(rng_w):.1f} m | right: {np.median(rng_r):.1f} m")
        print(f"  ambient lux when wrong: median {np.median(lux_w):.3g} | right: {np.median(lux_r):.3g}")
        qb = np.array(q_w + q_r); wb = np.r_[np.ones(len(q_w)), np.zeros(len(q_r))]
        for lo, hi in ((0, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 1.01)):
            s = (qb >= lo) & (qb < hi)
            if s.sum():
                print(f"    q [{lo:.1f},{hi:.1f}) n {s.sum():5d} wrong {wb[s].mean():.2f}")
    print(f"  shape confusion (true, said): {dict(sorted(conf_s.items(), key=lambda x: -x[1])[:8])}")
    print(f"  colour confusion (true, said): {dict(sorted(conf_c.items(), key=lambda x: -x[1])[:8])}")
