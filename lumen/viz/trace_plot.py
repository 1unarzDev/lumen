"""Dev trace viewer: truth vs belief for one env (map, path, targets, tracks, intensity)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_env(world, b, tr, cfg, path, title=""):
    W, H = cfg.extent
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    occ = np.asarray(world.geom.occ)
    ax[0].imshow(occ, origin="lower", extent=[0, W, 0, H], cmap="Greys", alpha=0.6)
    po = 1 / (1 + np.exp(-np.asarray(b.occ)))
    ax[1].imshow(po, origin="lower", extent=[0, W, 0, H], cmap="RdBu_r", vmin=0, vmax=1)
    ax[2].imshow(np.asarray(b.lam), origin="lower", extent=[0, W, 0, H], cmap="magma")
    rp = np.asarray(tr.rob_pos)
    for a in ax[:2]:
        a.plot(rp[:, 0], rp[:, 1], "c-", lw=1)
        ga = np.asarray(tr.gt_alive[-1])
        gp = np.asarray(tr.gt_pos[-1])[ga]
        a.scatter(gp[:, 0], gp[:, 1], marker="o", facecolors="none", edgecolors="g", s=60, label="truth")
        r = np.asarray(b.tr.r)
        x = np.asarray(b.tr.x)
        m = r > 0.05
        sc = a.scatter(x[m, 0], x[m, 1], c=r[m], cmap="autumn_r", vmin=0, vmax=1, marker="x", s=40, label="tracks")
    ax[0].set_title(f"truth + path {title}")
    ax[1].set_title("believed occupancy + tracks (x coloured by r)")
    ax[2].set_title(f"undetected intensity sum={float(np.asarray(b.lam).sum()):.2f}")
    plt.colorbar(sc, ax=ax[1])
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close(fig)
