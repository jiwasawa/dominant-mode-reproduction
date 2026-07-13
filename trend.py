"""Dominant-mode emergence over generations (paper Fig 3(c) analogue).

For each snapshot: PC1 explained-variance-ratio of X across environments, and the
mean cross-environment correlation of concentration changes dX_j = X_j(E) - X_j(orig).
"""
import argparse
import glob
import os

import numpy as np

from config import Config
from environment import sample_stress
import analysis as A


def mean_pair_correlation(dX: np.ndarray, n_pairs: int, rng):
    """Mean pairwise correlation of concentration-change vectors.

    Returns (signed_mean, abs_mean). Environmental changes point along +/-w0
    (mu can rise or fall), so the signed mean ~0 even for a perfect 1D mode;
    the absolute mean measures mode *alignment* (Fig 3(c) sense).
    """
    n = dX.shape[0]
    a = rng.integers(0, n, n_pairs)
    b = rng.integers(0, n, n_pairs)
    cs = []
    for i, j in zip(a, b):
        if i == j:
            continue
        c = np.corrcoef(dX[i], dX[j])[0, 1]
        if np.isfinite(c):
            cs.append(c)
    cs = np.array(cs)
    return float(cs.mean()), float(np.abs(cs).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--n_env", type=int, default=600)
    ap.add_argument("--out", default="figures/trend.npz")
    args = ap.parse_args()
    cfg = Config()
    rng = np.random.default_rng(0)

    snaps = sorted(glob.glob(os.path.join(args.rundir, "gen*.npz")))
    s_env, eps = sample_stress(args.n_env, cfg, rng)

    rows = []
    for path in snaps:
        gen = int(np.load(path)["gen"])
        net = A.load_snapshot(path, "best")
        X, mu = A.steady_over_envs(net, s_env, cfg)
        pca = A.pca_fit(X, n_comp=5)
        dX = X - np.log(np.maximum(net["x"], cfg.x_floor))   # change vs original
        corr, acorr = mean_pair_correlation(dX, 400, rng)
        rows.append((gen, pca.evr[0], pca.evr[1], pca.evr[2], corr, acorr,
                     net["mu"]))
        print(f"gen {gen:3d}: PC1={pca.evr[0]:.3f} PC2={pca.evr[1]:.3f} "
              f"PC3={pca.evr[2]:.3f}  |corr|={acorr:.3f}  mu={net['mu']:.3e}",
              flush=True)

    rows = np.array(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, gen=rows[:, 0], pc1=rows[:, 1], pc2=rows[:, 2],
             pc3=rows[:, 3], corr=rows[:, 4], abscorr=rows[:, 5], mu=rows[:, 6])
    print("saved", args.out)


if __name__ == "__main__":
    main()
