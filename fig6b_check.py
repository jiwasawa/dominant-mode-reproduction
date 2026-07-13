"""Diagnose reaction-noise alignment with the dominant mode across checkpoints.

Reports environmental-PC1 EVR, noise-PC1 EVR, the angle between them, and the
stochastic-mean vs ODE-x* cosine, for one or more evolved checkpoints.
"""
import sys

import numpy as np

from config import Config
from environment import sample_stress, original_s
import analysis as A
from kmc_engine import run_stochastic

cfg = Config()
s0 = original_s(cfg)

for path in sys.argv[1:]:
    net = A.load_snapshot(path, "best")
    rng = np.random.default_rng(1)
    s_env, eps = sample_stress(300, cfg, rng)
    Xe, mue = A.steady_over_envs(net, s_env, cfg)
    epca = A.pca_fit(Xe, n_comp=5)
    print(f"  [{path.split('/')[-1]}] env PCA done, running KMC...", flush=True)

    out = run_stochastic(net, s0, cfg, N_max=100_000, n_cells=300, dt=2.0,
                         chunk=100, target_records=6000, burn_divisions=2, seed=1)
    Xn = out["X"]
    npca = A.pca_fit(Xn, n_comp=5)
    ang = A.subspace_angle_deg(epca, npca, n=1)[0]

    xode = np.log(np.maximum(net["x"], cfg.x_floor))
    xsm = Xn.mean(0)
    cos = np.dot(xode - xode.mean(), xsm - xsm.mean()) / (
        np.linalg.norm(xode - xode.mean()) * np.linalg.norm(xsm - xsm.mean()))
    print(f"{path.split('/')[-1]}: mu={net['mu']:.2e}  envPC1={epca.evr[0]:.3f} "
          f"noisePC1={npca.evr[0]:.3f}  angle(envPC1,noisePC1)={ang:.1f}deg  "
          f"mean-cos={cos:.4f}  nrec={out['n_records']} steps={out['steps']}",
          flush=True)
