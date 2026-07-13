"""Stationary reaction-noise structure via fluctuation-dissipation (Lyapunov).

The discrete-molecule reaction dynamics have a stationary fluctuation covariance
C (in log-concentration space) obeying  J C + C J^T = -B,  where J is the
log-dynamics Jacobian at the fixed point and B is the reaction/transport
diffusion matrix. This is the exact large-N form of the stochastic simulation's
noise (the KMC mean already matches the fixed point to 1e-4). The top eigenvector
of C is the direction of largest reaction noise; the paper predicts it equals the
dominant mode (env-PC1 = slowest relaxation mode). Sampling N(0,C) and projecting
onto the Fig-4 PCA gives the Fig 6(b) noise cloud without the isotropic
binomial-partition noise that masks the signal in a raw division-time histogram.
"""
import sys

import jax, jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

import os

from config import Config
from environment import sample_stress, original_s
import analysis as A

jax.config.update("jax_enable_x64", True)
cfg = Config()
s0 = original_s(cfg)


def single_rhs(x, subs, prods, cats, s, m):
    D = 0.001
    flux = x[subs] * x[cats]
    react = jnp.zeros_like(x).at[prods].add(flux).at[subs].add(-flux)
    imp = D * s * x[m:2 * m]
    mu = imp.sum()
    transport = jnp.zeros_like(x).at[:m].add(imp)
    return react + transport - mu * x


def diffusion_x(net, x, cfg):
    """Reaction+transport diffusion matrix B_x (linear-x space)."""
    D, m = cfg.D, cfg.m
    subs, prods, cats = net["subs"], net["prods"], net["cats"]
    a = x[subs] * x[cats]                          # reaction propensities (R,)
    B = np.zeros((cfg.k, cfg.k))
    # each reaction j->i moves one molecule: stoich = e_i - e_j
    np.add.at(B, (prods, prods), a)
    np.add.at(B, (subs, subs), a)
    np.add.at(B, (prods, subs), -a)
    np.add.at(B, (subs, prods), -a)
    # Import of nutrient i adds a molecule AND raises the total, so the
    # concentration jump (Sum_i x_i = 1) is (e_i - x), not e_i (dilution term).
    imp = D * s0 * x[m:2 * m]                       # nutrient import propensities
    for i in range(m):
        v = -x.copy()
        v[i] += 1.0                                # e_i - x
        B += imp[i] * np.outer(v, v)
    return B


for path in sys.argv[1:]:
    net = A.load_snapshot(path, "best")
    x = np.asarray(net["x"])
    xj = jnp.asarray(x)
    subs = jnp.asarray(net["subs"]); prods = jnp.asarray(net["prods"])
    cats = jnp.asarray(net["cats"])
    Jx = np.asarray(jax.jacfwd(single_rhs)(xj, subs, prods, cats, jnp.asarray(s0), cfg.m))
    Jlog = (Jx * x[None, :]) / x[:, None]          # log-space Jacobian
    Bx = diffusion_x(net, x, cfg)
    Blog = Bx / (x[:, None] * x[None, :])          # log-space diffusion

    # stationary covariance: Jlog C + C Jlog^T = -Blog
    C = solve_continuous_lyapunov(Jlog, -Blog)
    C = 0.5 * (C + C.T)                             # symmetrize (numerical)
    evals, evecs = np.linalg.eigh(C)
    order = np.argsort(-evals)
    evals, evecs = evals[order], evecs[:, order]
    v0 = evecs[:, 0]                                # top noise direction

    # environmental dominant mode
    rng = np.random.default_rng(0)
    s_env, _ = sample_stress(400, cfg, rng)
    Xe, mue = A.steady_over_envs(net, s_env, cfg)
    epca = A.pca_fit(Xe, n_comp=5)
    align = abs(np.dot(v0, epca.components[:, 0]) /
                (np.linalg.norm(v0) * np.linalg.norm(epca.components[:, 0])))
    evr_noise = evals[0] / evals[np.abs(evals) > 1e-30].sum()

    print(f"{path.split('/')[-1]}: envPC1_EVR={epca.evr[0]:.3f}  "
          f"noise-cov top EVR={evr_noise:.3f}  "
          f"|cos(noise-top, env-PC1)|={align:.3f}", flush=True)

    # sample the noise cloud and project (for Fig 6(b))
    pos = np.clip(evals, 0, None)
    Z = rng.standard_normal((2000, cfg.k))
    scale = 30.0                                   # visual amplitude (finite-N)
    Xn = np.log(np.maximum(x, cfg.x_floor))[None, :] + scale * (Z * np.sqrt(pos)[None, :]) @ evecs.T
    scores_noise = epca.project(Xn)
    scores_env = epca.project(Xe)
    tag = path.split('/')[-1].replace('.npz', '')
    os.makedirs("runs/fdt", exist_ok=True)
    np.savez(f"runs/fdt/fdt_{tag}.npz", scores_noise=scores_noise,
             scores_env=scores_env, align=align, evr_noise=evr_noise)
    print(f"  saved noise/env scores for {tag} to runs/fdt/", flush=True)
