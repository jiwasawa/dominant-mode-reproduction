"""PCA of concentration changes and projections for Figs 4-6.

Fig 4 PCA is built from log-concentrations X_j = log x_j* of a single evolved
network across many sampled environments (E, eps). Fig 6(a)/(b) perturbation
sets are projected onto the SAME axes.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from scipy.linalg import subspace_angles

from config import Config
from ode_engine import integrate, rhs, steady_state


# ----------------------------- network loading -----------------------------
def load_snapshot(path: str, index="best") -> dict:
    d = np.load(path)
    mu = d["mu"]
    i = int(np.argmax(mu)) if index == "best" else int(index)
    return dict(subs=d["subs"][i].astype(np.int32),
                prods=d["prods"][i].astype(np.int32),
                cats=d["cats"][i].astype(np.int32),
                x=np.asarray(d["x"][i]), mu=float(mu[i]))


def tile_network(net: dict, B: int):
    subs = jnp.broadcast_to(jnp.asarray(net["subs"])[None, :], (B, net["subs"].size))
    prods = jnp.broadcast_to(jnp.asarray(net["prods"])[None, :], (B, net["prods"].size))
    cats = jnp.broadcast_to(jnp.asarray(net["cats"])[None, :], (B, net["cats"].size))
    return subs, prods, cats


# --------------------------- steady state over envs ------------------------
def steady_over_envs(net: dict, s_np: np.ndarray, cfg: Config,
                     dt: float = 4.0, x0=None, sub_batch: int = 1000,
                     n_steps: int = 4000):
    """Log-concentrations X (n_env,k) and mu (n_env,) for one network, many envs.

    Uses a FIXED number of warm-started Euler steps (not an open-ended
    convergence loop). Evolved networks have an ultra-slow relaxation mode, so a
    convergence-to-1e-9 loop stalls; a fixed generous budget gives all
    environments the same (near-)relaxed state, which is what the PCA needs.
    """
    n = s_np.shape[0]
    X = np.zeros((n, cfg.k)); mu = np.zeros(n)
    x_start = net["x"] if x0 is None else x0
    for i in range(0, n, sub_batch):
        sb = s_np[i:i + sub_batch]
        B = sb.shape[0]
        subs, prods, cats = tile_network(net, B)
        s = jnp.asarray(sb)
        x_init = jnp.broadcast_to(jnp.asarray(x_start), (B, cfg.k))
        x = integrate(x_init, subs, prods, cats, s, cfg.m, n_steps, dt)
        _, mu_b = rhs(x, subs, prods, cats, s, cfg.m)
        X[i:i + B] = np.log(np.maximum(np.asarray(x), cfg.x_floor))
        mu[i:i + B] = np.asarray(mu_b)
    return X, mu


def concentrations_of_batch(subs_np, prods_np, cats_np, x0_np, s_row, cfg,
                            dt=4.0, steps=6000):
    """Warm-integrate a batch of DIFFERENT networks (Fig 6(a) mutants). Returns X.

    Uses enough steps (>~ the slow-mode relaxation time tau1) so the mutant's
    response along the slow/dominant mode develops; too few steps captures only
    fast modes and the mutation appears to move off the dominant-mode curve.
    """
    B = subs_np.shape[0]
    s = jnp.broadcast_to(jnp.asarray(s_row), (B, cfg.m))
    x = integrate(jnp.asarray(x0_np), jnp.asarray(subs_np, jnp.int32),
                  jnp.asarray(prods_np, jnp.int32), jnp.asarray(cats_np, jnp.int32),
                  s, cfg.m, steps, dt)
    _, mu = rhs(x, jnp.asarray(subs_np, jnp.int32), jnp.asarray(prods_np, jnp.int32),
                jnp.asarray(cats_np, jnp.int32), s, cfg.m)
    X = np.log(np.maximum(np.asarray(x), cfg.x_floor))
    return X, np.asarray(mu)


# ---------------------------------- PCA ------------------------------------
@dataclass
class PCA:
    mean: np.ndarray          # (k,)
    components: np.ndarray    # (k, n_comp)  columns are PCs
    evr: np.ndarray           # explained variance ratio

    def project(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) @ self.components


def pca_fit(X: np.ndarray, n_comp: int = 10) -> PCA:
    mean = X.mean(axis=0)
    Xc = X - mean
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    evr = (S ** 2) / np.sum(S ** 2)
    n_comp = min(n_comp, Vt.shape[0])
    return PCA(mean=mean, components=Vt[:n_comp].T, evr=evr[:n_comp])


def subspace_angle_deg(a: PCA, b: PCA, n: int = 2) -> np.ndarray:
    """Principal angles (degrees) between the top-n PC subspaces of two PCAs."""
    ang = subspace_angles(a.components[:, :n], b.components[:, :n])
    return np.degrees(ang)
