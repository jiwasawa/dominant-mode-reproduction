"""Deterministic ODE engine (JAX), batched over cells with per-cell networks.

Implements the Sato-Kaneko rate equation (arXiv 1910.01297, Eqs. 8-9) for the
2018 model, with the simplex constraint sum_i x_i = 1:

    dx_i/dt = R_i(x) + D s_i x_{m+i} [i<m]  - mu(x) x_i
    R_i(x)  = sum_{(j->i, l)} x_j x_l  -  sum_{(i->j, l)} x_i x_l
    mu(x)   = sum_{j<m} D s_j x_{m+j}

All reaction coefficients are 1. The RHS conserves the simplex analytically
(sum of dx = 0); Euler drift is corrected by renormalization each step.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from network import Network

jax.config.update("jax_enable_x64", True)   # float64 for validation fidelity


def stack_networks(nets: list[Network]) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Stack a list of B networks into batched (B, R) int32 device arrays."""
    subs = jnp.asarray(np.stack([n.subs for n in nets]), dtype=jnp.int32)
    prods = jnp.asarray(np.stack([n.prods for n in nets]), dtype=jnp.int32)
    cats = jnp.asarray(np.stack([n.cats for n in nets]), dtype=jnp.int32)
    return subs, prods, cats


@partial(jax.jit, static_argnums=(5,))
def rhs(x, subs, prods, cats, s, m):
    """Batched RHS. x:(B,k) subs/prods/cats:(B,R) s:(B,m). Returns (dx, mu)."""
    B, k = x.shape
    D = 0.001
    xs = jnp.take_along_axis(x, subs, axis=1)          # (B,R) substrate conc
    xc = jnp.take_along_axis(x, cats, axis=1)          # (B,R) catalyst conc
    flux = xs * xc                                     # (B,R) reaction flux
    bidx = jnp.arange(B)[:, None]
    react = jnp.zeros((B, k), x.dtype)
    react = react.at[bidx, prods].add(flux)            # + to product
    react = react.at[bidx, subs].add(-flux)            # - from substrate
    imp = D * s * x[:, m:2 * m]                         # (B,m) nutrient uptake
    mu = imp.sum(axis=1)                               # (B,)
    transport = jnp.zeros((B, k), x.dtype).at[:, :m].add(imp)
    dx = react + transport - mu[:, None] * x
    return dx, mu


@partial(jax.jit, static_argnums=(5, 6))
def integrate(x0, subs, prods, cats, s, m, n_steps, dt):
    """Run n_steps of normalized explicit Euler. Returns final x:(B,k)."""
    def step(x, _):
        dx, _ = rhs(x, subs, prods, cats, s, m)
        x = jnp.maximum(x + dt * dx, 0.0)
        x = x / x.sum(axis=1, keepdims=True)
        return x, None
    x, _ = jax.lax.scan(step, x0, None, length=n_steps)
    return x


def steady_state(subs, prods, cats, s, cfg: Config, x0=None,
                 max_steps: int | None = None, dt: float | None = None):
    """Integrate in chunks until the fixed-point residual is below conv_tol.

    Returns dict with x* (B,k), mu (B,), residual (B,), steps, converged (B,).
    """
    dt = cfg.dt if dt is None else dt
    max_steps = cfg.max_steps if max_steps is None else max_steps
    B = subs.shape[0]
    m, k = cfg.m, cfg.k
    x = (jnp.full((B, k), 1.0 / k) if x0 is None else jnp.asarray(x0))
    chunk = cfg.conv_check_every
    steps = 0
    residual = jnp.full((B,), jnp.inf)
    while steps < max_steps:
        x = integrate(x, subs, prods, cats, s, m, chunk, dt)
        steps += chunk
        dx, mu = rhs(x, subs, prods, cats, s, m)
        residual = jnp.max(jnp.abs(dx), axis=1)
        if float(jnp.max(residual)) < cfg.conv_tol:
            break
    dx, mu = rhs(x, subs, prods, cats, s, m)
    return {
        "x": x,
        "mu": mu,
        "residual": jnp.max(jnp.abs(dx), axis=1),
        "steps": steps,
        "converged": jnp.max(jnp.abs(dx), axis=1) < cfg.conv_tol,
        "simplex_err": jnp.abs(x.sum(axis=1) - 1.0),
    }
