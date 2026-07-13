"""Stochastic discrete-molecule engine for Fig 6(b) (reaction noise).

Tau-leaping CTMC whose mean drift reproduces the ODE (Eqs. 8-9):
  * internal reaction (j->i, l) propensity  a_r = N_j N_l / N        (== x_j x_l * N)
  * nutrient-i import propensity            b_i = D s_i N_{m+i}      (== D s_i x_{m+i} * N)
Physical time advances by fixed dt; firings ~ Poisson(propensity*dt). Import
raises the total count N; internal reactions conserve it. When N >= N_max the
cell divides: each species splits Binomial(N_i, 1/2), one daughter is kept, and
the mother's composition x_i = N_i/N is recorded. Many independent cells are run
in parallel so division samples accumulate quickly.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from config import Config

jax.config.update("jax_enable_x64", False)   # counts fit exactly in float/int32


def _tau_leap_body(n, subs, prods, cats, s, m, D, dt, key):
    """One tau-leap step (core, not jitted). n:(B,k) int32 counts.

    Reaction firings are bounded so each species' total consumption never
    exceeds its count (per-substrate scaling). This keeps counts non-negative
    WITHOUT the mass-inflating clip, so internal reactions conserve N exactly
    and only nutrient import raises N.
    """
    B, k = n.shape
    bidx = jnp.arange(B)[:, None]
    Ntot = n.sum(axis=1, keepdims=True).astype(jnp.float32)      # (B,1)
    n_sub = jnp.take_along_axis(n, subs, axis=1).astype(jnp.float32)
    n_cat = jnp.take_along_axis(n, cats, axis=1).astype(jnp.float32)
    a_react = n_sub * n_cat / Ntot * dt                          # (B,R) mean firings
    b_imp = D * s * n[:, m:2 * m].astype(jnp.float32) * dt       # (B,m) mean imports

    kr_key, ki_key = jax.random.split(key)
    fr = jax.random.poisson(kr_key, a_react, shape=a_react.shape).astype(jnp.int32)
    fi = jax.random.poisson(ki_key, b_imp, shape=b_imp.shape).astype(jnp.int32)

    # Bound per-substrate outflow: scale firings so sum_r[sub=i] fr_r <= n_i.
    demand = jnp.zeros((B, k), jnp.int32).at[bidx, subs].add(fr)  # (B,k)
    scale = jnp.minimum(1.0, n.astype(jnp.float32) /
                        jnp.maximum(demand.astype(jnp.float32), 1.0))
    fr = jnp.floor(fr.astype(jnp.float32) *
                   jnp.take_along_axis(scale, subs, axis=1)).astype(jnp.int32)

    dn = jnp.zeros((B, k), jnp.int32)
    dn = dn.at[bidx, prods].add(fr)          # + product
    dn = dn.at[bidx, subs].add(-fr)          # - substrate
    dn = dn.at[:, :m].add(fi)                # + imported nutrient
    return n + dn


@partial(jax.jit, static_argnums=(5,))
def tau_leap_step(n, subs, prods, cats, s, m, D, dt, key):
    """Single jitted tau-leap step (used by tests/diagnostics)."""
    return _tau_leap_body(n, subs, prods, cats, s, m, D, dt, key)


@partial(jax.jit, static_argnums=(5, 8))
def tau_leap_chunk(n, subs, prods, cats, s, m, D, dt, n_steps, key):
    """Run n_steps tau-leap steps in a jitted scan (no host sync per step)."""
    def body(carry, _):
        n, key = carry
        key, kk = jax.random.split(key)
        n = _tau_leap_body(n, subs, prods, cats, s, m, D, dt, kk)
        return (n, key), None
    (n, key), _ = jax.lax.scan(body, (n, key), None, length=n_steps)
    return n, key


@partial(jax.jit, static_argnums=())
def divide(n, key):
    """Binomial(N_i, 1/2) split; keep one daughter. n:(B,k) int32."""
    p = jnp.full(n.shape, 0.5)
    kept = jax.random.binomial(key, n.astype(jnp.float32), p).astype(jnp.int32)
    return kept


def run_stochastic(net: dict, s_row: np.ndarray, cfg: Config, N_max: int,
                   n_cells: int = 250, dt: float = 2.0, chunk: int = 100,
                   target_records: int = 1500, burn_divisions: int = 1,
                   max_steps: int = 400_000, seed: int = 0):
    """Simulate real growth-to-division cycles; record composition at each division.

    Cells start at the ODE fixed point at N=N_max/2 and grow by nutrient import
    until N>=N_max, then divide (binomial split, keep one daughter). The long
    inter-division growth lets the slow (dominant) relaxation mode accumulate its
    large stationary fluctuation variance, so the division composition is a
    faithful sample of the reaction-noise distribution -- which for an evolved
    network concentrates along the dominant mode (paper Fig 6(b)/7). This needs a
    high-growth (well-evolved) network to be affordable: steps/division ~ 1/(2*mu*dt).

    The tau-leap runs in jitted chunks of `chunk` steps between division checks.
    """
    R, k, m, D = cfg.n_reactions, cfg.k, cfg.m, cfg.D
    key = jax.random.PRNGKey(seed)
    subs = jnp.broadcast_to(jnp.asarray(net["subs"])[None], (n_cells, R))
    prods = jnp.broadcast_to(jnp.asarray(net["prods"])[None], (n_cells, R))
    cats = jnp.broadcast_to(jnp.asarray(net["cats"])[None], (n_cells, R))
    s = jnp.broadcast_to(jnp.asarray(s_row, jnp.float32), (n_cells, m))

    n0 = np.round(net["x"] * (N_max / 2)).astype(np.int32)
    n = jnp.broadcast_to(jnp.asarray(n0)[None], (n_cells, k)).copy()

    div_count = np.zeros(n_cells, dtype=int)
    records = []
    step = 0
    # Stop when enough records accrue (fast cells contribute; slow cells never block).
    while len(records) < target_records and step < max_steps:
        key, kchunk, kdiv = jax.random.split(key, 3)
        n, _ = tau_leap_chunk(n, subs, prods, cats, s, m, D, dt, chunk, kchunk)
        step += chunk
        Ntot = np.asarray(n.sum(axis=1))
        divide_mask = Ntot >= N_max
        if divide_mask.any():
            idx = np.where(divide_mask)[0]
            comp = np.asarray(n)[idx] / Ntot[idx][:, None]     # mother composition
            for r, ci in enumerate(idx):
                if div_count[ci] >= burn_divisions:            # discard burn-in
                    records.append(comp[r])
                div_count[ci] += 1
            split = np.asarray(divide(n[jnp.asarray(idx)], kdiv))
            n = n.at[jnp.asarray(idx)].set(jnp.asarray(split))

    X = np.log(np.maximum(np.array(records), cfg.x_floor))
    return dict(X=X, n_records=len(records), steps=step,
                min_div=int(div_count.min()), max_div=int(div_count.max()))
