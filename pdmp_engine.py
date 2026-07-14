"""Piecewise-deterministic stochastic engine for division-time selection.

The 2018 paper selects cells on the *inverse average division time* measured from
a discrete-molecule simulation of growth-through-division. The exact
discrete-molecule tau-leap (``kmc_engine``) is ~35x slower than the ODE and
OOMs above a few thousand cells, which makes discrete-molecule *evolution*
(50000 cells x 100 gens) infeasible.

This module implements the same selection principle as a **piecewise-deterministic
Markov process (PDMP)**: the cell composition follows the deterministic mass-action
ODE (Sato-Kaneko Eqs. 8-9, simplex-normalized) between divisions, and at each cell
division the molecule counts are split with **exact binomial partition noise**
(``c_i -> Binomial(c_i, 1/2)``, then renormalize). This is the large-N limit of the
discrete model that keeps the division-partition noise (the dominant, O(1/sqrt(N))
source that resets the cell every cycle) while dropping the subdominant within-cycle
reaction shot noise (which is the expensive part).

Fitness = realized specific growth rate = (total log-mass produced) / (window time),
i.e. the inverse average division time, measured over a fixed simulation window with
divisions triggered whenever the cell doubles (N reaches ``N_max``). Because the
composition is re-kicked at every division and only partially relaxes before the next
one, growth-rate fluctuations couple to the slow relaxation modes; selecting on this
realized rate penalizes soft modes *orthogonal* to growth (they add division-time
noise without raising the mean rate), which is the ingredient the deterministic
fixed-point selection lacks. That pressure shapes the single shared slow manifold
onto which environmental, genetic and noise perturbations all project (paper Fig 6).
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from config import Config

# float64 throughout: the mass-action RHS uses scatter-add (`.at[].add()`), whose
# float32 kernel is ~17x slower than float64 on the target GPUs, and the slow
# relaxation needs the precision anyway. Enabling x64 is idempotent with ode_engine.
jax.config.update("jax_enable_x64", True)

LN2 = float(np.log(2.0))
F = jnp.float64


@partial(jax.jit, static_argnums=(5,))
def _rhs_mu(x, subs, prods, cats, s, m, D):
    """Batched mass-action RHS (dx, mu). x:(B,k) f32, subs/prods/cats:(B,R) int32.

    Mirrors ode_engine.rhs but dtype-agnostic (used in float32 for speed).
    """
    B, k = x.shape
    xs = jnp.take_along_axis(x, subs, axis=1)
    xc = jnp.take_along_axis(x, cats, axis=1)
    flux = xs * xc
    bidx = jnp.arange(B)[:, None]
    react = jnp.zeros((B, k), x.dtype)
    react = react.at[bidx, prods].add(flux)
    react = react.at[bidx, subs].add(-flux)
    imp = D * s * x[:, m:2 * m]
    mu = imp.sum(axis=1)
    transport = jnp.zeros((B, k), x.dtype).at[:, :m].add(imp)
    dx = react + transport - mu[:, None] * x
    return dx, mu


@partial(jax.jit, static_argnums=(5, 6, 8))
def grow_chunk(x, logN, subs, prods, cats, m, D, s, n_steps, dt):
    """Advance the ODE for n_steps, accumulating log-mass into logN.

    No division inside the chunk (division is handled on the host between chunks,
    which is exact as long as n_steps*dt << one division cycle). Returns
    (x, logN) with x simplex-normalized and logN += integral of mu dt.
    """
    def step(carry, _):
        x, logN = carry
        dx, mu = _rhs_mu(x, subs, prods, cats, s, m, D)
        x = jnp.maximum(x + dt * dx, 0.0)
        x = x / x.sum(axis=1, keepdims=True)
        logN = logN + mu * dt
        return (x, logN), None
    (x, logN), _ = jax.lax.scan(step, (x, logN), None, length=n_steps)
    return x, logN


@partial(jax.jit, static_argnums=())
def binomial_split(x, N_max, key):
    """One cell division: integer counts c=round(x*N_max) -> Binomial(c,1/2), renormalize.

    x:(B,k) composition at division (N == N_max). Counts are rounded to integers so the
    partition is genuine molecule-partition noise. Returns the daughter composition x'
    (simplex-normalized). O(B*k) and only paid at division events.
    """
    c = jnp.round(x * N_max)
    kept = jax.random.binomial(key, c, 0.5).astype(x.dtype)
    tot = kept.sum(axis=1, keepdims=True)
    tot = jnp.where(tot <= 0.0, 1.0, tot)
    return kept / tot


def growth_fitness(subs, prods, cats, x0, s, cfg: Config, N_max: int,
                   window_steps: int, dt: float, chunk: int, key,
                   record_divisions: bool = False, max_records: int = 0,
                   prekick: bool = False):
    """Realized specific growth rate (inverse avg division time) over a window.

    subs/prods/cats: (B,R) int32 device arrays (one network per cell).
    x0: (B,k) warm-start compositions. s: (B,m) environment. Returns dict with
    ``mu`` (B,) realized growth rate = total log-mass / (simulated time),
    ``x`` (B,k) final composition, ``div`` (B,) division counts. If
    ``record_divisions`` is set, also returns ``records`` (list of (B,k) *mother*
    compositions at each division, i.e. the cell's composition when it reaches the
    division threshold) -- used for the Fig 6(b) noise cloud.

    Only the composition partition noise is modelled exactly (via ``binomial_split``);
    the fluctuation of the daughter's *total* count around N_max/2 (an O(1/sqrt(N))
    symmetric jitter of the division time) is neglected -- each division advances the
    log-mass by exactly ln 2. This is the noise that couples to the slow modes; the
    total-count jitter is subdominant and unbiased.
    """
    B, k, m, D = x0.shape[0], cfg.k, cfg.m, cfg.D
    x = jnp.asarray(x0, F)
    if prekick:
        # Start each cell in a freshly-divided state so the fitness always sees at
        # least one division-partition kick, even when mu is too low for the cell
        # to double again inside the window. This is the "inverse division time of a
        # just-divided cell" and keeps the soft-mode-pruning pressure mu-independent.
        key, kpk = jax.random.split(key)
        x = binomial_split(x, float(N_max), kpk)
    logN = jnp.zeros((B,), x.dtype)
    div = np.zeros(B, dtype=np.int64)
    records = []
    n_chunks = max(1, window_steps // chunk)
    steps_done = 0
    for _ in range(n_chunks):
        key, kc = jax.random.split(key)
        x, logN = grow_chunk(x, logN, subs, prods, cats, m, D, s, chunk, dt)
        steps_done += chunk
        logN_h = np.asarray(logN)
        mask = logN_h >= LN2
        if mask.any():
            idx = np.where(mask)[0]
            key, kd = jax.random.split(key)
            jidx = jnp.asarray(idx)
            xd = binomial_split(x[jidx], float(N_max), kd)
            if record_divisions and len(records) < max_records:
                comp = np.asarray(x[jidx])           # mother composition at division (pre-split)
                for r in range(comp.shape[0]):
                    if len(records) < max_records:
                        records.append(comp[r])
            x = x.at[jidx].set(xd)
            logN = logN.at[jidx].add(-LN2)
            div[idx] += 1
        if record_divisions and len(records) >= max_records:
            break                              # stop once the noise cloud is filled
    total_logmass = div * LN2 + np.asarray(logN)
    mu_real = total_logmass / (max(steps_done, 1) * dt)   # divide by steps actually simulated
    out = dict(mu=mu_real, x=np.asarray(x), div=div)
    if record_divisions:
        out["records"] = records
    return out
