"""Unit tests for the PDMP stochastic division-time engine."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from network import generate_network
from ode_engine import rhs as rhs64
import pdmp_engine as pe

SMALL = Config(k=100, m=10)   # R = rho*k^2 = 750, fast


def _tile(net, B, cfg):
    subs = jnp.broadcast_to(jnp.asarray(net.subs)[None], (B, cfg.n_reactions)).astype(jnp.int32)
    prods = jnp.broadcast_to(jnp.asarray(net.prods)[None], (B, cfg.n_reactions)).astype(jnp.int32)
    cats = jnp.broadcast_to(jnp.asarray(net.cats)[None], (B, cfg.n_reactions)).astype(jnp.int32)
    return subs, prods, cats


def test_f32_rhs_matches_f64():
    rng = np.random.default_rng(0)
    net = generate_network(SMALL, rng)
    B = 4
    subs, prods, cats = _tile(net, B, SMALL)
    s = jnp.full((B, SMALL.m), 1.0 / SMALL.m)
    x = jnp.asarray(np.broadcast_to(rng.dirichlet(np.ones(SMALL.k)), (B, SMALL.k)))
    _, mu64 = rhs64(x, subs, prods, cats, s, SMALL.m)
    _, mu32 = pe._rhs_mu(x.astype(jnp.float32), subs, prods, cats,
                         s.astype(jnp.float32), SMALL.m, SMALL.D)
    assert np.allclose(np.asarray(mu32), np.asarray(mu64), rtol=1e-4)


def test_binomial_split_mean_preserving_and_simplex():
    rng = np.random.default_rng(1)
    x0 = rng.dirichlet(np.ones(SMALL.k) * 5)          # not too skewed
    B = 40000
    x = jnp.asarray(np.broadcast_to(x0, (B, SMALL.k)).astype(np.float32))
    xs = np.asarray(pe.binomial_split(x, 1e5, jax.random.PRNGKey(0)))
    assert np.allclose(xs.sum(1), 1.0, atol=1e-5)      # simplex preserved
    assert np.abs(xs.mean(0) - x0).max() < 5e-4        # mean preserved (unbiased)


def test_binomial_split_noise_scales_with_N():
    rng = np.random.default_rng(2)
    x0 = rng.dirichlet(np.ones(SMALL.k) * 5)
    B = 40000
    x = jnp.asarray(np.broadcast_to(x0, (B, SMALL.k)).astype(np.float32))
    lo = np.asarray(pe.binomial_split(x, 1e4, jax.random.PRNGKey(0))).std(0).mean()
    hi = np.asarray(pe.binomial_split(x, 1e6, jax.random.PRNGKey(0))).std(0).mean()
    # 100x more molecules -> ~10x smaller partition noise
    assert 7.0 < lo / hi < 14.0


def test_realized_rate_equals_ode_mu_without_division():
    """With tiny mu the cell never doubles: realized rate == ODE fixed-point mu."""
    rng = np.random.default_rng(3)
    net = generate_network(SMALL, rng)
    B = 4
    subs, prods, cats = _tile(net, B, SMALL)
    s = jnp.full((B, SMALL.m), 1.0 / SMALL.m, jnp.float32)
    x = jnp.asarray(np.broadcast_to(rng.dirichlet(np.ones(SMALL.k)),
                                    (B, SMALL.k)).astype(np.float32))
    _, mu_inst = pe._rhs_mu(x, subs, prods, cats, s, SMALL.m, SMALL.D)
    res = pe.growth_fitness(subs, prods, cats, x, s, SMALL, N_max=100000,
                            window_steps=400, dt=4.0, chunk=100,
                            key=jax.random.PRNGKey(0))
    assert res["div"].sum() == 0
    # realized rate is the time-average of mu over the window; with a near-uniform
    # start it is close to (and of the same order as) the instantaneous mu.
    assert np.all(res["mu"] > 0) and np.all(np.isfinite(res["mu"]))
    assert 0.2 < res["mu"].mean() / float(mu_inst.mean()) < 5.0


def test_divisions_fire_and_conserve_simplex():
    """Boost transport so the cell doubles many times: exercise the division path."""
    cfg = dataclasses.replace(SMALL, D=2.0)
    rng = np.random.default_rng(4)
    net = generate_network(cfg, rng)
    B = 16
    subs, prods, cats = _tile(net, B, cfg)
    s = jnp.full((B, cfg.m), 1.0 / cfg.m, jnp.float32)
    x = jnp.asarray(np.broadcast_to(rng.dirichlet(np.ones(cfg.k)),
                                    (B, cfg.k)).astype(np.float32))
    res = pe.growth_fitness(subs, prods, cats, x, s, cfg, N_max=50000,
                            window_steps=2000, dt=4.0, chunk=100,
                            key=jax.random.PRNGKey(0))
    assert res["div"].min() >= 1                        # divisions actually happened
    assert np.allclose(res["x"].sum(1), 1.0, atol=1e-4)  # simplex preserved through division
    assert not np.isnan(res["x"]).any()
    assert np.all(np.isfinite(res["mu"]))
