"""Unit tests for the stochastic tau-leap engine."""
import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from network import generate_network
from kmc_engine import tau_leap_step, divide

SMALL = Config(k=100, m=10)


def _setup(B=4, N0=20000):
    rng = np.random.default_rng(11)
    net = generate_network(SMALL, rng)
    subs = jnp.broadcast_to(jnp.asarray(net.subs)[None], (B, SMALL.n_reactions))
    prods = jnp.broadcast_to(jnp.asarray(net.prods)[None], (B, SMALL.n_reactions))
    cats = jnp.broadcast_to(jnp.asarray(net.cats)[None], (B, SMALL.n_reactions))
    s = jnp.broadcast_to(jnp.full(SMALL.m, 1.0 / SMALL.m, jnp.float32), (B, SMALL.m))
    x0 = rng.dirichlet(np.ones(SMALL.k))
    n = jnp.broadcast_to(jnp.asarray(np.round(x0 * N0).astype(np.int32))[None],
                         (B, SMALL.k)).copy()
    return n, subs, prods, cats, s


def test_reactions_conserve_N_when_import_off():
    n, subs, prods, cats, s = _setup()
    N0 = np.asarray(n.sum(1))
    key = jax.random.PRNGKey(0)
    for _ in range(100):
        key, kk = jax.random.split(key)
        n = tau_leap_step(n, subs, prods, cats, s, SMALL.m, 0.0, 2.0, kk)
    assert np.array_equal(np.asarray(n.sum(1)), N0)     # exact conservation
    assert bool((np.asarray(n) >= 0).all())             # non-negativity


def test_import_grows_N():
    n, subs, prods, cats, s = _setup()
    N0 = int(n.sum(1)[0])
    key = jax.random.PRNGKey(1)
    for _ in range(200):
        key, kk = jax.random.split(key)
        n = tau_leap_step(n, subs, prods, cats, s, SMALL.m, SMALL.D, 4.0, kk)
    assert int(n.sum(1)[0]) >= N0                        # import only adds
    assert bool((np.asarray(n) >= 0).all())


def test_division_halves_counts_in_expectation():
    n, subs, prods, cats, s = _setup(B=64, N0=40000)
    key = jax.random.PRNGKey(2)
    kept = np.asarray(divide(n, key))
    ratio = kept.sum(1).mean() / 40000
    assert 0.45 < ratio < 0.55                           # ~half on average
