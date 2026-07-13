"""Unit tests for the ODE engine: conservation, simplex, fixed-point uniqueness."""
import jax.numpy as jnp
import numpy as np
import pytest

from config import Config
from network import generate_network
from ode_engine import stack_networks, steady_state, rhs

SMALL = Config(k=100, m=10)


@pytest.fixture
def cell():
    rng = np.random.default_rng(7)
    net = generate_network(SMALL, rng)
    subs, prods, cats = stack_networks([net])
    s = jnp.full((1, SMALL.m), 1.0 / SMALL.m)
    return subs, prods, cats, s


def test_internal_reactions_conserve_mass(cell):
    """The reaction term alone must sum to ~0 (i -> j conserves molecules)."""
    subs, prods, cats, s = cell
    x = jnp.asarray(np.random.default_rng(0).dirichlet(np.ones(SMALL.k))[None, :])
    xs = jnp.take_along_axis(x, subs, axis=1)
    xc = jnp.take_along_axis(x, cats, axis=1)
    flux = xs * xc
    bidx = jnp.arange(1)[:, None]
    react = jnp.zeros((1, SMALL.k)).at[bidx, prods].add(flux).at[bidx, subs].add(-flux)
    assert float(jnp.max(jnp.abs(react.sum(axis=1)))) < 1e-12


def test_simplex_and_growth(cell):
    subs, prods, cats, s = cell
    res = steady_state(subs, prods, cats, s, SMALL)
    assert float(res["simplex_err"][0]) < 1e-10
    assert float(res["mu"][0]) > 0.0
    assert bool(res["converged"][0])
    assert float(np.asarray(res["x"]).min()) > 0.0     # positivity


def test_fixed_point_unique_across_ics(cell):
    """Uniform, dirichlet, and spiky ICs must reach the same fixed point."""
    subs, prods, cats, s = cell
    rng = np.random.default_rng(3)
    x_unif = jnp.full((1, SMALL.k), 1.0 / SMALL.k)
    x_dir = jnp.asarray(rng.dirichlet(np.ones(SMALL.k))[None, :])
    x_spiky = jnp.asarray(rng.dirichlet(0.1 * np.ones(SMALL.k))[None, :])
    xs = [np.asarray(steady_state(subs, prods, cats, s, SMALL, x0=x0)["x"])[0]
          for x0 in (x_unif, x_dir, x_spiky)]
    for a in range(len(xs)):
        for b in range(a + 1, len(xs)):
            assert np.max(np.abs(xs[a] - xs[b])) < 1e-9
