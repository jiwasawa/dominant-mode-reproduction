"""Unit tests for network generation and mutation constraints."""
import dataclasses

import numpy as np
import pytest

from config import Config
from network import generate_network, mutate, make_mutant_batch, validate

SMALL = Config(k=100, m=10)   # R = rho*k^2 = 750, fast


@pytest.fixture
def rng():
    return np.random.default_rng(123)


def test_generate_constraints(rng):
    net = generate_network(SMALL, rng)
    validate(net, SMALL)                       # raises on any violation
    assert net.subs.shape[0] == SMALL.n_reactions


def test_generate_exact_count(rng):
    net = generate_network(SMALL, rng)
    assert net.subs.shape == (SMALL.n_reactions,)
    # exact count, unique pairs
    assert np.unique(net.codes(SMALL.k)).shape[0] == SMALL.n_reactions


def test_catalyst_pool(rng):
    net = generate_network(SMALL, rng)
    assert net.cats.min() >= SMALL.catalyst_lo
    assert net.cats.max() < SMALL.k
    assert np.all(net.cats != net.subs)
    assert np.all(net.cats != net.prods)


def test_mutation_exact_count(rng):
    net = generate_network(SMALL, rng)
    n_mut = SMALL.n_mut_evo
    mut = mutate(net, n_mut, SMALL, rng)
    validate(mut, SMALL)
    # symmetric difference of the (j->i) pair sets is exactly 2*n_mut rows
    old = set(net.codes(SMALL.k).tolist())
    new = set(mut.codes(SMALL.k).tolist())
    assert len(old - new) == n_mut
    assert len(new - old) == n_mut


def test_mutation_preserves_total(rng):
    net = generate_network(SMALL, rng)
    mut = mutate(net, SMALL.n_mut_evo, SMALL, rng)
    assert mut.subs.shape == net.subs.shape


def test_make_mutant_batch_constraints(rng):
    """The fast batched (evolution-path) mutant generator keeps the hard
    constraints (product != substrate, catalyst in the catalyst range, no
    autocatalysis). Unique j->i pairs are NOT strictly guaranteed here (a
    documented speed tradeoff); assert the duplicate rate is negligible."""
    net = generate_network(SMALL, rng)
    B, n_mut = 16, SMALL.n_mut_evo
    ms, mp, mc = make_mutant_batch(net.subs.astype(np.int32),
                                   net.prods.astype(np.int32),
                                   net.cats.astype(np.int32), B, n_mut, SMALL, rng)
    assert ms.shape == (B, SMALL.n_reactions)
    assert np.all(mp != ms)                                    # product != substrate
    assert np.all((mc >= SMALL.catalyst_lo) & (mc < SMALL.k))  # catalyst range
    assert np.all(mc != ms) and np.all(mc != mp)               # no autocatalysis
    # duplicate (j->i) pairs are rare (< 2% of reactions) per mutant
    for b in range(B):
        codes = ms[b].astype(np.int64) * SMALL.k + mp[b]
        dup_frac = 1.0 - np.unique(codes).size / SMALL.n_reactions
        assert dup_frac < 0.02


def test_config_derived_counts():
    cfg = Config()
    assert cfg.n_reactions == 75_000
    assert cfg.n_mut_evo == 75
    assert cfg.n_mut_fig6a == 375
    assert cfg.n_catalysts == 980
