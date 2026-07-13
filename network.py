"""Catalytic reaction network generation and mutation (host-side, numpy).

A network is a set of exactly ``round(rho*k^2)`` reactions, each a triple
``(substrate j, product i, catalyst l)`` meaning ``j + l -> i + l``.

Enforced constraints (all unit-tested):
  * i != j                 (product differs from substrate)
  * l in [2m, k)           (catalyst is one of the k-2m catalyst species)
  * l != i and l != j      (no autocatalysis; catalyst is a distinct "third" species)
  * unique (j -> i) pairs  (no duplicate substrate->product reactions)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import Config


@dataclass(frozen=True)
class Network:
    subs: np.ndarray   # substrate j, shape (R,), int32
    prods: np.ndarray  # product i,   shape (R,), int32
    cats: np.ndarray   # catalyst l,  shape (R,), int32

    def codes(self, k: int) -> np.ndarray:
        """Encode each reaction's (substrate, product) pair as j*k + i."""
        return self.subs.astype(np.int64) * k + self.prods.astype(np.int64)


def _sample_catalysts(prods: np.ndarray, subs: np.ndarray, cfg: Config,
                      rng: np.random.Generator) -> np.ndarray:
    """Uniform catalysts in [2m, k), rejecting l == product or l == substrate."""
    n = prods.shape[0]
    cats = rng.integers(cfg.catalyst_lo, cfg.k, size=n)
    for _ in range(64):
        bad = (cats == prods) | (cats == subs)
        if not bad.any():
            break
        cats[bad] = rng.integers(cfg.catalyst_lo, cfg.k, size=int(bad.sum()))
    else:
        raise RuntimeError("catalyst rejection sampling failed to converge")
    return cats.astype(np.int32)


def _sample_new_pairs(n_new: int, occupied: np.ndarray, cfg: Config,
                      rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample n_new unique (j, i) pairs (j!=i) whose code is not already occupied.

    ``occupied`` is a boolean array of length k*k that is mutated in place to
    mark the newly taken codes.
    """
    k = cfg.k
    js = np.empty(n_new, np.int64)
    ins = np.empty(n_new, np.int64)
    filled = 0
    while filled < n_new:
        cand = rng.integers(0, k * k, size=2 * (n_new - filled) + 16)
        cj = cand // k
        ci = cand % k
        ok = (cj != ci) & (~occupied[cand])
        cand = np.unique(cand[ok])           # dedupe within this draw
        take = cand[: n_new - filled]
        occupied[take] = True
        js[filled:filled + take.shape[0]] = take // k
        ins[filled:filled + take.shape[0]] = take % k
        filled += take.shape[0]
    return js, ins


def generate_network(cfg: Config, rng: np.random.Generator) -> Network:
    """Generate a random network with exactly cfg.n_reactions reactions."""
    R, k = cfg.n_reactions, cfg.k
    # Sample R unique ordered pairs (j, i) with j != i via a permutation of codes.
    codes = rng.permutation(k * k)
    j = codes // k
    i = codes % k
    keep = j != i
    j = j[keep][:R].astype(np.int32)
    i = i[keep][:R].astype(np.int32)
    cats = _sample_catalysts(i, j, cfg, rng)
    return Network(subs=j, prods=i, cats=cats)


def mutate(net: Network, n_mut: int, cfg: Config,
           rng: np.random.Generator) -> Network:
    """Replace exactly n_mut reactions, preserving all constraints and count."""
    R, k = cfg.n_reactions, cfg.k
    remove = rng.choice(R, size=n_mut, replace=False)
    keep_mask = np.ones(R, dtype=bool)
    keep_mask[remove] = False

    occupied = np.zeros(k * k, dtype=bool)
    occupied[net.codes(k)[keep_mask]] = True     # kept pairs stay occupied

    new_j, new_i = _sample_new_pairs(n_mut, occupied, cfg, rng)
    new_cat = _sample_catalysts(new_i.astype(np.int32), new_j.astype(np.int32),
                                cfg, rng)

    subs = net.subs.copy()
    prods = net.prods.copy()
    cats = net.cats.copy()
    subs[remove] = new_j.astype(np.int32)
    prods[remove] = new_i.astype(np.int32)
    cats[remove] = new_cat
    return Network(subs=subs, prods=prods, cats=cats)


def make_mutant_batch(ps: np.ndarray, pp: np.ndarray, pc: np.ndarray,
                      B: int, n_mut: int, cfg: Config,
                      rng: np.random.Generator
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized generation of B mutants of a single parent (subs/prods/cats).

    Returns (B, R) int32 arrays. This is the fast path used *during evolution*
    (millions of throwaway mutants): it enforces i!=j, catalyst in [2m,k), and
    l not in {i,j}, but accepts the rare within-row duplicate position / pair
    (birthday prob ~a few %), which is negligible for intermediate mutants.
    The exact, fully-deduped :func:`mutate` is used for the final network and
    for Fig 6(a). Parent identity is 1:1 (all B rows share this parent).
    """
    R, k = cfg.n_reactions, cfg.k
    subs = np.broadcast_to(ps, (B, R)).copy()
    prods = np.broadcast_to(pp, (B, R)).copy()
    cats = np.broadcast_to(pc, (B, R)).copy()
    pos = rng.integers(0, R, size=(B, n_mut))          # positions to replace

    code = rng.integers(0, k * k, size=(B, n_mut))
    nj = code // k
    ni = code % k
    bad = nj == ni
    while bad.any():
        rc = rng.integers(0, k * k, size=int(bad.sum()))
        nj[bad], ni[bad] = rc // k, rc % k
        bad = nj == ni

    nc = rng.integers(cfg.catalyst_lo, k, size=(B, n_mut))
    bad = (nc == ni) | (nc == nj)
    while bad.any():
        nc[bad] = rng.integers(cfg.catalyst_lo, k, size=int(bad.sum()))
        bad = (nc == ni) | (nc == nj)

    rows = np.arange(B)[:, None]
    subs[rows, pos] = nj.astype(np.int32)
    prods[rows, pos] = ni.astype(np.int32)
    cats[rows, pos] = nc.astype(np.int32)
    return subs, prods, cats


def make_mutant_batch_swap(ps: np.ndarray, pp: np.ndarray, pc: np.ndarray,
                           B: int, n_swap: int, cfg: Config,
                           rng: np.random.Generator
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Degree-preserving mutation (Sato-Kaneko 2020): swap substrates between
    reaction pairs, conserving every species' in/out-degree and catalyst counts.

    For a pair of reactions (j+k->i, j'+k'->i') a valid swap gives
    (j'+k->i, j+k'->i'), keeping products i,i' and catalysts k,k'. Each swap
    changes 2 reactions, so n_swap ~= n_mut/2 to modify ~n_mut reactions.
    Skips a swap that would violate i!=j, l!=j (constraints). Rare duplicate
    (j->i) pairs are accepted (intermediate mutants).
    """
    R = cfg.n_reactions
    subs = np.broadcast_to(ps, (B, R)).copy()
    prods = np.broadcast_to(pp, (B, R)).copy()
    cats = np.broadcast_to(pc, (B, R)).copy()
    rows = np.arange(B)
    for _ in range(n_swap):
        a = rng.integers(0, R, B)
        b = rng.integers(0, R, B)
        sa = subs[rows, a]; sb = subs[rows, b]
        pa = prods[rows, a]; pb = prods[rows, b]
        ca = cats[rows, a]; cb = cats[rows, b]
        ok = ((a != b) & (sa != sb) & (pa != sb) & (pb != sa) &
              (ca != sb) & (cb != sa))
        r = rows[ok]
        subs[r, a[ok]] = sb[ok]      # reaction a takes b's substrate
        subs[r, b[ok]] = sa[ok]      # reaction b takes a's substrate
    return subs, prods, cats


def validate(net: Network, cfg: Config) -> None:
    """Assert every generation constraint. Raises AssertionError on violation."""
    R, k = cfg.n_reactions, cfg.k
    assert net.subs.shape == net.prods.shape == net.cats.shape == (R,)
    assert np.all(net.subs != net.prods), "product == substrate"
    assert np.all(net.cats >= cfg.catalyst_lo) and np.all(net.cats < k), \
        "catalyst outside [2m, k)"
    assert np.all(net.cats != net.prods) and np.all(net.cats != net.subs), \
        "autocatalysis (catalyst == substrate or product)"
    codes = net.codes(k)
    assert np.unique(codes).shape[0] == R, "duplicate (j->i) pairs"
