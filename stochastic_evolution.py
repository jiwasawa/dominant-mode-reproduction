"""Stochastic division-time selection (the paper's actual selection rule).

Continues evolution from an ODE-evolved seed population, but now each mutant's
fitness is its **realized inverse average division time** under the PDMP engine
(`pdmp_engine.growth_fitness`): deterministic mass-action flow between divisions
plus exact binomial partition noise at each division. Selection on this realized
rate (rather than the noise-free ODE fixed-point rate) penalizes slow relaxation
modes that are orthogonal to growth, which is the ingredient that shapes the single
shared dominant mode of Fig 6.

Algorithm per generation: from n parents make nL mutants (random-replacement of
n_mut reactions, as in the paper), warm-start each at its parent's carried cycling
composition, run the PDMP window, and keep the top-n by realized growth rate.
"""
from __future__ import annotations

import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from network import make_mutant_batch
from pdmp_engine import growth_fitness


class TopN:
    """Keeps the n highest-fitness (network, composition) seen across sub-batches."""

    def __init__(self, n, R, k):
        self.n = n
        self.mu = np.full(n, -np.inf)
        self.subs = np.zeros((n, R), np.int16)
        self.prods = np.zeros((n, R), np.int16)
        self.cats = np.zeros((n, R), np.int16)
        self.x = np.zeros((n, k), np.float64)

    def update(self, mu, subs, prods, cats, x):
        mu_all = np.concatenate([self.mu, mu])
        subs_all = np.concatenate([self.subs, subs.astype(np.int16)])
        prods_all = np.concatenate([self.prods, prods.astype(np.int16)])
        cats_all = np.concatenate([self.cats, cats.astype(np.int16)])
        x_all = np.concatenate([self.x, x.astype(np.float64)])
        keep = np.argsort(mu_all)[-self.n:]
        self.mu, self.subs, self.prods, self.cats, self.x = (
            mu_all[keep], subs_all[keep], prods_all[keep],
            cats_all[keep], x_all[keep])


def _load_seed(seed_path, n_parents, cfg, index="best"):
    """Load an ODE-evolved snapshot and build n_parents seed cells.

    If the snapshot has >= n_parents networks, take the top-n by mu. Otherwise
    tile the single best network to n_parents (all identical; mutation + noise
    break the symmetry in generation 1).
    """
    d = np.load(seed_path)
    mu = np.asarray(d["mu"])
    order = np.argsort(mu)[::-1]
    R, k = cfg.n_reactions, cfg.k
    if order.size >= n_parents:
        sel = order[:n_parents]
        subs = d["subs"][sel].astype(np.int16)
        prods = d["prods"][sel].astype(np.int16)
        cats = d["cats"][sel].astype(np.int16)
        x = np.asarray(d["x"][sel]).astype(np.float64)
    else:
        i = order[0] if index == "best" else int(index)
        subs = np.broadcast_to(d["subs"][i].astype(np.int16), (n_parents, R)).copy()
        prods = np.broadcast_to(d["prods"][i].astype(np.int16), (n_parents, R)).copy()
        cats = np.broadcast_to(d["cats"][i].astype(np.int16), (n_parents, R)).copy()
        x = np.broadcast_to(np.asarray(d["x"][i]).astype(np.float64),
                            (n_parents, k)).copy()
    return subs, prods, cats, x


def evolve_stochastic(cfg: Config, seed_path, n_parents=300, L=30, n_gen=100,
                      N_max=100_000, window_steps=4000, dt=4.0, chunk=100,
                      sub_batch=3000, outdir="runs/stoch", snapshot_every=10,
                      resume=False, log=print):
    """Run stochastic division-time selection from an ODE-evolved seed."""
    R, k, m = cfg.n_reactions, cfg.k, cfg.m
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(cfg.seed + 101)
    s_row = jnp.full((m,), 1.0 / m, jnp.float64)
    key = jax.random.PRNGKey(cfg.seed + 7)

    latest = os.path.join(outdir, "latest.npz")
    if resume and os.path.exists(latest):
        d = np.load(latest)
        p_subs, p_prods, p_cats = d["subs"], d["prods"], d["cats"]
        parent_x, parent_mu = np.asarray(d["x"]), np.asarray(d["mu"])
        start_gen = int(d["gen"])
        with open(os.path.join(outdir, "rng_state.pkl"), "rb") as fh:
            st = pickle.load(fh)
            rng.bit_generator.state = st["state"]
            # Restore the actual JAX key so a resumed run continues the same noise
            # stream (falls back to a gen-derived key for pre-existing checkpoints).
            key = (jnp.asarray(st["key"]) if "key" in st
                   else jax.random.PRNGKey(st["gen"] * 2654435761 % (2**31)))
        hp = os.path.join(outdir, "history.npy")
        history = list(map(tuple, np.load(hp))) if os.path.exists(hp) else []
        log(f"[resume] gen {start_gen}; parent mu mean={parent_mu.mean():.4e}")
    else:
        p_subs, p_prods, p_cats, parent_x = _load_seed(seed_path, n_parents, cfg)
        parent_mu = np.full(n_parents, np.nan)
        start_gen = 0
        history = []
        np.savez(os.path.join(outdir, "gen000.npz"), subs=p_subs, prods=p_prods,
                 cats=p_cats, x=parent_x, mu=parent_mu, gen=0)
        log(f"[seed] {n_parents} parents from {seed_path}")

    def eval_subbatch(ss, pp, cc, xx, kk):
        B = ss.shape[0]
        s = jnp.broadcast_to(s_row, (B, m))
        res = growth_fitness(jnp.asarray(ss, jnp.int32), jnp.asarray(pp, jnp.int32),
                             jnp.asarray(cc, jnp.int32), jnp.asarray(xx, jnp.float64),
                             s, cfg, N_max, window_steps, dt, chunk, kk, prekick=True)
        return res["mu"], res["x"], res["div"]

    for gen in range(start_gen + 1, n_gen + 1):
        tg = time.time()
        top = TopN(n_parents, R, k)
        buf_s, buf_p, buf_c, buf_x, buf_n = [], [], [], [], 0
        div_tot = []

        def flush():
            nonlocal buf_s, buf_p, buf_c, buf_x, buf_n, key
            if buf_n == 0:
                return
            ss = np.concatenate(buf_s); pp = np.concatenate(buf_p)
            cc = np.concatenate(buf_c); xx = np.concatenate(buf_x)
            key, kk = jax.random.split(key)
            mu, x, dv = eval_subbatch(ss, pp, cc, xx, kk)
            top.update(mu, ss, pp, cc, x)
            div_tot.append(dv)
            buf_s, buf_p, buf_c, buf_x, buf_n = [], [], [], [], 0

        for pi in range(n_parents):
            ms, mp, mc = make_mutant_batch(
                p_subs[pi].astype(np.int32), p_prods[pi].astype(np.int32),
                p_cats[pi].astype(np.int32), L, cfg.n_mut_evo, cfg, rng)
            buf_s.append(ms); buf_p.append(mp); buf_c.append(mc)
            buf_x.append(np.broadcast_to(parent_x[pi], (L, k)).copy())
            buf_n += L
            if buf_n >= sub_batch:
                flush()
        flush()

        p_subs, p_prods, p_cats = top.subs, top.prods, top.cats
        parent_x, parent_mu = top.x, top.mu
        dv = np.concatenate(div_tot)
        history.append((gen, float(parent_mu.mean()), float(parent_mu.max()),
                        float(dv.mean())))
        payload = dict(subs=p_subs, prods=p_prods, cats=p_cats, x=parent_x,
                       mu=parent_mu, gen=gen)
        np.savez(latest, **payload)
        if gen % snapshot_every == 0 or gen == n_gen:
            np.savez(os.path.join(outdir, f"gen{gen:03d}.npz"), **payload)
        with open(os.path.join(outdir, "rng_state.pkl"), "wb") as fh:
            pickle.dump({"gen": gen, "state": rng.bit_generator.state,
                         "key": np.asarray(key)}, fh)
        np.save(os.path.join(outdir, "history.npy"), np.array(history))
        log(f"[gen {gen:3d}] mu mean={parent_mu.mean():.4e} max={parent_mu.max():.4e} "
            f"<div>={dv.mean():.1f}  ({time.time()-tg:.1f}s)")

    return dict(subs=p_subs, prods=p_prods, cats=p_cats, x=parent_x,
                mu=parent_mu, history=history)
