"""Evolutionary driver: generate mutants, select on growth rate, iterate.

Algorithm (PRE 97, 042410): n random parents; each generation, from the n
parents produce nL mutants, evaluate each mutant's steady-growth rate mu, and
select the top n mutants as next-generation parents. Mutants are warm-started
from their parent's fixed point (mutation distance is ~0.1%) to cut relaxation.

Runs in sub-batches to bound GPU memory; keeps a running top-n tracker so only
n networks + one sub-batch are resident at a time.
"""
from __future__ import annotations

import os
import pickle
import time

import jax.numpy as jnp
import numpy as np

from config import Config
from network import (Network, generate_network, make_mutant_batch,
                     make_mutant_batch_swap, validate)
from ode_engine import integrate, rhs, stack_networks, steady_state


def evaluate(subs_np, prods_np, cats_np, x0_np, s_row, cfg, n_steps, dt):
    """Warm/cold integrate a sub-batch for n_steps; return (mu, x*) as numpy."""
    B = subs_np.shape[0]
    subs = jnp.asarray(subs_np, jnp.int32)
    prods = jnp.asarray(prods_np, jnp.int32)
    cats = jnp.asarray(cats_np, jnp.int32)
    x0 = jnp.asarray(x0_np)
    s = jnp.broadcast_to(s_row, (B, cfg.m))
    x = integrate(x0, subs, prods, cats, s, cfg.m, n_steps, dt)
    _, mu = rhs(x, subs, prods, cats, s, cfg.m)
    return np.asarray(mu), np.asarray(x)


class TopN:
    """Keeps the n highest-mu (network, x*) seen across sub-batches."""

    def __init__(self, n, R, k):
        self.n = n
        self.mu = np.full(n, -np.inf)
        self.subs = np.zeros((n, R), np.int16)
        self.prods = np.zeros((n, R), np.int16)
        self.cats = np.zeros((n, R), np.int16)
        self.x = np.zeros((n, k))

    def update(self, mu, subs, prods, cats, x):
        mu_all = np.concatenate([self.mu, mu])
        subs_all = np.concatenate([self.subs, subs.astype(np.int16)])
        prods_all = np.concatenate([self.prods, prods.astype(np.int16)])
        cats_all = np.concatenate([self.cats, cats.astype(np.int16)])
        x_all = np.concatenate([self.x, x])
        keep = np.argsort(mu_all)[-self.n:]
        self.mu, self.subs, self.prods, self.cats, self.x = (
            mu_all[keep], subs_all[keep], prods_all[keep],
            cats_all[keep], x_all[keep])


def cold_evaluate_parents(parents, s_row, cfg):
    """One-time cold solve of the initial random parents (returns x*, mu)."""
    subs, prods, cats = stack_networks(parents)
    s = jnp.broadcast_to(s_row, (len(parents), cfg.m))
    res = steady_state(subs, prods, cats, s, cfg)
    return np.asarray(res["x"]), np.asarray(res["mu"])


def evolve(cfg: Config, n_parents=None, L=None, n_gen=None,
           sub_batch=2000, warm_steps=100, dt=4.0, outdir="runs/evo",
           snapshot_every=10, resume=False, mutation="replace", log=print):
    """Run the evolutionary simulation.

    Cold gen-0 solve uses cfg.dt (stable from uniform); warm-started mutant
    evaluation uses the faster (dt, warm_steps) validated in warm_sweep.py.
    Saves ``latest.npz`` every generation (overwrite) plus ``gen{g}.npz``
    snapshots every ``snapshot_every`` gens and at the final gen (bounds disk).
    """
    n_parents = n_parents or cfg.n_parents
    L = L or cfg.L
    n_gen = n_gen or cfg.n_gen
    R, k = cfg.n_reactions, cfg.k
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    s_row = jnp.full((cfg.m,), 1.0 / cfg.m)

    latest = os.path.join(outdir, "latest.npz")
    if resume and os.path.exists(latest):
        d = np.load(latest)
        p_subs, p_prods, p_cats = d["subs"], d["prods"], d["cats"]
        parent_x, parent_mu = np.asarray(d["x"]), np.asarray(d["mu"])
        start_gen = int(d["gen"])
        with open(os.path.join(outdir, "rng_state.pkl"), "rb") as fh:
            rng.bit_generator.state = pickle.load(fh)["state"]
        hp = os.path.join(outdir, "history.npy")
        history = list(map(tuple, np.load(hp))) if os.path.exists(hp) else []
        log(f"[resume] from gen {start_gen}; parent mu mean={parent_mu.mean():.4e}")
    else:
        log(f"[gen 0] generating {n_parents} random parents (cold solve)...")
        t0 = time.time()
        parents = [generate_network(cfg, rng) for _ in range(n_parents)]
        parent_x, parent_mu = cold_evaluate_parents(parents, s_row, cfg)
        p_subs = np.stack([p.subs for p in parents]).astype(np.int16)
        p_prods = np.stack([p.prods for p in parents]).astype(np.int16)
        p_cats = np.stack([p.cats for p in parents]).astype(np.int16)
        log(f"  cold solve done in {time.time()-t0:.1f}s; "
            f"parent mu mean={parent_mu.mean():.3e} max={parent_mu.max():.3e}")
        # Initial random network: reference for Fig 4(b) / Fig 6 gray dots.
        np.savez(os.path.join(outdir, "gen000.npz"), subs=p_subs, prods=p_prods,
                 cats=p_cats, x=parent_x, mu=parent_mu, gen=0)
        start_gen = 0
        history = []

    for gen in range(start_gen + 1, n_gen + 1):
        tg = time.time()
        top = TopN(n_parents, R, k)
        # Accumulate mutants across parents into sub-batches.
        buf_s, buf_p, buf_c, buf_x = [], [], [], []
        buf_n = 0

        def flush():
            nonlocal buf_s, buf_p, buf_c, buf_x, buf_n
            if buf_n == 0:
                return
            ss = np.concatenate(buf_s); pp = np.concatenate(buf_p)
            cc = np.concatenate(buf_c); xx = np.concatenate(buf_x)
            mu, x = evaluate(ss, pp, cc, xx, s_row, cfg, warm_steps, dt)
            top.update(mu, ss, pp, cc, x)
            buf_s, buf_p, buf_c, buf_x = [], [], [], []
            buf_n = 0

        for pi in range(n_parents):
            if mutation == "swap":
                ms, mp, mc = make_mutant_batch_swap(
                    p_subs[pi].astype(np.int32), p_prods[pi].astype(np.int32),
                    p_cats[pi].astype(np.int32), L, cfg.n_mut_evo // 2, cfg, rng)
            else:
                ms, mp, mc = make_mutant_batch(
                    p_subs[pi].astype(np.int32), p_prods[pi].astype(np.int32),
                    p_cats[pi].astype(np.int32), L, cfg.n_mut_evo, cfg, rng)
            buf_s.append(ms); buf_p.append(mp); buf_c.append(mc)
            buf_x.append(np.broadcast_to(parent_x[pi], (L, k)).copy())
            buf_n += L
            if buf_n >= sub_batch:
                flush()
        flush()

        # New parents = top-n mutants.
        p_subs, p_prods, p_cats = top.subs, top.prods, top.cats
        parent_x, parent_mu = top.x, top.mu
        history.append((gen, float(parent_mu.mean()), float(parent_mu.max())))
        payload = dict(subs=p_subs, prods=p_prods, cats=p_cats, x=parent_x,
                       mu=parent_mu, gen=gen)
        np.savez(os.path.join(outdir, "latest.npz"), **payload)
        if gen % snapshot_every == 0 or gen == n_gen:
            np.savez(os.path.join(outdir, f"gen{gen:03d}.npz"), **payload)
        with open(os.path.join(outdir, "rng_state.pkl"), "wb") as fh:
            pickle.dump({"gen": gen, "state": rng.bit_generator.state}, fh)
        np.save(os.path.join(outdir, "history.npy"), np.array(history))
        log(f"[gen {gen:3d}] mu mean={parent_mu.mean():.4e} "
            f"max={parent_mu.max():.4e}  ({time.time()-tg:.1f}s)")

    np.save(os.path.join(outdir, "history.npy"), np.array(history))
    return dict(subs=p_subs, prods=p_prods, cats=p_cats, x=parent_x,
                mu=parent_mu, history=history)
