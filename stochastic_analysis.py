"""Fig 6 analysis: are environmental, mutation and noise changes congruent?

Builds the Fig-4 PCA space from a network's cross-environment log-concentrations,
then projects three perturbation clouds onto it and quantifies how much each
concentrates on the environmental dominant mode (env-PC1):

  * environmental : ODE steady states over many (E, eps)  -> defines the basis.
  * mutation      : ODE steady states of 0.5%-mutated networks (paper Fig 6a).
  * reaction noise: composition recorded at each cell division under the PDMP
                    stochastic engine (paper Fig 6b), with an independent
                    discrete-molecule tau-leap cross-check.

The same measurement is applied to the ODE-evolved control and the
stochastically-evolved network, so the only difference is the selection rule.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from config import Config
from network import Network, mutate
from environment import sample_stress, original_s
import analysis as A
from ode_engine import integrate
from pdmp_engine import growth_fitness, binomial_split, grow_chunk, LN2


def congruence(Xcloud: np.ndarray, v1: np.ndarray) -> dict:
    """How much of a cloud's variation lies along the env dominant mode v1.

    Xcloud: (N,k) log-concentrations of the cloud. v1: (k,) unit env-PC1 vector.
    Returns fraction of the cloud's total variance captured by v1, the angle
    between the cloud's own top eigenvector and v1, and the cloud's own PC1 EVR.
    """
    Xc = Xcloud - Xcloud.mean(0)
    cov = Xc.T @ Xc / max(1, Xc.shape[0] - 1)
    total = np.trace(cov)
    frac_v1 = float(v1 @ cov @ v1 / (total + 1e-30))
    w, V = np.linalg.eigh(cov)
    top = V[:, -1]
    cos = abs(float(top @ v1)) / (np.linalg.norm(top) * np.linalg.norm(v1) + 1e-30)
    ang = float(np.degrees(np.arccos(min(1.0, cos))))
    own_pc1_evr = float(w[-1] / (w.sum() + 1e-30))
    return dict(frac_on_env_pc1=frac_v1, angle_to_env_pc1_deg=ang,
                own_pc1_evr=own_pc1_evr)


def _single_rhs(x, subs, prods, cats, s, m, D):
    flux = x[subs] * x[cats]
    react = jnp.zeros_like(x).at[prods].add(flux).at[subs].add(-flux)
    imp = D * s * x[m:2 * m]
    mu = imp.sum()
    transport = jnp.zeros_like(x).at[:m].add(imp)
    return react + transport - mu * x


def relaxation_spectrum(net: dict, cfg: Config, v1: np.ndarray, n_modes=8,
                        relax_steps=20000, dt=4.0):
    """Log-space Jacobian relaxation times and their alignment with env-PC1 (v1).

    The Jacobian must be taken at the ODE fixed point, so ``net['x']`` (which may be
    a carried, still-cycling composition for a stochastically evolved network) is
    first relaxed to the fixed point under the original environment. Only *stable*
    modes (Re lambda < 0) are treated as relaxation modes; the marginal uniform-scaling
    direction of the simplex normalization (Re lambda ~ 0) is excluded rather than
    reported as a spurious ultra-slow mode. Returns the slowest ``n_modes`` relaxation
    times, the |cos| of each mode with v1, and a soft-mode count (modes slower than
    1/10 of the slowest).
    """
    B = 1
    subs = jnp.asarray(net["subs"])[None]; prods = jnp.asarray(net["prods"])[None]
    cats = jnp.asarray(net["cats"])[None]
    s = jnp.full((B, cfg.m), 1.0 / cfg.m)
    x0 = jnp.asarray(np.asarray(net["x"], np.float64))[None]
    xrel = integrate(x0, subs, prods, cats, s, cfg.m, relax_steps, dt)[0]
    Jx = np.asarray(jax.jacfwd(_single_rhs)(
        xrel, subs[0], prods[0], cats[0],
        jnp.asarray(np.full(cfg.m, 1.0 / cfg.m)), cfg.m, cfg.D))
    x = np.asarray(xrel)
    Jlog = (Jx * x[None, :]) / x[:, None]
    w, V = np.linalg.eig(Jlog)
    re = w.real
    stable = np.where(re < -1e-12)[0]                 # genuine relaxation modes only
    order = stable[np.argsort(-re[stable])][:n_modes]
    taus = -1.0 / re[order]
    aligns = [abs(float(np.real(V[:, j]) @ v1) /
                  (np.linalg.norm(np.real(V[:, j])) * np.linalg.norm(v1) + 1e-30))
              for j in order]
    tau_slow = taus[0]
    soft_count = int(np.sum(-1.0 / re[stable] > tau_slow / 10.0))
    return dict(taus=taus.tolist(), aligns=aligns,
                slow_align_env_pc1=aligns[0], soft_mode_count=soft_count)


def env_pca(net: dict, cfg: Config, rng, n_env=1500, n_steps=6000, dt=4.0):
    """Fig-4 PCA basis from cross-environment ODE steady states."""
    s_env, eps = sample_stress(n_env, cfg, rng)
    Xe, mue = A.steady_over_envs(net, s_env, cfg, dt=dt, n_steps=n_steps)
    pca = A.pca_fit(Xe, n_comp=10)
    return pca, Xe, mue, s_env, eps


def mutation_cloud(net: dict, cfg: Config, rng, n_mut=800, n_steps=6000, dt=4.0):
    """Fig 6(a): ODE steady states of 0.5%-mutated networks under original env."""
    parent = Network(net["subs"], net["prods"], net["cats"])
    ms = np.zeros((n_mut, cfg.n_reactions), np.int32)
    mp = np.zeros_like(ms); mc = np.zeros_like(ms)
    for i in range(n_mut):
        mnet = mutate(parent, cfg.n_mut_fig6a, cfg, rng)
        ms[i], mp[i], mc[i] = mnet.subs, mnet.prods, mnet.cats
    x0 = np.broadcast_to(net["x"], (n_mut, cfg.k)).copy()
    Xmut, _ = A.concentrations_of_batch(ms, mp, mc, x0, original_s(cfg), cfg,
                                        dt=dt, steps=n_steps)
    return Xmut


def noise_cloud_pdmp(net: dict, cfg: Config, N_max, n_cells=400, dt=4.0,
                     chunk=100, target_records=2000, key_seed=0,
                     window_cap_cycles=40):
    """Fig 6(b): mother composition recorded at each division under the PDMP engine.

    The window is sized from the network's own growth rate so ~window_cap_cycles
    divisions can occur; recording stops once target_records are collected.
    """
    k, m = cfg.k, cfg.m
    subs = jnp.broadcast_to(jnp.asarray(net["subs"])[None], (n_cells, cfg.n_reactions)).astype(jnp.int32)
    prods = jnp.broadcast_to(jnp.asarray(net["prods"])[None], (n_cells, cfg.n_reactions)).astype(jnp.int32)
    cats = jnp.broadcast_to(jnp.asarray(net["cats"])[None], (n_cells, cfg.n_reactions)).astype(jnp.int32)
    s = jnp.broadcast_to(jnp.full((m,), 1.0 / m, jnp.float64), (n_cells, m))
    x0 = jnp.asarray(np.broadcast_to(net["x"], (n_cells, k)).astype(np.float64))
    mu = max(net["mu"], 1e-8)
    cycle_steps = int(np.ceil(LN2 / (mu * dt)))
    window_steps = int(min(window_cap_cycles, max(2, target_records // n_cells + 2))
                       * cycle_steps)
    res = growth_fitness(subs, prods, cats, x0, s, cfg, N_max, window_steps, dt,
                         chunk, jax.random.PRNGKey(key_seed),
                         record_divisions=True, max_records=target_records,
                         prekick=True)
    recs = np.array(res["records"]) if res["records"] else np.zeros((0, k))
    X = np.log(np.maximum(recs, cfg.x_floor))
    return X, dict(n_records=len(recs), cycle_steps=cycle_steps,
                   window_steps=window_steps, div=res["div"])


def env_cloud_stochastic(net: dict, cfg: Config, s_np, N_max, dt=4.0, chunk=150,
                         n_div_avg=30, key_seed=0):
    """Paper-faithful Fig-4 measurement: per-environment stochastic division-average.

    One cell per environment row of s_np; grow under the PDMP with binomial division
    noise, average the composition over ~n_div_avg divisions (after steady growth),
    and return log(mean composition) per environment. Finite-N division noise leaves
    a residual off-dominant-mode variance, so env-PC1 EVR falls below the perfectly
    1-D (100%) value of the deterministic fixed point -- the paper reports 74%.
    """
    B = s_np.shape[0]
    k, m, D = cfg.k, cfg.m, cfg.D
    subs = jnp.broadcast_to(jnp.asarray(net["subs"])[None], (B, cfg.n_reactions)).astype(jnp.int32)
    prods = jnp.broadcast_to(jnp.asarray(net["prods"])[None], (B, cfg.n_reactions)).astype(jnp.int32)
    cats = jnp.broadcast_to(jnp.asarray(net["cats"])[None], (B, cfg.n_reactions)).astype(jnp.int32)
    s = jnp.asarray(s_np, jnp.float64)
    x = jnp.asarray(np.broadcast_to(net["x"], (B, k)).astype(np.float64))
    key = jax.random.PRNGKey(key_seed)
    key, kpk = jax.random.split(key)
    x = binomial_split(x, float(N_max), kpk)          # start freshly divided
    logN = jnp.zeros((B,), x.dtype)
    csum = np.zeros((B, k)); ccnt = np.zeros(B, dtype=np.int64)
    burn = np.zeros(B, dtype=np.int64)
    steps = 0
    max_steps = 60000
    while ccnt.min() < n_div_avg and steps < max_steps:
        key, kc = jax.random.split(key)
        x, logN = grow_chunk(x, logN, subs, prods, cats, m, D, s, chunk, dt)
        steps += chunk
        mask = np.asarray(logN) >= LN2
        if mask.any():
            idx = np.where(mask)[0]; jidx = jnp.asarray(idx)
            comp = np.asarray(x[jidx])
            key, kd = jax.random.split(key)
            xd = binomial_split(x[jidx], float(N_max), kd)
            for r, ci in enumerate(idx):
                if burn[ci] >= 1:                      # discard first division (transient)
                    csum[ci] += comp[r]; ccnt[ci] += 1
                burn[ci] += 1
            x = x.at[jidx].set(xd); logN = logN.at[jidx].add(-LN2)
    ok = ccnt > 0
    xbar = np.where(ok[:, None], csum / np.maximum(ccnt[:, None], 1), np.asarray(x))
    return np.log(np.maximum(xbar, cfg.x_floor)), dict(min_div=int(ccnt.min()), steps=steps)


def analyze(net: dict, cfg: Config, rng, N_max, label="net", n_env=1500,
            n_mut=800, n_cells_noise=400, target_records=2000, dt=4.0,
            n_steps=6000, skip_noise=False, with_spectrum=True):
    """Full Fig 4/5/6 analysis for one network. Returns scores + congruence metrics."""
    net = dict(net, x=np.asarray(net["x"], np.float64))   # warm-start must match f64 dynamics
    pca, Xe, mue, s_env, eps = env_pca(net, cfg, rng, n_env=n_env, n_steps=n_steps, dt=dt)
    v1 = pca.components[:, 0]
    scores_e = pca.project(Xe)

    Xmut = mutation_cloud(net, cfg, rng, n_mut=n_mut, n_steps=n_steps, dt=dt)
    scores_mut = pca.project(Xmut)

    if skip_noise:
        Xnoise = np.zeros((0, cfg.k)); ninfo = dict(n_records=0, window_steps=0, div=np.zeros(1))
    else:
        Xnoise, ninfo = noise_cloud_pdmp(net, cfg, N_max, n_cells=n_cells_noise, dt=dt,
                                         target_records=target_records)
    scores_noise = pca.project(Xnoise) if Xnoise.shape[0] else np.zeros((1, pca.components.shape[1]))

    metrics = dict(
        label=label,
        env_evr=pca.evr[:5].tolist(),
        env_frac_pc1=float(pca.evr[0]),
        mutation=congruence(Xmut, v1),
        noise=congruence(Xnoise, v1) if Xnoise.shape[0] > 2 else None,
        noise_info=dict(n_records=ninfo["n_records"], window_steps=ninfo["window_steps"],
                        div_mean=float(np.mean(ninfo["div"]))),
    )
    if with_spectrum:
        metrics["spectrum"] = relaxation_spectrum(net, cfg, v1)
    return dict(pca=pca, scores_e=scores_e, scores_mut=scores_mut,
                scores_noise=scores_noise, mue=mue, Xe=Xe, Xmut=Xmut,
                Xnoise=Xnoise, v1=v1, metrics=metrics)
