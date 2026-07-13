"""Relaxation-time spectrum of the phenotype dynamics (paper Fig 7/8 mechanism).

At the fixed point x*, the Jacobian J of the ODE governs relaxation. Its slowest
mode (smallest |Re lambda|, i.e. the largest eigenvalue of L = J^-1) is the
"major axis" w0 the paper predicts to dominate. This script checks, per
checkpoint: (i) the relaxation-time spectrum (is one mode much slower?), and
(ii) whether the slow mode aligns with the environmental dominant mode (env-PC1).
Because noise fluctuation variance along a mode ~ its relaxation time, alignment
here explains why reaction noise concentrates on the dominant mode (Fig 6(b)).
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

from config import Config
from environment import sample_stress, original_s
import analysis as A

jax.config.update("jax_enable_x64", True)
cfg = Config()
s0 = original_s(cfg)


def single_rhs(x, subs, prods, cats, s, m):
    D = 0.001
    flux = x[subs] * x[cats]
    react = jnp.zeros_like(x).at[prods].add(flux).at[subs].add(-flux)
    imp = D * s * x[m:2 * m]
    mu = imp.sum()
    transport = jnp.zeros_like(x).at[:m].add(imp)
    return react + transport - mu * x


for path in sys.argv[1:]:
    net = A.load_snapshot(path, "best")
    xstar = jnp.asarray(net["x"])
    subs = jnp.asarray(net["subs"]); prods = jnp.asarray(net["prods"])
    cats = jnp.asarray(net["cats"]); s = jnp.asarray(s0)
    Jx = np.asarray(jax.jacfwd(single_rhs)(xstar, subs, prods, cats, s, cfg.m))
    x = np.asarray(xstar)
    # Transform to LOG-concentration space (matches env-PC1): J_log = diag(1/x) Jx diag(x).
    Jlog = (Jx * x[None, :]) / x[:, None]

    w, V = np.linalg.eig(Jlog)                    # right eigenvectors (log-space dX)
    re = w.real
    order = np.argsort(-re)                       # least-negative (slowest) first
    slow = order[:6]
    taus = -1.0 / re[slow]

    # environmental dominant mode (log space)
    rng = np.random.default_rng(0)
    s_env, _ = sample_stress(300, cfg, rng)
    Xe, _ = A.steady_over_envs(net, s_env, cfg)
    epca = A.pca_fit(Xe, n_comp=3)
    pc1 = epca.components[:, 0]
    # alignment of env-PC1 with each of the slowest modes
    aligns = []
    for j in slow:
        v = np.real(V[:, j])
        aligns.append(abs(np.dot(v, pc1) / (np.linalg.norm(v) * np.linalg.norm(pc1))))

    print(f"{path.split('/')[-1]}: mu={net['mu']:.2e}  envPC1_EVR={epca.evr[0]:.3f}",
          flush=True)
    print(f"  slowest relaxation times tau[1..6] = "
          f"{np.array2string(taus, precision=1)}", flush=True)
    print(f"  |cos(mode_i, env-PC1)| for slow modes 1..6 = "
          f"{np.array2string(np.array(aligns), precision=3)}", flush=True)
