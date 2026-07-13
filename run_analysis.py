"""Entrypoint for Figs 4/5/6 from an evolved network checkpoint.

Steps:
  1. Fig 4 PCA space from the evolved network across many environments (E, eps).
  2. Fig 4(b) random-network comparison; Fig 5 (mu vs PC1).
  3. Fig 6(a): mutants of the evolved net (0.5% reactions) projected onto Fig-4 axes.
  4. Fig 6(b): stochastic reaction-noise samples projected onto the same axes.
  5. Cross-checks: stochastic mean vs ODE x*; noise-PC1 vs env-PC1 angle.
"""
import argparse
import os

import numpy as np

from config import Config
from network import Network, mutate
from environment import sample_stress, original_s
from ode_engine import stack_networks
import analysis as A
import plotting as P
from kmc_engine import run_stochastic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evolved", required=True, help="final-gen npz")
    ap.add_argument("--random", required=True, help="gen000 npz")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--n_env", type=int, default=1500)
    ap.add_argument("--n_mut", type=int, default=1000)     # Fig 6(a) mutant count
    ap.add_argument("--n_cells_kmc", type=int, default=250)
    ap.add_argument("--N_max", type=int, default=100_000)
    ap.add_argument("--kmc_dt", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--skip_kmc", action="store_true",
                    help="skip Fig 6(b) stochastic noise (slow); Fig 4/5/6a only")
    args = ap.parse_args()

    cfg = Config()
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    s0 = original_s(cfg)

    evolved = A.load_snapshot(args.evolved, "best")
    random_net = A.load_snapshot(args.random, "best")
    print(f"evolved mu={evolved['mu']:.4e}  random mu={random_net['mu']:.4e}",
          flush=True)

    # ---- 1. Fig 4 PCA (evolved) ----
    s_env, eps = sample_stress(args.n_env, cfg, rng)
    Xe, mue = A.steady_over_envs(evolved, s_env, cfg)
    pca = A.pca_fit(Xe, n_comp=10)
    scores_e = pca.project(Xe)
    print(f"[Fig4a] evolved EVR top5 = "
          f"{np.array2string(pca.evr[:5], precision=3)}", flush=True)

    # ---- 2. Fig 4(b) random + Fig 5 ----
    Xr, mur = A.steady_over_envs(random_net, s_env, cfg)
    pca_r = A.pca_fit(Xr, n_comp=10)
    scores_r = pca_r.project(Xr)
    print(f"[Fig4b] random  EVR top5 = "
          f"{np.array2string(pca_r.evr[:5], precision=3)}", flush=True)

    P.plot_fig4(scores_e, scores_r, pca.evr, os.path.join(args.outdir, "fig4.png"))
    P.plot_fig5(scores_e[:, 0], mue, os.path.join(args.outdir, "fig5.png"))

    # ---- 3. Fig 6(a): mutants of evolved net under original env ----
    parent = Network(evolved["subs"], evolved["prods"], evolved["cats"])
    mut_subs = np.zeros((args.n_mut, cfg.n_reactions), np.int32)
    mut_prods = np.zeros_like(mut_subs); mut_cats = np.zeros_like(mut_subs)
    for i in range(args.n_mut):
        mu_net = mutate(parent, cfg.n_mut_fig6a, cfg, rng)
        mut_subs[i] = mu_net.subs; mut_prods[i] = mu_net.prods
        mut_cats[i] = mu_net.cats
    x0 = np.broadcast_to(evolved["x"], (args.n_mut, cfg.k)).copy()
    Xmut, _ = A.concentrations_of_batch(mut_subs, mut_prods, mut_cats, x0, s0, cfg)
    scores_mut = pca.project(Xmut)
    print(f"[Fig6a] {args.n_mut} mutants projected", flush=True)

    # ---- 4. Fig 6(b): stochastic reaction noise ----
    scores_noise = np.zeros((1, pca.components.shape[1]))
    if not args.skip_kmc:
        out = run_stochastic(evolved, s0, cfg, N_max=args.N_max,
                             n_cells=args.n_cells_kmc, dt=args.kmc_dt, chunk=100,
                             target_records=2000, burn_divisions=1, seed=args.seed)
        Xnoise = out["X"]
        scores_noise = pca.project(Xnoise)
        print(f"[Fig6b] {out['n_records']} division records "
              f"(steps={out['steps']}, N_max={args.N_max})", flush=True)
        x_ode = np.log(np.maximum(evolved["x"], cfg.x_floor))
        x_stoch_mean = Xnoise.mean(axis=0)
        cos = np.dot(x_ode - x_ode.mean(), x_stoch_mean - x_stoch_mean.mean()) / (
            np.linalg.norm(x_ode - x_ode.mean()) *
            np.linalg.norm(x_stoch_mean - x_stoch_mean.mean()) + 1e-30)
        pca_noise = A.pca_fit(Xnoise, n_comp=3)
        ang = A.subspace_angle_deg(pca, pca_noise, n=1)
        print(f"[check] noise-PC1 EVR={pca_noise.evr[0]:.3f}  "
              f"stochastic-mean vs ODE logx cosine={cos:.4f}  "
              f"angle(env-PC1,noise-PC1)={ang[0]:.1f}deg", flush=True)
        P.plot_fig6(scores_mut, scores_noise, scores_e,
                    os.path.join(args.outdir, "fig6.png"))

    # Fig 6(a)-only figure (always).
    P.plot_fig6a(scores_mut, scores_e, os.path.join(args.outdir, "fig6a.png"))

    np.savez(os.path.join(args.outdir, "scores.npz"),
             scores_e=scores_e, scores_r=scores_r, scores_mut=scores_mut,
             scores_noise=scores_noise, evr_e=pca.evr, evr_r=pca_r.evr,
             mue=mue, mur=mur, pc1_mu=scores_e[:, 0])
    print("saved scores + figures to", args.outdir, flush=True)


if __name__ == "__main__":
    main()
