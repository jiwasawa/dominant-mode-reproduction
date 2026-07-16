"""Exact-KMC fixed-network Fig-6 assay driver (issue #3), one ``N_max`` per run.

Runs, for a single evolved network at a single division threshold ``N_max``:

  1. **KMC dynamics** (exact discrete-molecule, per-condition division-averaging)
     for the environmental and mutation clouds, plus a wild-type reaction-noise
     cloud -- the paper-faithful measurement.
  2. **ODE fixed-point dynamics** on the *same* environments and *same* mutant
     networks -- the large-N deterministic proxy (the PR #2 rung of the ladder),
     recomputed here so the comparison is on identical genotypes/conditions.

It then builds the Fig-4 PCA basis two ways (from the KMC env division-averages
and from the ODE env fixed points), projects each cloud onto each basis, and
reports ``corr(PC1, growth)`` with bootstrap CIs plus the curve-residual overlap
test. The discriminator (issue #3):

  * KMC basis fixes the split, ODE basis does not  -> basis/measurement artifact
  * both bases show the split                       -> dynamics/protocol, not basis
  * both bases overlap                              -> the ODE *assay* was the cause

Run one process per ``N_max`` (they are independent) to spread a sweep across GPUs.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from config import Config
import analysis as A                     # noqa: F401  (sets jax x64 on import)
from environment import sample_stress, original_s
from network import Network, mutate
import kmc_assay as K
import kmc_report as R
import plotting as P


def _tile(a, B):
    return np.broadcast_to(a, (B, a.shape[0])).copy()


def build_conditions(net, cfg, rng, n_env, n_mut, mut_frac):
    """Assemble the combined env+mut batch (rows 0..n_env-1 env, then mutants)."""
    s_env, eps = sample_stress(n_env, cfg, rng)
    n_mut_react = max(1, round(mut_frac * cfg.n_reactions))
    parent = Network(net["subs"], net["prods"], net["cats"])
    ms = np.zeros((n_mut, cfg.n_reactions), np.int32)
    mp = np.zeros_like(ms); mc = np.zeros_like(ms)
    for i in range(n_mut):
        mnet = mutate(parent, n_mut_react, cfg, rng)
        ms[i], mp[i], mc[i] = mnet.subs, mnet.prods, mnet.cats
    s0 = original_s(cfg)
    subs = np.concatenate([_tile(net["subs"], n_env), ms])
    prods = np.concatenate([_tile(net["prods"], n_env), mp])
    cats = np.concatenate([_tile(net["cats"], n_env), mc])
    s = np.concatenate([s_env, _tile(s0, n_mut)]).astype(np.float32)
    x0 = _tile(net["x"], n_env + n_mut)
    return dict(subs=subs, prods=prods, cats=cats, s=s, x0=x0,
                n_env=n_env, n_mut=n_mut, s_env=s_env, eps=eps,
                mut_nets=(ms, mp, mc), n_mut_react=n_mut_react)


def ode_rung(net, cfg, cond, n_steps=6000, dt=4.0):
    """ODE fixed-point env and mutant clouds on the same conditions (PR #2 proxy)."""
    Xe, mue = A.steady_over_envs(net, cond["s_env"], cfg, dt=dt, n_steps=n_steps)
    ms, mp, mc = cond["mut_nets"]
    x0 = _tile(net["x"], cond["n_mut"])
    Xmut, mumut = A.concentrations_of_batch(ms, mp, mc, x0, original_s(cfg), cfg,
                                            dt=dt, steps=n_steps)
    return dict(env_log=Xe, env_growth=mue, mut_log=Xmut, mut_growth=mumut)


def signs_on_basis(basis, clouds, n_boot, seed, group_map=None):
    """corr(PC1, growth) for each cloud projected on ``basis`` (already oriented).

    ``group_map`` optionally maps a cloud name to per-sample cluster labels, so
    that cloud's correlation is cluster-bootstrapped (used for the reaction-noise
    cloud, whose records are correlated repeated divisions of a few cells).
    """
    group_map = group_map or {}
    out = {}
    for name, (logc, growth) in clouds.items():
        if logc.shape[0] < 3:
            out[name] = None
            continue
        sc = basis.project(logc)
        c = R.boot_corr(sc[:, 0], growth, n_boot, seed, groups=group_map.get(name))
        out[name] = dict(corr=R.corr_dict(c), scores=sc, growth=growth)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="runs/ode_evo/gen100.npz")
    ap.add_argument("--N_max", type=int, default=100_000)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--n_env", type=int, default=120)
    ap.add_argument("--n_mut", type=int, default=200)
    ap.add_argument("--mut_frac", type=float, default=0.005,
                    help="fraction of reactions mutated (default 0.5%, the production "
                         "regime; a strong, sign-stable mutation displacement)")
    ap.add_argument("--target_div", type=int, default=25)
    ap.add_argument("--burn_div", type=int, default=5)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--n_noise", type=int, default=200)
    ap.add_argument("--noise_target_div", type=int, default=20)
    ap.add_argument("--min_div_keep", type=int, default=6,
                    help="drop conditions with fewer post-burn divisions from the stats")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_cycle_slack", type=float, default=2.5)
    ap.add_argument("--skip_ode", action="store_true")
    ap.add_argument("--skip_noise", action="store_true")
    args = ap.parse_args()

    cfg = Config(N_max=args.N_max)
    outdir = args.outdir or f"figures/kmc_fig6/N{args.N_max}"
    os.makedirs(outdir, exist_ok=True)
    net = A.load_snapshot(args.net, "best")
    net = dict(net, x=np.asarray(net["x"], np.float64))
    mu_ref = float(net["mu"])
    rng = np.random.default_rng(args.seed)
    print(f"[assay] net={args.net} mu={mu_ref:.3e} N_max={args.N_max} "
          f"n_env={args.n_env} n_mut={args.n_mut} mut_frac={args.mut_frac} "
          f"target_div={args.target_div}", flush=True)

    cond = build_conditions(net, cfg, rng, args.n_env, args.n_mut, args.mut_frac)

    # ---- KMC dynamics: env + mutant division-averages ----
    res = K.run_condition_assay(
        cond["subs"], cond["prods"], cond["cats"], cond["s"], cond["x0"], cfg,
        args.N_max, target_div=args.target_div, burn_div=args.burn_div, dt=args.dt,
        chunk=args.chunk, mu_ref=mu_ref, max_cycle_slack=args.max_cycle_slack,
        seed=args.seed, progress=True)
    ne = args.n_env
    keep = res.n_div_post >= args.min_div_keep
    env_keep = keep[:ne]; mut_keep = keep[ne:]
    kmc_env_log = res.log_comp()[:ne][env_keep]
    kmc_env_g = res.growth[:ne][env_keep]
    kmc_mut_log = res.log_comp()[ne:][mut_keep]
    kmc_mut_g = res.growth[ne:][mut_keep]
    print(f"[assay] KMC done steps={res.steps} env kept {env_keep.sum()}/{ne} "
          f"mut kept {mut_keep.sum()}/{args.n_mut}", flush=True)

    # ---- KMC noise cloud (WT replicates, per-division samples) ----
    if args.skip_noise:
        kmc_noise_log = np.zeros((0, cfg.k)); kmc_noise_g = np.zeros(0)
        kmc_noise_cells = np.zeros(0, int); ninfo = {}
    else:
        kmc_noise_log, kmc_noise_g, kmc_noise_cells, ninfo = K.noise_cloud_kmc(
            net, original_s(cfg), cfg, args.N_max, n_cells=args.n_noise,
            target_div=args.noise_target_div, dt=args.dt, chunk=args.chunk,
            mu_ref=mu_ref, seed=args.seed + 1)
        print(f"[assay] KMC noise records={ninfo.get('n_records', 0)}", flush=True)

    # ---- KMC basis (paper-faithful) ----
    kmc_basis, kmc_sign = R.build_basis(kmc_env_log, kmc_env_g)
    if kmc_env_log.shape[0] < 3 or kmc_mut_log.shape[0] < 3:
        raise SystemExit(f"[assay] too few kept conditions (env={kmc_env_log.shape[0]}, "
                         f"mut={kmc_mut_log.shape[0]}); lower --min_div_keep, raise "
                         f"--max_cycle_slack, or widen sampling.")
    kmc_clouds = {"env": (kmc_env_log, kmc_env_g), "mutation": (kmc_mut_log, kmc_mut_g),
                  "noise": (kmc_noise_log, kmc_noise_g)}
    # Cluster-bootstrap the noise cloud over its source cells (correlated repeated divisions).
    kmc_on_kmc = signs_on_basis(kmc_basis, kmc_clouds, args.n_boot, args.seed,
                                group_map={"noise": kmc_noise_cells})

    # ---- ODE rung on the same conditions ----
    ode_on_ode = {}; ode_basis = None
    if not args.skip_ode:
        odr = ode_rung(net, cfg, cond)
        ode_env_log = odr["env_log"][env_keep] if odr["env_log"].shape[0] == ne else odr["env_log"]
        ode_env_g = (odr["env_growth"][env_keep] if odr["env_growth"].shape[0] == ne
                     else odr["env_growth"])
        ode_mut_log = odr["mut_log"][mut_keep] if odr["mut_log"].shape[0] == args.n_mut else odr["mut_log"]
        ode_mut_g = odr["mut_growth"][mut_keep] if odr["mut_growth"].shape[0] == args.n_mut else odr["mut_growth"]
        ode_basis, _ = R.build_basis(ode_env_log, ode_env_g)
        ode_clouds = {"env": (ode_env_log, ode_env_g), "mutation": (ode_mut_log, ode_mut_g)}
        ode_on_ode = signs_on_basis(ode_basis, ode_clouds, args.n_boot, args.seed)
        # KMC clouds on the ODE basis: basis-artifact discriminator
        kmc_on_ode = signs_on_basis(ode_basis, kmc_clouds, args.n_boot, args.seed,
                                    group_map={"noise": kmc_noise_cells})
    else:
        kmc_on_ode = {}

    # ---- zero-count robustness: independent pooled-count estimator at p in {0.1,0.5,1.0} ----
    # The primary measurement applies a Jeffreys(0.5) pseudocount per division and averages
    # those compositions. This cross-check instead pools the raw counts across a condition's
    # divisions and applies one pseudocount p -- a *different* zero-count estimator. Its sign
    # agreeing with the primary's (env +, mutation -) across p is convergent evidence that the
    # sign is not an artifact of the zero-count policy, not a variation of the primary estimator.
    pseudo_rob = {}
    env_pc = res.pooled_counts[:ne][env_keep]; env_pt = res.pooled_total[:ne][env_keep]
    mut_pc = res.pooled_counts[ne:][mut_keep]; mut_pt = res.pooled_total[ne:][mut_keep]
    for p in (0.1, 0.5, 1.0):
        env_lp = np.log((env_pc + p) / (env_pt[:, None] + p * cfg.k))
        mut_lp = np.log((mut_pc + p) / (mut_pt[:, None] + p * cfg.k))
        bpca, _ = R.build_basis(env_lp, kmc_env_g)
        es = bpca.project(env_lp)[:, 0]; msc = bpca.project(mut_lp)[:, 0]
        er = R.boot_corr(es, kmc_env_g, 200, args.seed).pearson
        mr = R.boot_corr(msc, kmc_mut_g, 200, args.seed).pearson if mut_lp.shape[0] > 2 else float("nan")
        pseudo_rob[str(p)] = dict(env=float(er), mutation=float(mr))
    env_signs = [v["env"] for v in pseudo_rob.values()]
    mut_signs = [v["mutation"] for v in pseudo_rob.values() if np.isfinite(v["mutation"])]
    pseudo_stable = (min(env_signs) > 0) and (len(set(np.sign(mut_signs))) <= 1)

    # ---- curve-residual overlap test (KMC dynamics, KMC basis) ----
    env_sc = kmc_on_kmc["env"]["scores"]
    cr_mut = R.curve_residual(env_sc, kmc_env_g,
                              kmc_on_kmc["mutation"]["scores"], kmc_mut_g)
    cr_noise = (R.curve_residual(env_sc, kmc_env_g, kmc_on_kmc["noise"]["scores"],
                                 kmc_noise_g) if kmc_on_kmc.get("noise") else None)

    # ---- sign verdict ----
    def _c(d): return R.Corr(**d["corr"]) if d else R.Corr(float("nan"), (float("nan"),) * 2,
                                                           float("nan"), (float("nan"),) * 2, 0)
    verdict = R.sign_verdict(_c(kmc_on_kmc["env"]), _c(kmc_on_kmc["mutation"]),
                             _c(kmc_on_kmc.get("noise")))
    evr3 = kmc_basis.evr[:3].tolist()

    metrics = dict(
        net=args.net, mu=mu_ref, N_max=args.N_max, dt=args.dt,
        target_div=args.target_div, burn_div=args.burn_div, mut_frac=args.mut_frac,
        n_env_kept=int(env_keep.sum()), n_mut_kept=int(mut_keep.sum()),
        n_noise=int(kmc_noise_log.shape[0]),
        env_evr_top3=evr3,
        kmc_basis={k: (v["corr"] if v else None) for k, v in kmc_on_kmc.items()},
        ode_basis_ode_dyn={k: (v["corr"] if v else None) for k, v in ode_on_ode.items()},
        ode_basis_kmc_dyn={k: (v["corr"] if v else None) for k, v in kmc_on_ode.items()},
        curve_residual_mut=vars(cr_mut),
        curve_residual_noise=vars(cr_noise) if cr_noise else None,
        pseudocount_robustness=pseudo_rob, pseudocount_sign_stable=bool(pseudo_stable),
        sign_verdict=verdict,
        growth_ranges=dict(env=[float(kmc_env_g.min()), float(kmc_env_g.max())],
                           mut=[float(kmc_mut_g.min()), float(kmc_mut_g.max())] if kmc_mut_g.size else None),
    )
    with open(os.path.join(outdir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2, default=float)
    np.savez(os.path.join(outdir, "clouds.npz"),
             env_log=kmc_env_log, env_growth=kmc_env_g,
             mut_log=kmc_mut_log, mut_growth=kmc_mut_g,
             noise_log=kmc_noise_log, noise_growth=kmc_noise_g,
             env_scores=env_sc, mut_scores=kmc_on_kmc["mutation"]["scores"],
             noise_scores=kmc_on_kmc["noise"]["scores"] if kmc_on_kmc.get("noise") else np.zeros((0, 10)),
             noise_cells=kmc_noise_cells,
             env_pooled_counts=env_pc, env_pooled_total=env_pt,
             mut_pooled_counts=mut_pc, mut_pooled_total=mut_pt,
             n_div_post=res.n_div_post, evr=kmc_basis.evr)

    P.plot_kmc_growth_axis(
        env_sc[:, 0], kmc_env_g,
        kmc_on_kmc["mutation"]["scores"][:, 0], kmc_mut_g,
        (kmc_on_kmc["noise"]["scores"][:, 0], kmc_noise_g) if kmc_on_kmc.get("noise") else None,
        args.N_max, os.path.join(outdir, "growth_axis.png"))

    print(json.dumps(metrics, indent=2, default=float), flush=True)
    print(f"[assay] wrote {outdir}", flush=True)


if __name__ == "__main__":
    main()
