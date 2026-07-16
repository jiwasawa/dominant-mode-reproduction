"""KMC time-step guardrail (issue #3): dt=1.0/chunk=50 vs dt=0.5/chunk=100.

Runs a small env+mut subset at the production step (dt=1.0) and a halved
reference step (dt=0.5, chunk doubled so the physical window and division-check
cadence match), on one network at one N_max. Accepts the production dt only if:

  * mean realized growth changes < 2% between the two dt,
  * corr(env-PC1_dt1, env-PC1_dt0.5) > 0.98 across shared conditions,
  * the env and mutation growth-sign correlations shift by < 0.05.

Because the two runs use the same seed and warm start, the environments and
mutant networks are identical, so PC1 coordinates are directly comparable.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from config import Config
import analysis as A                     # noqa: F401  (jax x64)
import kmc_assay as K
import kmc_report as R
from run_kmc_assay import build_conditions


def _run(net, cfg, cond, N_max, dt, chunk, target_div, burn_div, seed):
    res = K.run_condition_assay(
        cond["subs"], cond["prods"], cond["cats"], cond["s"], cond["x0"], cfg,
        N_max, target_div=target_div, burn_div=burn_div, dt=dt, chunk=chunk,
        mu_ref=float(net["mu"]), seed=seed)
    ne = cond["n_env"]
    return dict(env_log=res.log_comp()[:ne], env_g=res.growth[:ne],
                mut_log=res.log_comp()[ne:], mut_g=res.growth[ne:],
                n_div=res.n_div_post)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="runs/ode_evo/gen100.npz")
    ap.add_argument("--N_max", type=int, default=100_000)
    ap.add_argument("--n_env", type=int, default=20)
    ap.add_argument("--n_mut", type=int, default=50)
    ap.add_argument("--mut_frac", type=float, default=0.005,
                    help="match the production assay (0.5%) so the guardrail validates "
                         "the same mutation regime")
    ap.add_argument("--target_div", type=int, default=12)
    ap.add_argument("--burn_div", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = Config(N_max=args.N_max)
    net = A.load_snapshot(args.net, "best")
    net = dict(net, x=np.asarray(net["x"], np.float64))
    rng = np.random.default_rng(args.seed)
    cond = build_conditions(net, cfg, rng, args.n_env, args.n_mut, args.mut_frac)

    a = _run(net, cfg, cond, args.N_max, 1.0, 50, args.target_div, args.burn_div, args.seed)
    b = _run(net, cfg, cond, args.N_max, 0.5, 100, args.target_div, args.burn_div, args.seed)

    keep = (a["n_div"] >= args.target_div) & (b["n_div"] >= args.target_div)
    ne = args.n_env
    env_keep = keep[:ne]; mut_keep = keep[ne:]
    # Compare mean growth over the SAME kept (fully-completed) conditions in both runs,
    # so the guardrail reflects timestep accuracy, not partial-cycle estimates from
    # conditions that finished in one run but not the other.
    a_g = np.concatenate([a["env_g"], a["mut_g"]])[keep]
    b_g = np.concatenate([b["env_g"], b["mut_g"]])[keep]
    dgrowth = abs(a_g.mean() / b_g.mean() - 1.0)

    # shared basis (from dt=1 env) applied to both, compare env-PC1 coordinates
    basis, _ = R.build_basis(a["env_log"][env_keep], a["env_g"][env_keep])
    pc1_a = basis.project(a["env_log"][env_keep])[:, 0]
    pc1_b = basis.project(b["env_log"][env_keep])[:, 0]
    pc1_corr = float(np.corrcoef(pc1_a, pc1_b)[0, 1])

    env_r_a = R.boot_corr(pc1_a, a["env_g"][env_keep], 200, 0).pearson
    env_r_b = R.boot_corr(pc1_b, b["env_g"][env_keep], 200, 0).pearson
    mut_r_a = R.boot_corr(basis.project(a["mut_log"][mut_keep])[:, 0], a["mut_g"][mut_keep], 200, 0).pearson
    mut_r_b = R.boot_corr(basis.project(b["mut_log"][mut_keep])[:, 0], b["mut_g"][mut_keep], 200, 0).pearson

    out = dict(N_max=args.N_max, mean_growth_rel_change=float(dgrowth),
               pc1_corr_dt=pc1_corr, env_sign_shift=abs(env_r_a - env_r_b),
               mut_sign_shift=abs(mut_r_a - mut_r_b),
               env_r=[float(env_r_a), float(env_r_b)],
               mut_r=[float(mut_r_a), float(mut_r_b)],
               n_kept=int(keep.sum()))
    out["pass"] = bool(dgrowth < 0.02 and pc1_corr > 0.98 and
                       out["env_sign_shift"] < 0.05 and out["mut_sign_shift"] < 0.05)
    print(json.dumps(out, indent=2))
    return out["pass"]


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
