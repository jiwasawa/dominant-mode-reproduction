"""Recompute the reaction-noise growth-correlation with a cluster (by-cell) bootstrap.

The first sweep bootstrapped the noise cloud's individual divisions as if independent
(pseudoreplication -> spuriously narrow CIs; review finding KMC-002). This re-runs only
the noise cloud with the SAME seed (so the simulated data is identical) but now records
each division's source cell, then patches the noise fields of each metrics.json /
clouds.npz in place with a cluster bootstrap over cells. Environmental and mutation
results are seed-deterministic and unchanged, so they are reused from the saved clouds
rather than re-simulated (which is the expensive part).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from config import Config
import analysis as A                     # noqa: F401  (jax x64)
from environment import original_s
import kmc_assay as K
import kmc_report as R
from run_kmc_assay import build_conditions, ode_rung


def patch_one(d, args):
    N_max = int(os.path.basename(d)[1:])          # "N100000" -> 100000
    cfg = Config(N_max=N_max)
    net = A.load_snapshot(args.net, "best")
    net = dict(net, x=np.asarray(net["x"], np.float64))
    mu_ref = float(net["mu"])
    c = dict(np.load(os.path.join(d, "clouds.npz")))
    m = json.load(open(os.path.join(d, "metrics.json")))

    # Re-run the noise cloud (identical seed -> identical draws) recording cell ids.
    nlog, ng, ncells, _ = K.noise_cloud_kmc(
        net, original_s(cfg), cfg, N_max, n_cells=args.n_noise,
        target_div=args.noise_target_div, dt=args.dt, chunk=args.chunk,
        mu_ref=mu_ref, seed=args.seed + 1)

    # KMC basis from the saved env cloud (identical to the original run).
    basis, _ = R.build_basis(c["env_log"], c["env_growth"])
    nsc = basis.project(nlog)
    cc = R.boot_corr(nsc[:, 0], ng, args.n_boot, args.seed, groups=ncells)
    m["kmc_basis"]["noise"] = R.corr_dict(cc)
    m["curve_residual_noise"] = vars(R.curve_residual(c["env_scores"], c["env_growth"], nsc, ng))
    m["n_noise"] = int(nlog.shape[0])

    # ODE-basis noise diagnostic: rebuild the ODE basis deterministically (same seed).
    if m.get("ode_basis_kmc_dyn", {}).get("noise") is not None:
        rng = np.random.default_rng(args.seed)
        cond = build_conditions(net, cfg, rng, args.n_env, args.n_mut, args.mut_frac)
        odr = ode_rung(net, cfg, cond)
        env_keep = c["n_div_post"][:args.n_env] >= args.min_div_keep
        ode_basis, _ = R.build_basis(odr["env_log"][env_keep], odr["env_growth"][env_keep])
        nsc_o = ode_basis.project(nlog)
        cc_o = R.boot_corr(nsc_o[:, 0], ng, args.n_boot, args.seed, groups=ncells)
        m["ode_basis_kmc_dyn"]["noise"] = R.corr_dict(cc_o)

    c.update(noise_log=nlog, noise_growth=ng, noise_scores=nsc, noise_cells=ncells)
    np.savez(os.path.join(d, "clouds.npz"), **c)
    json.dump(m, open(os.path.join(d, "metrics.json"), "w"), indent=2, default=float)
    print(f"{os.path.basename(d)}: noise corr {cc.pearson:+.3f} "
          f"CI[{cc.pearson_ci[0]:+.2f},{cc.pearson_ci[1]:+.2f}] "
          f"cells={len(np.unique(ncells))} records={nlog.shape[0]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="one N* metrics dir to patch")
    ap.add_argument("--net", default="runs/ode_evo/gen100.npz")
    ap.add_argument("--n_env", type=int, default=120)
    ap.add_argument("--n_mut", type=int, default=150)
    ap.add_argument("--mut_frac", type=float, default=0.005)
    ap.add_argument("--min_div_keep", type=int, default=4)
    ap.add_argument("--n_noise", type=int, default=160)
    ap.add_argument("--noise_target_div", type=int, default=12)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    patch_one(args.dir, args)


if __name__ == "__main__":
    main()
