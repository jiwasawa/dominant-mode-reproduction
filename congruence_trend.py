"""Congruence-emergence trend across a run's snapshots.

For each ``gen{g}.npz`` in a run directory, measure: growth rate mu, the env-PC1
explained-variance ratio, the fraction of the mutation cloud that lies on env-PC1
(the Fig-6a congruence), and the alignment of the slowest relaxation mode with
env-PC1. Together these reveal the sharp transition at which the dominant mode
becomes the slowest relaxation mode and mutation/noise changes collapse onto it.
"""
import argparse
import glob
import os
import re

import numpy as np

from config import Config
import analysis as A
import stochastic_analysis as SA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--outdir", default="figures_stoch")
    ap.add_argument("--n_env", type=int, default=800)
    ap.add_argument("--n_mut", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    cfg = Config()
    os.makedirs(args.outdir, exist_ok=True)

    snaps = sorted(glob.glob(os.path.join(args.rundir, "gen*.npz")))
    rows = []
    for p in snaps:
        g = int(re.search(r"gen(\d+)", os.path.basename(p)).group(1))
        net = A.load_snapshot(p, "best")
        if not np.isfinite(net["mu"]):
            # gen000 stochastic seed has NaN mu; skip metric row but keep gen
            net["mu"] = 0.0
        rng = np.random.default_rng(args.seed)
        r = SA.analyze(net, cfg, rng, N_max=cfg.N_max, label=f"gen{g}",
                       n_env=args.n_env, n_mut=args.n_mut, skip_noise=True)
        m = r["metrics"]; sp = m["spectrum"]
        rows.append((g, net["mu"], m["env_frac_pc1"],
                     m["mutation"]["frac_on_env_pc1"], sp["slow_align_env_pc1"]))
        print(f"gen{g:3d}: mu={net['mu']:.2e} envPC1={m['env_frac_pc1']*100:5.1f}% "
              f"mut_on_pc1={m['mutation']['frac_on_env_pc1']*100:5.1f}% "
              f"slow_align={sp['slow_align_env_pc1']:.3f}", flush=True)
    rows = np.array(rows)
    out = os.path.join(args.outdir, "congruence_trend.npz")
    np.savez(out, gen=rows[:, 0], mu=rows[:, 1], env_pc1=rows[:, 2],
             mut_on_pc1=rows[:, 3], slow_align=rows[:, 4])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rows[:, 0], rows[:, 2] * 100, "o-", label="env-PC1 EVR (%)", color="steelblue")
    ax.plot(rows[:, 0], rows[:, 3] * 100, "s-", label="mutation variance on env-PC1 (%)",
            color="crimson")
    ax.plot(rows[:, 0], rows[:, 4] * 100, "^-", label="|cos(slowest mode, env-PC1)| (%)",
            color="seagreen")
    ax.set_xlabel("generation"); ax.set_ylabel("percent")
    ax.set_title("Emergence of Fig-6 congruence at the dominant-mode transition")
    ax.legend(loc="center right", fontsize=8); ax.set_ylim(-3, 105)
    ax2 = ax.twinx()
    ax2.plot(rows[:, 0], rows[:, 1], "k:", alpha=0.5, label="growth rate $\\mu$")
    ax2.set_ylabel("growth rate $\\mu$"); ax2.set_yscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "congruence_trend.png"), dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
