"""Fig 4/5/6 + congruence metrics for one or two networks.

Single network:   produces fig4/fig5/fig6 and prints congruence metrics.
Compare (control vs treatment): runs both through the identical analysis so the
only difference is the selection rule, and writes a side-by-side congruence table.
"""
import argparse
import json
import os

import numpy as np

from config import Config
import analysis as A          # noqa: F401  (sets jax x64 True on import)
import plotting as P
import stochastic_analysis as SA


def _fmt(m):
    mut, noi = m["mutation"], m["noise"]
    out = (f"  env  PC1 EVR      = {m['env_frac_pc1']*100:5.1f}%   "
           f"(EVR top3 = {', '.join(f'{v*100:.0f}%' for v in m['env_evr'][:3])})\n"
           f"  mutation  frac on env-PC1 = {mut['frac_on_env_pc1']*100:5.1f}%   "
           f"angle to env-PC1 = {mut['angle_to_env_pc1_deg']:5.1f} deg\n"
           + (f"  noise     frac on env-PC1 = {noi['frac_on_env_pc1']*100:5.1f}%   "
              f"angle to env-PC1 = {noi['angle_to_env_pc1_deg']:5.1f} deg   "
              f"(n_rec={m['noise_info']['n_records']})\n" if noi else
              "  noise     (skipped)\n"))
    if "spectrum" in m:
        sp = m["spectrum"]
        out += (f"  relax tau[1..4] = {', '.join(f'{t:.1e}' for t in sp['taus'][:4])}\n"
                f"  slowest-mode |cos env-PC1| = {sp['slow_align_env_pc1']:.3f}   "
                f"soft-mode count = {sp['soft_mode_count']}\n")
    return out


def analyze_one(path, cfg, args, label, outdir):
    net = A.load_snapshot(path, "best")
    rng = np.random.default_rng(args.seed)
    r = SA.analyze(net, cfg, rng, N_max=args.N_max, label=label,
                   n_env=args.n_env, n_mut=args.n_mut,
                   n_cells_noise=args.n_cells_noise,
                   target_records=args.target_records,
                   skip_noise=args.skip_noise)
    os.makedirs(outdir, exist_ok=True)
    if args.random:
        rnet = A.load_snapshot(args.random, "best")
        from environment import sample_stress
        s_env, _ = sample_stress(args.n_env, cfg, np.random.default_rng(args.seed))
        Xr, _ = A.steady_over_envs(rnet, s_env, cfg, n_steps=6000, dt=4.0)
        pca_r = A.pca_fit(Xr, 10)
        P.plot_fig4(r["scores_e"], pca_r.project(Xr), r["pca"].evr,
                    os.path.join(outdir, "fig4.png"))
    P.plot_fig5(r["scores_e"][:, 0], r["mue"], os.path.join(outdir, "fig5.png"))
    P.plot_fig6(r["scores_mut"], r["scores_noise"], r["scores_e"],
                os.path.join(outdir, "fig6.png"))
    P.plot_fig6a(r["scores_mut"], r["scores_e"], os.path.join(outdir, "fig6a.png"))
    np.savez(os.path.join(outdir, "scores.npz"),
             scores_e=r["scores_e"], scores_mut=r["scores_mut"],
             scores_noise=r["scores_noise"], evr=r["pca"].evr, mue=r["mue"])
    with open(os.path.join(outdir, "metrics.json"), "w") as fh:
        json.dump(r["metrics"], fh, indent=2)
    print(f"\n=== {label}  ({path}, mu={net['mu']:.4e}) ===", flush=True)
    print(_fmt(r["metrics"]), flush=True)
    return r["metrics"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", help="single network npz")
    ap.add_argument("--control", help="ODE-evolved control npz")
    ap.add_argument("--treatment", help="stochastically-evolved npz")
    ap.add_argument("--random", help="random (gen0) npz for the Fig 4(b) comparison")
    ap.add_argument("--outdir", default="figures_stoch")
    ap.add_argument("--n_env", type=int, default=1500)
    ap.add_argument("--n_mut", type=int, default=800)
    ap.add_argument("--n_cells_noise", type=int, default=400)
    ap.add_argument("--target_records", type=int, default=2000)
    ap.add_argument("--N_max", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--skip_noise", action="store_true",
                    help="skip the (slow) Fig 6b noise sim; do env/mutation/spectrum only")
    ap.add_argument("--stoch_env", action="store_true",
                    help="also report env-PC1 EVR measured the paper's way (stochastic "
                         "division-average) alongside the deterministic value")
    args = ap.parse_args()
    cfg = Config(N_max=args.N_max)

    if args.net:
        analyze_one(args.net, cfg, args, "network", args.outdir)
        if args.stoch_env:
            from environment import sample_stress
            net = A.load_snapshot(args.net, "best")
            net = dict(net, x=np.asarray(net["x"], np.float64))
            s_env, _ = sample_stress(250, cfg, np.random.default_rng(args.seed))
            Xs, info = SA.env_cloud_stochastic(net, cfg, s_env, args.N_max)
            evr = A.pca_fit(Xs, 5).evr
            print(f"[stoch env] N_max={args.N_max} min_div={info['min_div']}: "
                  f"env EVR top3 = {[round(v * 100, 1) for v in evr[:3]]}%", flush=True)
    if args.control and args.treatment:
        mc = analyze_one(args.control, cfg, args, "ODE-selection (control)",
                         os.path.join(args.outdir, "control"))
        mt = analyze_one(args.treatment, cfg, args, "stochastic-selection",
                         os.path.join(args.outdir, "treatment"))
        print("\n===== CONGRUENCE COMPARISON (fraction of cloud variance on env-PC1) =====")
        print(f"{'':22s}{'mutation':>18s}{'noise':>18s}")
        for m in (mc, mt):
            noi = m["noise"]["frac_on_env_pc1"] * 100 if m["noise"] else float("nan")
            print(f"{m['label']:22s}{m['mutation']['frac_on_env_pc1']*100:16.1f}%"
                  f"{noi:16.1f}%")


if __name__ == "__main__":
    main()
