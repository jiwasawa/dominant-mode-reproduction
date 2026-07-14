"""Entrypoint: stochastic division-time selection from an ODE-evolved seed."""
import argparse
import os
import time

from config import Config
from stochastic_evolution import evolve_stochastic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_path", type=str, required=True,
                    help="ODE-evolved snapshot .npz to start from")
    ap.add_argument("--n_parents", type=int, default=300)
    ap.add_argument("--L", type=int, default=30)
    ap.add_argument("--n_gen", type=int, default=100)
    ap.add_argument("--N_max", type=int, default=100_000)
    ap.add_argument("--window_steps", type=int, default=4000)
    ap.add_argument("--dt", type=float, default=4.0)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--sub_batch", type=int, default=3000)
    ap.add_argument("--snapshot_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="runs/stoch")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = Config(seed=args.seed, N_max=args.N_max)
    os.makedirs(args.outdir, exist_ok=True)
    print(f"=== STOCHASTIC EVOLUTION: seed={args.seed_path} n={args.n_parents} "
          f"L={args.L} gens={args.n_gen} N_max={args.N_max} "
          f"window={args.window_steps} dt={args.dt} ===", flush=True)
    t0 = time.time()
    out = evolve_stochastic(
        cfg, seed_path=args.seed_path, n_parents=args.n_parents, L=args.L,
        n_gen=args.n_gen, N_max=args.N_max, window_steps=args.window_steps,
        dt=args.dt, chunk=args.chunk, sub_batch=args.sub_batch,
        snapshot_every=args.snapshot_every, outdir=args.outdir,
        resume=args.resume, log=lambda mm: print(mm, flush=True))
    print(f"=== DONE in {(time.time()-t0)/3600:.2f} h. final mu mean="
          f"{out['mu'].mean():.4e} max={out['mu'].max():.4e} ===", flush=True)


if __name__ == "__main__":
    main()
