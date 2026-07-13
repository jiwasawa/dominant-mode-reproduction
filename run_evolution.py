"""Entrypoint: run the full evolutionary simulation and checkpoint to disk."""
import argparse
import os
import time

from config import Config
from evolution import evolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_parents", type=int, default=1000)
    ap.add_argument("--L", type=int, default=50)
    ap.add_argument("--n_gen", type=int, default=150)
    ap.add_argument("--sub_batch", type=int, default=2000)
    ap.add_argument("--warm_steps", type=int, default=100)
    ap.add_argument("--dt", type=float, default=4.0)
    ap.add_argument("--snapshot_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="runs/evo")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mutation", choices=["replace", "swap"], default="replace")
    args = ap.parse_args()

    cfg = Config(seed=args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    print(f"=== EVOLUTION: n={args.n_parents} L={args.L} gens={args.n_gen} "
          f"dt={args.dt} warm_steps={args.warm_steps} seed={args.seed} ===",
          flush=True)
    t0 = time.time()
    out = evolve(cfg, n_parents=args.n_parents, L=args.L, n_gen=args.n_gen,
                 sub_batch=args.sub_batch, warm_steps=args.warm_steps,
                 dt=args.dt, snapshot_every=args.snapshot_every,
                 outdir=args.outdir, resume=args.resume, mutation=args.mutation,
                 log=lambda m: print(m, flush=True))
    print(f"=== DONE in {(time.time()-t0)/3600:.2f} h. "
          f"final mu mean={out['mu'].mean():.4e} max={out['mu'].max():.4e} ===",
          flush=True)


if __name__ == "__main__":
    main()
