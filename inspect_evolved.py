"""Quick inspection of an evolved checkpoint: mu stats, concentration structure,
and suggested Fig 6(b) KMC parameters (steps-per-division ~ 1/(2*mu*dt))."""
import argparse

import numpy as np

from config import Config
import analysis as A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evolved", required=True)
    ap.add_argument("--random", required=True)
    args = ap.parse_args()
    cfg = Config()

    de = np.load(args.evolved); dr = np.load(args.random)
    mue, mur = de["mu"], dr["mu"]
    print(f"evolved gen={int(de['gen'])}  mu: mean={mue.mean():.4e} "
          f"max={mue.max():.4e} min={mue.min():.4e}")
    print(f"random  gen={int(dr['gen'])}  mu: mean={mur.mean():.4e} "
          f"max={mur.max():.4e}")
    print(f"evolved/random mu ratio (max): {mue.max()/mur.max():.2f}")

    best = A.load_snapshot(args.evolved, "best")
    x = np.sort(best["x"])[::-1]
    print(f"\nbest evolved cell mu={best['mu']:.4e}")
    print(f"  top-10 concentrations: {np.array2string(x[:10], precision=4)}")
    print(f"  dynamic range max/min: {x[0]/x[-1]:.1f}")
    print(f"  x_rank1/x_rank100: {x[0]/x[99]:.1f}   #species>1e-3: {np.sum(x>1e-3)}")

    # transporter concentrations (drive growth)
    xt = best["x"][cfg.m:2 * cfg.m]
    print(f"  transporter concs: {np.array2string(xt, precision=4)}  "
          f"sum={xt.sum():.4f}")

    mu = best["mu"]
    for dt in (2, 20, 100, 500):
        steps_per_div = 1.0 / (2 * mu * dt)
        print(f"  KMC dt={dt:>4}: ~{steps_per_div:.0f} steps/division")


if __name__ == "__main__":
    main()
