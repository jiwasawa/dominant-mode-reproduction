#!/bin/bash
# One-shot: given an evolution run dir, produce trend + Fig 3c/4/5/6 + history.
# Usage: bash make_figures.sh <rundir> <figdir> [N_max] [kmc_dt] [final_gen]
set -e
RUN=${1:?rundir}
FIG=${2:?figdir}
NMAX=${3:-100000}   # calibrated division threshold (free parameter)
KDT=${4:-2}         # tau-leap dt; >2 breaks the mean (see kmc_dt validation)
FGEN=${5:-150}
mkdir -p "$FIG"
FINAL=$(printf "%s/gen%03d.npz" "$RUN" "$FGEN")
[ -f "$FINAL" ] || FINAL="$RUN/latest.npz"

echo "### trend across generations"
python trend.py --rundir "$RUN" --n_env 600 --out "$RUN/trend.npz"

echo "### Fig 4/5/6 from $FINAL"
python run_analysis.py --evolved "$FINAL" --random "$RUN/gen000.npz" \
  --outdir "$FIG" --n_env 1500 --n_mut 1000 --n_cells_kmc 200 \
  --N_max "$NMAX" --kmc_dt "$KDT"

echo "### trend + history plots"
python - "$RUN" "$FIG" <<'PY'
import sys, numpy as np, plotting as P
run, fig = sys.argv[1], sys.argv[2]
P.plot_trend(f"{run}/trend.npz", f"{fig}/fig3c_trend.png")
h = np.load(f"{run}/history.npy")
P.plot_history(h, f"{fig}/history.png")
print("wrote trend + history plots to", fig)
PY
echo "### DONE -> $FIG"
ls -la "$FIG"
