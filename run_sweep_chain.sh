#!/usr/bin/env bash
# Run a sequence of KMC Fig-6 assays (one N_max each) on a single GPU.
# Usage: run_sweep_chain.sh <CUDA_VISIBLE_DEVICES> <wait_pid|0> <N_max...>
set -euo pipefail
CVD="$1"; shift
WAIT_PID="$1"; shift
if [ "$WAIT_PID" != "0" ]; then
  while ps -p "$WAIT_PID" >/dev/null 2>&1; do sleep 20; done
fi
COMMON="--n_env 120 --n_mut 150 --mut_frac 0.005 --target_div 12 --burn_div 4 \
        --n_noise 160 --noise_target_div 12 --min_div_keep 4 --n_boot 1000 \
        --max_cycle_slack 3.0 --seed 0"
for NMAX in "$@"; do
  echo "=== [GPU$CVD] N_max=$NMAX starting $(date) ==="
  CUDA_VISIBLE_DEVICES="$CVD" .venv/bin/python run_kmc_assay.py --N_max "$NMAX" $COMMON \
      > "runs/kmc_assay_N${NMAX}.log" 2>&1
  echo "=== [GPU$CVD] N_max=$NMAX done $(date) ==="
done
