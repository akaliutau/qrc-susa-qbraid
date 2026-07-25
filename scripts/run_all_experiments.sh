#!/usr/bin/env bash
set -euo pipefail

OUTPUT="${1:-$HOME/analysis/results.csv}"

mkdir -p "$(dirname "$OUTPUT")"

python scripts/run_matrix.py \
  --data-root data \
  --base-config configs/sample-q4.json \
  --output-root runs/baselines \
  --symbols SPY,QQQ,IWM,XLB,XLE,XLF,XLI,XLK,XLP,XLU,XLV,XLY,AAPL,MSFT,JPM,NVDA \
  --models ar_ridge,harq,garch,esn \
  --folds 1,2,3 \
  --workers 4 \
  --set quantum.engine=qiskit_density_matrix \
  --set quantum.cache_dir=.qrc_cache/qiskit

python scripts/run_matrix.py \
  --data-root data \
  --base-config configs/sample-q4.json \
  --output-root runs/test-q4 \
  --symbols SPY,QQQ,IWM,XLB,XLE,XLF,XLI,XLK,XLP,XLU,XLV,XLY,AAPL,MSFT,JPM,NVDA \
  --models sc_rc,phase_rc_moe \
  --folds 1,2,3 \
  --workers 4 \
  --set quantum.engine=qiskit_density_matrix \
  --set quantum.cache_dir=.qrc_cache/qiskit

python scripts/run_matrix.py \
  --data-root data \
  --base-config configs/sample-q4.json \
  --output-root runs/quantum-q4 \
  --symbols SPY,QQQ,IWM,XLB,XLE,XLF,XLI,XLK,XLP,XLU,XLV,XLY,AAPL,MSFT,JPM,NVDA \
  --models sc_osqrc,phase_osqrc_moe \
  --folds 1,2,3 \
  --workers 4 \
  --set quantum.engine=qiskit_density_matrix \
  --set quantum.cache_dir=.qrc_cache/qiskit

qrc-run collect \
  --runs-dir runs/ \
  --out "$OUTPUT"