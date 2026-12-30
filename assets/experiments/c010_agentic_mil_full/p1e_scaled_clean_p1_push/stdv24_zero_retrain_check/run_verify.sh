#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export UV_NO_SYNC=1
cd /export/home3/thanhdo/workspace/mixed-outcome-attribution
OUT_DIR="assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/stdv24_zero_retrain_check"
rm -f "${OUT_DIR}/.done" "${OUT_DIR}/.failed"
trap 'touch "${OUT_DIR}/.failed"' ERR
uv run --no-sync python "${OUT_DIR}/run_verify_stdv24.py"
touch "${OUT_DIR}/.done"
