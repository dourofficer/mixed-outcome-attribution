#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
uv run python -m src.experiments.c009_agentic_mil_v2.cur8_debiased_counterfactual.eval_align_and_soup \
  --mode "${MODE}" \
  --out "${OUT_JSON}"
