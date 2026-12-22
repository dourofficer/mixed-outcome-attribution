#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH=.
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
uv run python -m src.experiments.c009_agentic_mil_v2.mil_4knob_push.eval_input_align \
  --ckpt "$CKPT_PATH" \
  --label "$LABEL" \
  --out "$OUT_JSON" \
  --objective "${OBJECTIVE:-sym_botk_mean}" \
  --topk "${TOPK:-3}"
