#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

SMOKE="${SMOKE:-0}"
EVAL_ONLY="${EVAL_ONLY:-0}"

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

DONE_FILE="$OUT_DIR/.done"
FAIL_FILE="$OUT_DIR/.failed"
on_err() { date -Iseconds > "$FAIL_FILE"; }
trap on_err ERR

if [ -f "$DONE_FILE" ]; then
  echo "[openr1_math_softmin_mil] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi
rm -f "$FAIL_FILE"

uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"

if [ "$EVAL_ONLY" != "1" ]; then
  uv run python -m src.experiments.c008_longcot_deltabench_pilot.openr1_math_softmin_mil.train_and_eval \
    --config "$OUT_DIR/config.resolved.yaml" \
    --out "$OUT_DIR" \
    $SMOKE_FLAG
fi

uv run python -m src.experiments.c008_longcot_deltabench_pilot.openr1_math_softmin_mil.evaluate \
  --config "$OUT_DIR/config.resolved.yaml" \
  --out "$OUT_DIR" \
  $SMOKE_FLAG

date -Iseconds > "$DONE_FILE"
echo "=== [openr1_math_softmin_mil] DONE ($DONE_FILE) ==="
