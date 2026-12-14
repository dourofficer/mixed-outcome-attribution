#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/a0_oat_baseline_smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/a0_oat_baseline"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

if [ -f "$OUT_DIR/.done" ]; then
  echo "[a0_oat_baseline] already done, exiting cleanly."
  exit 0
fi

RESOLVED="$OUT_DIR/config.resolved.yaml"
uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"

echo "=== [a0_oat_baseline] Running official OAT extraction + training + evaluation ==="
uv run python -m src.experiments.c005_discriminative_step_lora.a0_oat_baseline.run \
  --config "$RESOLVED" --out "$OUT_DIR" $SMOKE_FLAG

date -Iseconds > "$OUT_DIR/.done"
echo "=== [a0_oat_baseline] COMPLETE -> $OUT_DIR/summary.md ==="
