#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1

SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c006_agentic_m3_pilot/prep_agentic_data/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c006_agentic_m3_pilot/prep_agentic_data"
  SMOKE_FLAG=""
fi

mkdir -p "$OUT_DIR"
DONE_FILE="$OUT_DIR/.done"
if [ -f "$DONE_FILE" ]; then
  echo "[prep_agentic_data] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi

RAW_PARQUET="assets/experiments/c006_agentic_m3_pilot/prep_agentic_data/raw/trajectories_v1_2.parquet"
if [ ! -f "$RAW_PARQUET" ]; then
  mkdir -p "$(dirname "$RAW_PARQUET")"
  echo "[prep_agentic_data] Downloading nguyenthanhdo/trajectories-v1.2 parquet..."
  curl -fsSL "https://huggingface.co/datasets/nguyenthanhdo/trajectories-v1.2/resolve/main/data/train-00000-of-00001.parquet" -o "$RAW_PARQUET"
fi

uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"

uv run python -m src.experiments.c006_agentic_m3_pilot.prep_agentic_data.prep \
  --config "$OUT_DIR/config.resolved.yaml" \
  --out "$OUT_DIR" \
  --raw-parquet "$RAW_PARQUET" \
  --attr-dir "data/attribution" \
  $SMOKE_FLAG

date -Iseconds > "$DONE_FILE"
echo "=== [prep_agentic_data] COMPLETE -> $OUT_DIR/summary.md ==="
