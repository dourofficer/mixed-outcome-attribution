#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

HOST="$(hostname -s || true)"
if [ "$HOST" = "ccdsAAI" ]; then
  echo "[exp16_oat] ERROR: Refusing to run directly on head node ccdsAAI. Queue onto node06 via gpu-pool." >&2
  exit 1
fi

BACKBONE="${BACKBONE:-qwen35_27b}"
SMOKE="${SMOKE:-0}"
BASE_OUT="assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/oat"
if [ "$BACKBONE" != "qwen35_27b" ]; then
  BASE_OUT="${BASE_OUT}/${BACKBONE}"
fi

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="${BASE_OUT}/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="${BASE_OUT}"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

if [ -f "$OUT_DIR/.done" ]; then
  echo "[exp16_oat] Already done at $OUT_DIR/.done, exiting cleanly."
  exit 0
fi
rm -f "$OUT_DIR/.failed"

trap 'date -Iseconds > "$OUT_DIR/.failed"' ERR

# Run fast unit tests during smoke run to verify invariants on compute node
if [ "$SMOKE" = "1" ]; then
  echo "=== [exp16_oat] Running unit tests ==="
  uv run pytest -q src/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/oat/tests/test_oat.py
fi

RESOLVED="$OUT_DIR/config.resolved.yaml"
uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"

echo "=== [exp16_oat] Running official OAT (backbone=$BACKBONE, smoke=$SMOKE) ==="
uv run python -m src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.oat.run \
  --config "$RESOLVED" --out "$OUT_DIR" --backbone "$BACKBONE" $SMOKE_FLAG

date -Iseconds > "$OUT_DIR/.done"
echo "=== [exp16_oat] COMPLETE -> $OUT_DIR/results.json ==="
