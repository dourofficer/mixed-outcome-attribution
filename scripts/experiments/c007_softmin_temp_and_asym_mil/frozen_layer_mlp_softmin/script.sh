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
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [ "$(hostname -s)" = "ccdsAAI" ]; then
  echo "Refusing to run GPU/heavy job on head node ccdsAAI." >&2
  exit 1
fi

SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c007_softmin_temp_and_asym_mil/frozen_layer_mlp_softmin"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

DONE_FILE="$OUT_DIR/.done"
FAIL_FILE="$OUT_DIR/.failed"
on_err() {
  date -Iseconds > "$FAIL_FILE"
}
trap on_err ERR

if [ -f "$DONE_FILE" ]; then
  echo "[frozen_layer_mlp_softmin] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi
rm -f "$FAIL_FILE"

uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"
RESOLVED="$OUT_DIR/config.resolved.yaml"

echo "=== [frozen_layer_mlp_softmin] Stage 1: Multi-layer hidden-state extraction ==="
uv run python -m src.experiments.c007_softmin_temp_and_asym_mil.frozen_layer_mlp_softmin.extract \
  --config "$RESOLVED" --out "$OUT_DIR" $SMOKE_FLAG

echo "=== [frozen_layer_mlp_softmin] Stage 2: Layer-wise MLP / Linear / Oracle training & eval ==="
uv run python -m src.experiments.c007_softmin_temp_and_asym_mil.frozen_layer_mlp_softmin.train_eval \
  --config "$RESOLVED" --out "$OUT_DIR" $SMOKE_FLAG

date -Iseconds > "$DONE_FILE"
echo "=== [frozen_layer_mlp_softmin] DONE ($DONE_FILE) ==="
