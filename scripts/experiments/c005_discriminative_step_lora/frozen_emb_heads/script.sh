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
NUM_SHARDS="${NUM_SHARDS:-4}"
if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/frozen_emb_heads_smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/frozen_emb_heads"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

if [ -f "$OUT_DIR/.done" ]; then
  echo "[frozen_emb_heads] already done ($OUT_DIR/.done exists), exiting cleanly."
  exit 0
fi

RESOLVED="$OUT_DIR/config.resolved.yaml"
uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NUM_SHARDS=${#GPU_IDS[@]}
else
  GPU_IDS=(0 1 2 3)
fi

echo "=== [frozen_emb_heads] Phase 1: Extracting frozen Qwen3.5-9B embeddings on $NUM_SHARDS GPUs (${GPU_IDS[*]}) ==="
PIDS=()
for SHARD in $(seq 0 $((NUM_SHARDS - 1))); do
  CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python -m src.experiments.c005_discriminative_step_lora.frozen_emb_heads.extract \
    --config "$RESOLVED" --out "$OUT_DIR" --shard-idx "$SHARD" --num-shards "$NUM_SHARDS" $SMOKE_FLAG &
  PIDS+=($!)
done
FAIL=0
for PID in "${PIDS[@]}"; do
  wait "$PID" || FAIL=1
done
if [ "$FAIL" != "0" ]; then
  echo "[frozen_emb_heads] extraction shard failed!" >&2
  exit 1
fi

echo "=== [frozen_emb_heads] Phase 2: Training & evaluating 5-seed linear & MLP heads ==="
CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" uv run python -m src.experiments.c005_discriminative_step_lora.frozen_emb_heads.train_eval \
  --config "$RESOLVED" --out "$OUT_DIR" $SMOKE_FLAG

date -Iseconds > "$OUT_DIR/.done"
echo "=== [frozen_emb_heads] COMPLETE -> $OUT_DIR/summary.md ==="
