#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export GLOO_SOCKET_IFNAME=lo

SMOKE="${SMOKE:-0}"
NUM_GPUS="${NUM_GPUS:-4}"
if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/step_supervised_lora_smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/step_supervised_lora"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

if [ -f "$OUT_DIR/.done" ]; then
  echo "[step_supervised_lora] already done, exiting cleanly."
  exit 0
fi

RESOLVED="$OUT_DIR/config.resolved.yaml"
uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NUM_GPUS=${#GPU_IDS[@]}
else
  GPU_IDS=(0 1 2 3)
fi
MASTER_PORT=$((29500 + (${SLURM_JOB_ID:-$$} % 900)))

echo "=== [step_supervised_lora] Phase 1: Training on $NUM_GPUS GPUs (${GPU_IDS[*]}, port=$MASTER_PORT) ==="
uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
  -m src.experiments.c005_discriminative_step_lora.step_supervised_lora.train \
  --config "$RESOLVED" --out "$OUT_DIR" $SMOKE_FLAG

echo "=== [step_supervised_lora] Phase 2: Scoring all 4 splits across $NUM_GPUS GPUs ==="
PIDS=()
for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
  CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python -m src.experiments.c005_discriminative_step_lora.step_supervised_lora.score \
    --config "$RESOLVED" --out "$OUT_DIR" --shard-idx "$SHARD" --num-shards "$NUM_GPUS" $SMOKE_FLAG &
  PIDS+=($!)
done
FAIL=0
for PID in "${PIDS[@]}"; do
  wait "$PID" || FAIL=1
done
if [ "$FAIL" != "0" ]; then
  echo "[step_supervised_lora] scoring shard failed!" >&2
  exit 1
fi

echo "=== [step_supervised_lora] Phase 3: Evaluating ==="
uv run python -m src.experiments.c005_discriminative_step_lora.step_supervised_lora.evaluate \
  --config "$RESOLVED" --out "$OUT_DIR" $SMOKE_FLAG

date -Iseconds > "$OUT_DIR/.done"
echo "=== [step_supervised_lora] COMPLETE -> $OUT_DIR/summary.md ==="
