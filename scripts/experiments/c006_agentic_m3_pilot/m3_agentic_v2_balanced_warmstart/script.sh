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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c006_agentic_m3_pilot/m3_agentic_v2_balanced_warmstart/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c006_agentic_m3_pilot/m3_agentic_v2_balanced_warmstart"
  SMOKE_FLAG=""
fi

mkdir -p "$OUT_DIR"
DONE_FILE="$OUT_DIR/.done"
if [ -f "$DONE_FILE" ]; then
  echo "[m3_v2] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi

uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"
RESOLVED="$OUT_DIR/config.resolved.yaml"

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NUM_GPUS=${#GPU_IDS[@]}
else
  NUM_GPUS="${NUM_GPUS:-2}"
  GPU_IDS=($(seq 0 $((NUM_GPUS - 1))))
fi
MASTER_PORT=$((29500 + (${SLURM_JOB_ID:-$$} % 900)))

echo "=== [m3_v2] Warm-starting & training 2 epochs on $NUM_GPUS GPUs (${GPU_IDS[*]}) ==="
uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
  -m src.experiments.c006_agentic_m3_pilot.m3_agentic_v2_balanced_warmstart.train \
  --config "$RESOLVED" --out "$OUT_DIR" $SMOKE_FLAG

for TAG in ep0 ep1 ep2; do
  if [ ! -f "$OUT_DIR/scores/$TAG/.scored" ]; then
    echo "=== [m3_v2] Scoring $TAG across $NUM_GPUS GPUs ==="
    PIDS=()
    for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
      CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python -m src.experiments.c006_agentic_m3_pilot.m3_agentic_v2_balanced_warmstart.score \
        --config "$RESOLVED" --out "$OUT_DIR" --tag "$TAG" \
        --shard-idx "$SHARD" --num-shards "$NUM_GPUS" $SMOKE_FLAG &
      PIDS+=($!)
    done
    FAIL=0
    for PID in "${PIDS[@]}"; do
      wait "$PID" || FAIL=1
    done
    if [ "$FAIL" != "0" ]; then
      echo "[m3_v2] scoring failed for $TAG" >&2
      exit 1
    fi
    mkdir -p "$OUT_DIR/scores/$TAG"
    date -Iseconds > "$OUT_DIR/scores/$TAG/.scored"
  fi
done

echo "=== [m3_v2] Evaluating ep0, ep1, and ep2 ==="
uv run python -m src.experiments.c006_agentic_m3_pilot.m3_agentic_v2_balanced_warmstart.evaluate \
  --config "$RESOLVED" --out "$OUT_DIR" --tags ep0 ep1 ep2 $SMOKE_FLAG

date -Iseconds > "$DONE_FILE"
echo "=== [m3_v2] COMPLETE -> $OUT_DIR/summary.md ==="
