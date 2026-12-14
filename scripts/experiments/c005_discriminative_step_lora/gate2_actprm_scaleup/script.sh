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
ARMS=("actprm_pooled_survival" "actprm_divergence_aligned" "combined_pooled_survival" "combined_divergence_aligned")
if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/gate2_actprm_scaleup_smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/gate2_actprm_scaleup"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

if [ -f "$OUT_DIR/.done" ]; then
  echo "[gate2_actprm_scaleup] already done, exiting cleanly."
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

for ARM in "${ARMS[@]}"; do
  echo "=== [gate2_actprm_scaleup] Training $ARM on $NUM_GPUS GPUs (${GPU_IDS[*]}) ==="
  uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
    -m src.experiments.c005_discriminative_step_lora.gate2_actprm_scaleup.train \
    --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" $SMOKE_FLAG

  if [ ! -f "$OUT_DIR/scores/$ARM/.scored" ]; then
    echo "=== [gate2_actprm_scaleup] Scoring $ARM across $NUM_GPUS GPUs ==="
    PIDS=()
    for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
      CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python -m src.experiments.c005_discriminative_step_lora.gate2_actprm_scaleup.score \
        --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" \
        --shard-idx "$SHARD" --num-shards "$NUM_GPUS" $SMOKE_FLAG &
      PIDS+=($!)
    done
    FAIL=0
    for PID in "${PIDS[@]}"; do
      wait "$PID" || FAIL=1
    done
    if [ "$FAIL" != "0" ]; then
      echo "[gate2_actprm_scaleup] scoring failed for $ARM" >&2
      exit 1
    fi
    mkdir -p "$OUT_DIR/scores/$ARM"
    date -Iseconds > "$OUT_DIR/scores/$ARM/.scored"
  fi
done

echo "=== [gate2_actprm_scaleup] Evaluating all arms ==="
uv run python -m src.experiments.c005_discriminative_step_lora.gate2_actprm_scaleup.evaluate \
  --config "$RESOLVED" --out "$OUT_DIR" --arms "${ARMS[@]}" $SMOKE_FLAG

date -Iseconds > "$OUT_DIR/.done"
echo "=== [gate2_actprm_scaleup] COMPLETE -> $OUT_DIR/summary.md ==="
