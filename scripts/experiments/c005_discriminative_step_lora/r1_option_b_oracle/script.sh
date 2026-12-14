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
if [ -n "${ARMS_OVERRIDE:-}" ]; then
  read -r -a ARMS <<< "$ARMS_OVERRIDE"
else
  ARMS=("r1_bce_nonfirst" "r1_softmax_1oft")
fi

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/r1_option_b_oracle_smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/r1_option_b_oracle"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

DONE_FILE="$OUT_DIR/.done"
RESOLVED="$OUT_DIR/config.resolved.yaml"

if [ -f "$DONE_FILE" ]; then
  echo "[r1_option_b_oracle] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi

uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NUM_GPUS=${#GPU_IDS[@]}
else
  NUM_GPUS="${NUM_GPUS:-2}"
  GPU_IDS=($(seq 0 $((NUM_GPUS - 1))))
fi
MASTER_PORT=$((29500 + (${SLURM_JOB_ID:-$$} % 900)))

for ARM in "${ARMS[@]}"; do
  echo "=== [r1_option_b_oracle] Training $ARM on $NUM_GPUS GPUs (${GPU_IDS[*]}) ==="
  uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
    -m src.experiments.c005_discriminative_step_lora.r1_option_b_oracle.train \
    --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" $SMOKE_FLAG

  TAGS_TO_SCORE=$(uv run python -c "
import json, pathlib
m = json.loads(pathlib.Path('$OUT_DIR/checkpoints/$ARM/train_metrics.json').read_text())
print('end' if int(m['best_val_step']) == int(m['total_opt_steps']) else 'end best_val')
")
  for TAG in $TAGS_TO_SCORE; do
    if [ ! -f "$OUT_DIR/scores/$ARM/$TAG/.scored" ]; then
      echo "=== [r1_option_b_oracle] Scoring $ARM ($TAG) across $NUM_GPUS GPUs ==="
      PIDS=()
      for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
        CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python -m src.experiments.c005_discriminative_step_lora.r1_option_b_oracle.score \
          --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" --tag "$TAG" \
          --shard-idx "$SHARD" --num-shards "$NUM_GPUS" $SMOKE_FLAG &
        PIDS+=($!)
      done
      FAIL=0
      for PID in "${PIDS[@]}"; do
        wait "$PID" || FAIL=1
      done
      if [ "$FAIL" != "0" ]; then
        echo "[r1_option_b_oracle] scoring failed for $ARM ($TAG)" >&2
        exit 1
      fi
      mkdir -p "$OUT_DIR/scores/$ARM/$TAG"
      date -Iseconds > "$OUT_DIR/scores/$ARM/$TAG/.scored"
    fi
  done
done

echo "=== [r1_option_b_oracle] Evaluating (${ARMS[*]}) ==="
uv run python -m src.experiments.c005_discriminative_step_lora.r1_option_b_oracle.evaluate \
  --config "$RESOLVED" --out "$OUT_DIR" --arms "${ARMS[@]}" $SMOKE_FLAG

date -Iseconds > "$DONE_FILE"
echo "=== [r1_option_b_oracle] DONE ($DONE_FILE) ==="
