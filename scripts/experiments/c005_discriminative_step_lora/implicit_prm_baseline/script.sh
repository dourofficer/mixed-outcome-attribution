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
JOB_TAG="${JOB_TAG:-}"
if [ -n "${ARMS_OVERRIDE:-}" ]; then
  read -r -a ARMS <<< "$ARMS_OVERRIDE"
else
  # Prioritize CE first, then DPO
  ARMS=("i1_implicit_prm_ce" "i2_implicit_prm_dpo")
fi

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/implicit_prm_baseline_smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/implicit_prm_baseline"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

if [ -n "$JOB_TAG" ]; then
  DONE_FILE="$OUT_DIR/.done_${JOB_TAG}"
  RESULTS_NAME="results_${JOB_TAG}.json"
  SUMMARY_NAME="summary_${JOB_TAG}.md"
  RESOLVED="$OUT_DIR/config.resolved_${JOB_TAG}.yaml"
else
  DONE_FILE="$OUT_DIR/.done"
  RESULTS_NAME="results.json"
  SUMMARY_NAME="summary.md"
  RESOLVED="$OUT_DIR/config.resolved.yaml"
fi

if [ -f "$DONE_FILE" ]; then
  echo "[implicit_prm_baseline] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi

if [ -n "$JOB_TAG" ]; then
  TMP_RES_DIR="$OUT_DIR/.resolve_${JOB_TAG}"
  mkdir -p "$TMP_RES_DIR"
  uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$TMP_RES_DIR"
  cp "$TMP_RES_DIR/config.resolved.yaml" "$RESOLVED"
else
  uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"
fi

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NUM_GPUS=${#GPU_IDS[@]}
else
  NUM_GPUS="${NUM_GPUS:-2}"
  GPU_IDS=($(seq 0 $((NUM_GPUS - 1))))
fi
MASTER_PORT=$((29500 + (${SLURM_JOB_ID:-$$} % 900)))

# Stage 1: Cache frozen base Qwen3.5-9B reference step log-probs once across NUM_GPUS
if [ ! -f "$OUT_DIR/ref_cache/.cached" ]; then
  echo "=== [implicit_prm_baseline] Caching frozen reference step log-probs across $NUM_GPUS GPUs ==="
  PIDS=()
  for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
    CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python -m src.experiments.c005_discriminative_step_lora.implicit_prm_baseline.cache_ref \
      --config "$RESOLVED" --out "$OUT_DIR" \
      --shard-idx "$SHARD" --num-shards "$NUM_GPUS" $SMOKE_FLAG &
    PIDS+=($!)
  done
  FAIL=0
  for PID in "${PIDS[@]}"; do
    wait "$PID" || FAIL=1
  done
  if [ "$FAIL" != "0" ]; then
    echo "[implicit_prm_baseline] ref caching failed" >&2
    exit 1
  fi
  date -Iseconds > "$OUT_DIR/ref_cache/.cached"
fi

# Stage 2: Train and score each arm in priority order
for ARM in "${ARMS[@]}"; do
  echo "=== [implicit_prm_baseline] Training $ARM on $NUM_GPUS GPUs (${GPU_IDS[*]}) ==="
  uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
    -m src.experiments.c005_discriminative_step_lora.implicit_prm_baseline.train \
    --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" $SMOKE_FLAG

  TAGS_TO_SCORE=$(uv run python -c "
import json, pathlib
m = json.loads(pathlib.Path('$OUT_DIR/checkpoints/$ARM/train_metrics.json').read_text())
print('end' if int(m['best_auroc_step']) == int(m['total_opt_steps']) else 'end best_auroc')
")
  for TAG in $TAGS_TO_SCORE; do
    if [ ! -f "$OUT_DIR/scores/$ARM/$TAG/.scored" ]; then
      echo "=== [implicit_prm_baseline] Scoring $ARM ($TAG) across $NUM_GPUS GPUs ==="
      PIDS=()
      for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
        CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python -m src.experiments.c005_discriminative_step_lora.implicit_prm_baseline.score \
          --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" --tag "$TAG" \
          --shard-idx "$SHARD" --num-shards "$NUM_GPUS" $SMOKE_FLAG &
        PIDS+=($!)
      done
      FAIL=0
      for PID in "${PIDS[@]}"; do
        wait "$PID" || FAIL=1
      done
      if [ "$FAIL" != "0" ]; then
        echo "[implicit_prm_baseline] scoring failed for $ARM ($TAG)" >&2
        exit 1
      fi
      mkdir -p "$OUT_DIR/scores/$ARM/$TAG"
      date -Iseconds > "$OUT_DIR/scores/$ARM/$TAG/.scored"
    fi
  done
done

echo "=== [implicit_prm_baseline] Evaluating arms: ${ARMS[*]} ==="
uv run python -m src.experiments.c005_discriminative_step_lora.implicit_prm_baseline.evaluate \
  --config "$RESOLVED" --out "$OUT_DIR" --arms "${ARMS[@]}" --tags end best_auroc \
  --results-name "$RESULTS_NAME" --summary-name "$SUMMARY_NAME" $SMOKE_FLAG

date -Iseconds > "$DONE_FILE"
echo "=== [implicit_prm_baseline] COMPLETE -> $OUT_DIR/$SUMMARY_NAME ==="
