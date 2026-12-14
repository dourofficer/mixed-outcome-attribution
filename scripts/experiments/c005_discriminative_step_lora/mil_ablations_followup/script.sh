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
  ARMS=("m3_softmin_unnorm" "m1_mean_disjoint" "m2_hardmin_disjoint" "m4_abmil_disjoint")
fi

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/mil_ablations_followup_smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/mil_ablations_followup"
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
  echo "[mil_ablations_followup] $DONE_FILE already exists, exiting cleanly."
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

for ARM in "${ARMS[@]}"; do
  echo "=== [mil_ablations_followup] Training $ARM on $NUM_GPUS GPUs (${GPU_IDS[*]}) ==="
  uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
    -m src.experiments.c005_discriminative_step_lora.mil_ablations_followup.train \
    --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" $SMOKE_FLAG

  TAGS_TO_SCORE=$(uv run python -c "
import json, pathlib
m = json.loads(pathlib.Path('$OUT_DIR/checkpoints/$ARM/train_metrics.json').read_text())
print('end' if int(m['best_auroc_step']) == int(m['total_opt_steps']) else 'end best_auroc')
")
  for TAG in $TAGS_TO_SCORE; do
    if [ ! -f "$OUT_DIR/scores/$ARM/$TAG/.scored" ]; then
      echo "=== [mil_ablations_followup] Scoring $ARM ($TAG) across $NUM_GPUS GPUs ==="
      PIDS=()
      for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
        CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python -m src.experiments.c005_discriminative_step_lora.mil_ablations_followup.score \
          --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" --tag "$TAG" \
          --shard-idx "$SHARD" --num-shards "$NUM_GPUS" $SMOKE_FLAG &
        PIDS+=($!)
      done
      FAIL=0
      for PID in "${PIDS[@]}"; do
        wait "$PID" || FAIL=1
      done
      if [ "$FAIL" != "0" ]; then
        echo "[mil_ablations_followup] scoring failed for $ARM ($TAG)" >&2
        exit 1
      fi
      mkdir -p "$OUT_DIR/scores/$ARM/$TAG"
      date -Iseconds > "$OUT_DIR/scores/$ARM/$TAG/.scored"
    fi
  done
done

echo "=== [mil_ablations_followup] Evaluating (${ARMS[*]}) ==="
uv run python -m src.experiments.c005_discriminative_step_lora.mil_ablations_followup.evaluate \
  --config "$RESOLVED" --out "$OUT_DIR" --arms "${ARMS[@]}" \
  --results-name "$RESULTS_NAME" --summary-name "$SUMMARY_NAME" $SMOKE_FLAG

date -Iseconds > "$DONE_FILE"
echo "=== [mil_ablations_followup] DONE ($DONE_FILE) ==="
