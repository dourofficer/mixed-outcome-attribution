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
NUM_GPUS="${NUM_GPUS:-2}"
ARMS=("clean_actprm_pooled_survival" "clean_actprm_divergence_aligned" "clean_actprm_match_anchor_only")
if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/gate2_clean_actprm_smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/gate2_clean_actprm"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

if [ -f "$OUT_DIR/.done" ]; then
  echo "[gate2_clean_actprm] already done, exiting cleanly."
  exit 0
fi

RESOLVED="$OUT_DIR/config.resolved.yaml"
uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NUM_GPUS=${#GPU_IDS[@]}
else
  GPU_IDS=(0 1)
fi
MASTER_PORT=$((29500 + (${SLURM_JOB_ID:-$$} % 900)))

for ARM in "${ARMS[@]}"; do
  echo "=== [gate2_clean_actprm] Training $ARM on $NUM_GPUS GPUs (${GPU_IDS[*]}) ==="
  uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
    -m src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.train \
    --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" $SMOKE_FLAG

  # Determine which checkpoint tags to score (avoid duplicate scoring if best_auroc == end)
  TAGS_TO_SCORE=$(uv run python -c "
import json, pathlib
m = json.loads(pathlib.Path('$OUT_DIR/checkpoints/$ARM/train_metrics.json').read_text())
print('end' if int(m['best_auroc_step']) == int(m['total_opt_steps']) else 'end best_auroc')
")
  for TAG in $TAGS_TO_SCORE; do
    if [ ! -f "$OUT_DIR/scores/$ARM/$TAG/.scored" ]; then
      echo "=== [gate2_clean_actprm] Scoring $ARM ($TAG) across $NUM_GPUS GPUs ==="
      PIDS=()
      for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
        CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python -m src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.score \
          --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" --tag "$TAG" \
          --shard-idx "$SHARD" --num-shards "$NUM_GPUS" $SMOKE_FLAG &
        PIDS+=($!)
      done
      FAIL=0
      for PID in "${PIDS[@]}"; do
        wait "$PID" || FAIL=1
      done
      if [ "$FAIL" != "0" ]; then
        echo "[gate2_clean_actprm] scoring failed for $ARM ($TAG)" >&2
        exit 1
      fi
      mkdir -p "$OUT_DIR/scores/$ARM/$TAG"
      date -Iseconds > "$OUT_DIR/scores/$ARM/$TAG/.scored"
    fi
  done
done

echo "=== [gate2_clean_actprm] Evaluating all arms ==="
uv run python -m src.experiments.c005_discriminative_step_lora.gate2_clean_actprm.evaluate \
  --config "$RESOLVED" --out "$OUT_DIR" --arms "${ARMS[@]}" --tags end best_auroc $SMOKE_FLAG

date -Iseconds > "$OUT_DIR/.done"
echo "=== [gate2_clean_actprm] COMPLETE -> $OUT_DIR/summary.md ==="
