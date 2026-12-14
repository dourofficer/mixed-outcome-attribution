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
JOB_TAG="${JOB_TAG:-all}"
if [ -n "${ARMS_OVERRIDE:-}" ]; then
  read -r -a ARMS <<< "$ARMS_OVERRIDE"
else
  ARMS=("r1_step_supervised" "a1_surv_disjoint" "a3_surv_pair" "a4_surv_match")
fi

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation_smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

DONE_MARKER="$OUT_DIR/.done_${JOB_TAG}"
if [ -f "$DONE_MARKER" ]; then
  echo "[clean_actprm_ablation:${JOB_TAG}] already done, exiting cleanly."
  exit 0
fi

# Resolve config into a job-tag-isolated subdir to avoid race conditions when A134 & R1 run concurrently
CFG_DIR="$OUT_DIR/resolved_${JOB_TAG}"
mkdir -p "$CFG_DIR"
RESOLVED="$CFG_DIR/config.resolved.yaml"
uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$CFG_DIR"
if [ ! -f "$OUT_DIR/config.resolved.yaml" ]; then
  cp -n "$RESOLVED" "$OUT_DIR/config.resolved.yaml" || true
fi

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  NUM_GPUS=${#GPU_IDS[@]}
else
  NUM_GPUS="${NUM_GPUS:-1}"
  GPU_IDS=()
  for i in $(seq 0 $((NUM_GPUS - 1))); do
    GPU_IDS+=("$i")
  done
fi
MASTER_PORT=$((29600 + (${SLURM_JOB_ID:-$$} % 900)))

for ARM in "${ARMS[@]}"; do
  echo "=== [clean_actprm_ablation:${JOB_TAG}] Training $ARM on $NUM_GPUS GPU(s) (${GPU_IDS[*]}) ==="
  if [ "$NUM_GPUS" -gt 1 ]; then
    uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
      -m src.experiments.c005_discriminative_step_lora.clean_actprm_ablation.train \
      --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" $SMOKE_FLAG
  else
    uv run python -m src.experiments.c005_discriminative_step_lora.clean_actprm_ablation.train \
      --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" $SMOKE_FLAG
  fi

  TAGS_TO_SCORE=$(uv run python -c "
import json, pathlib
m = json.loads(pathlib.Path('$OUT_DIR/checkpoints/$ARM/train_metrics.json').read_text())
best_tag = m.get('best_tag', 'best_auroc')
print('end' if int(m.get('best_step', -1)) == int(m['total_opt_steps']) else f'end {best_tag}')
")
  for TAG in $TAGS_TO_SCORE; do
    if [ ! -f "$OUT_DIR/scores/$ARM/$TAG/.scored" ]; then
      echo "=== [clean_actprm_ablation:${JOB_TAG}] Scoring $ARM ($TAG) across $NUM_GPUS GPU(s) ==="
      PIDS=()
      for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
        CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python -m src.experiments.c005_discriminative_step_lora.clean_actprm_ablation.score \
          --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" --tag "$TAG" \
          --shard-idx "$SHARD" --num-shards "$NUM_GPUS" $SMOKE_FLAG &
        PIDS+=($!)
      done
      FAIL=0
      for PID in "${PIDS[@]}"; do
        wait "$PID" || FAIL=1
      done
      if [ "$FAIL" != "0" ]; then
        echo "[clean_actprm_ablation:${JOB_TAG}] scoring failed for $ARM ($TAG)" >&2
        exit 1
      fi
      mkdir -p "$OUT_DIR/scores/$ARM/$TAG"
      date -Iseconds > "$OUT_DIR/scores/$ARM/$TAG/.scored"
    fi
  done
done

echo "=== [clean_actprm_ablation:${JOB_TAG}] Evaluating arms: ${ARMS[*]} ==="
uv run python -m src.experiments.c005_discriminative_step_lora.clean_actprm_ablation.evaluate \
  --config "$RESOLVED" --out "$OUT_DIR" --arms "${ARMS[@]}" \
  --results-name "results_${JOB_TAG}.json" --summary-name "summary_${JOB_TAG}.md" $SMOKE_FLAG

date -Iseconds > "$DONE_MARKER"
echo "=== [clean_actprm_ablation:${JOB_TAG}] COMPLETE -> $OUT_DIR/summary_${JOB_TAG}.md ==="
