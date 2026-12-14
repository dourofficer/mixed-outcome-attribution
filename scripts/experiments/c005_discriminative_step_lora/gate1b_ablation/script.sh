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
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/gate1b_ablation_smoke"
  SMOKE_FLAG="--smoke"
  RUN_SPECS=("pooled_survival:20261209" "divergence_aligned:20261209" "match_anchor_only:20261209" "div_steer_only:20261209")
  TAGS=("step1" "step2" "best")
else
  OUT_DIR="assets/experiments/c005_discriminative_step_lora/gate1b_ablation"
  SMOKE_FLAG=""
  # 1-seed (20261209) step-matched core + component ablations (per [RESEARCHER] request)
  RUN_SPECS=(
    "pooled_survival:20261209"
    "divergence_aligned:20261209"
    "match_anchor_only:20261209"
    "div_steer_only:20261209"
  )
  TAGS=("step129" "step258" "best")
fi
mkdir -p "$OUT_DIR"

if [ -f "$OUT_DIR/.done" ]; then
  echo "[gate1b_ablation] already done, exiting cleanly."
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

RUN_IDS=()
for SPEC in "${RUN_SPECS[@]}"; do
  ARM="${SPEC%%:*}"
  SEED="${SPEC##*:}"
  RUN_ID="${ARM}_s${SEED}"
  RUN_IDS+=("$RUN_ID")

  echo "=== [gate1b_ablation] Training $RUN_ID on $NUM_GPUS GPUs (${GPU_IDS[*]}) ==="
  uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
    -m src.experiments.c005_discriminative_step_lora.gate1b_ablation.train \
    --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" --seed "$SEED" $SMOKE_FLAG

  if [ ! -f "$OUT_DIR/scores/$RUN_ID/.scored" ]; then
    echo "=== [gate1b_ablation] Scoring $RUN_ID (${TAGS[*]}) ==="
    PIDS=()
    for SHARD in $(seq 0 $((NUM_GPUS - 1))); do
      CUDA_VISIBLE_DEVICES="${GPU_IDS[$SHARD]}" uv run python -m src.experiments.c005_discriminative_step_lora.gate1b_ablation.score \
        --config "$RESOLVED" --out "$OUT_DIR" --run-id "$RUN_ID" --tags "${TAGS[@]}" \
        --shard-idx "$SHARD" --num-shards "$NUM_GPUS" $SMOKE_FLAG &
      PIDS+=($!)
    done
    FAIL=0
    for PID in "${PIDS[@]}"; do
      wait "$PID" || FAIL=1
    done
    if [ "$FAIL" != "0" ]; then
      echo "[gate1b_ablation] scoring failed for $RUN_ID" >&2
      exit 1
    fi
    mkdir -p "$OUT_DIR/scores/$RUN_ID"
    date -Iseconds > "$OUT_DIR/scores/$RUN_ID/.scored"
  fi
done

echo "=== [gate1b_ablation] Evaluating all runs ==="
uv run python -m src.experiments.c005_discriminative_step_lora.gate1b_ablation.evaluate \
  --config "$RESOLVED" --out "$OUT_DIR" --runs "${RUN_IDS[@]}" --tags "${TAGS[@]}" $SMOKE_FLAG

date -Iseconds > "$OUT_DIR/.done"
echo "=== [gate1b_ablation] COMPLETE -> $OUT_DIR/summary.md ==="
