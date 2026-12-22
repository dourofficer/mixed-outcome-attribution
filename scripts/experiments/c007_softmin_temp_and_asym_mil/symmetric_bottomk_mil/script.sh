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
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SMOKE="${SMOKE:-0}"
EVAL_ONLY="${EVAL_ONLY:-0}"
JOB_TAG="${JOB_TAG:-}"

if [ "$(hostname -s)" = "ccdsAAI" ] && [ "$EVAL_ONLY" != "1" ]; then
  echo "Refusing to run GPU/heavy training on head node ccdsAAI." >&2
  exit 1
fi

ALL_ARMS=(
  "botk_mean_k2_mixed"
  "botk_mean_k3_mixed"
  "botk_mean_k5_mixed"
  "botk_softmin_k2_mixed"
  "botk_softmin_k3_mixed"
  "botk_softmin_k5_mixed"
)

if [ -n "${ARMS_OVERRIDE:-}" ]; then
  read -r -a ARMS <<< "$ARMS_OVERRIDE"
elif [ "$SMOKE" = "1" ]; then
  ARMS=("botk_mean_k3_mixed" "botk_softmin_k3_mixed")
else
  ARMS=("${ALL_ARMS[@]}")
fi

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

if [ -n "$JOB_TAG" ]; then
  DONE_FILE="$OUT_DIR/.done_${JOB_TAG}"
  FAIL_FILE="$OUT_DIR/.failed_${JOB_TAG}"
  RESULTS_NAME="results_${JOB_TAG}.json"
  SUMMARY_NAME="summary_${JOB_TAG}.md"
  RESOLVED="$OUT_DIR/config.resolved_${JOB_TAG}.yaml"
else
  DONE_FILE="$OUT_DIR/.done"
  FAIL_FILE="$OUT_DIR/.failed"
  RESULTS_NAME="results.json"
  SUMMARY_NAME="summary.md"
  RESOLVED="$OUT_DIR/config.resolved.yaml"
fi

on_err() {
  date -Iseconds > "$FAIL_FILE"
}
trap on_err ERR

if [ -f "$DONE_FILE" ]; then
  echo "[symmetric_bottomk_mil] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi
rm -f "$FAIL_FILE"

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
  NUM_GPUS="${NUM_GPUS:-1}"
  GPU_IDS=($(seq 0 $((NUM_GPUS - 1))))
fi
MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"

if [ "$EVAL_ONLY" != "1" ]; then
  for ARM in "${ARMS[@]}"; do
    echo "=== [symmetric_bottomk_mil] Running $ARM on $NUM_GPUS GPU(s) (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-auto}) ==="
    if [ "$NUM_GPUS" -gt 1 ]; then
      uv run torchrun --standalone --master_port="$MASTER_PORT" --nproc_per_node="$NUM_GPUS" \
        -m src.experiments.c007_softmin_temp_and_asym_mil.symmetric_bottomk_mil.run \
        --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" $SMOKE_FLAG
    else
      uv run python -m src.experiments.c007_softmin_temp_and_asym_mil.symmetric_bottomk_mil.run \
        --config "$RESOLVED" --out "$OUT_DIR" --arm "$ARM" $SMOKE_FLAG
    fi
  done
fi

echo "=== [symmetric_bottomk_mil] Evaluating (${ARMS[*]}) ==="
uv run python -m src.experiments.c007_softmin_temp_and_asym_mil.symmetric_bottomk_mil.evaluate \
  --config "$RESOLVED" --out "$OUT_DIR" --arms "${ARMS[@]}" \
  --results-name "$RESULTS_NAME" --summary-name "$SUMMARY_NAME" $SMOKE_FLAG

date -Iseconds > "$DONE_FILE"
echo "=== [symmetric_bottomk_mil] DONE ($DONE_FILE) ==="
