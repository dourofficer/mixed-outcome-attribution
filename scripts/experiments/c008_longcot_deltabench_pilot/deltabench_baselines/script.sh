#!/bin/bash
set -euo pipefail

if [[ "$(hostname -s)" == "ccdsAAI" ]]; then
  echo "[deltabench_baselines] Refusing to run scoring/eval on head node ccdsAAI." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

SMOKE="${SMOKE:-0}"
EVAL_ONLY="${EVAL_ONLY:-0}"
JOB_TAG="${JOB_TAG:-}"
SHARD_IDX="${SHARD_IDX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"

if [ -n "${METHODS:-}" ]; then
  read -r -a METHOD_LIST <<< "$METHODS"
elif [ "$SMOKE" = "1" ]; then
  METHOD_LIST=("heuristics")
else
  METHOD_LIST=("heuristics" "c005_softmin_zeroshot" "qwen25_math_prm_7b" "skywork_o1_prm_7b" "qwen35_9b_reasoning" "qwen35_27b_reasoning")
fi

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c008_longcot_deltabench_pilot/deltabench_baselines/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c008_longcot_deltabench_pilot/deltabench_baselines"
  SMOKE_FLAG=""
fi
mkdir -p "$OUT_DIR"

if [ -n "$JOB_TAG" ]; then
  DONE_FILE="$OUT_DIR/.done_${JOB_TAG}"
  FAIL_FILE="$OUT_DIR/.failed_${JOB_TAG}"
  RESOLVED="$OUT_DIR/config.resolved_${JOB_TAG}.yaml"
else
  DONE_FILE="$OUT_DIR/.done"
  FAIL_FILE="$OUT_DIR/.failed"
  RESOLVED="$OUT_DIR/config.resolved.yaml"
fi

on_err() { date -Iseconds > "$FAIL_FILE"; }
trap on_err ERR

if [ -f "$DONE_FILE" ]; then
  echo "[deltabench_baselines] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi
rm -f "$FAIL_FILE"

if [ -n "$JOB_TAG" ]; then
  TMP_RES="$OUT_DIR/.resolve_${JOB_TAG}"
  mkdir -p "$TMP_RES"
  uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$TMP_RES"
  cp "$TMP_RES/config.resolved.yaml" "$RESOLVED"
else
  uv run python -m src.utils.config resolve "$SCRIPT_DIR/config.yaml" --out "$OUT_DIR"
fi

if [ "$EVAL_ONLY" != "1" ]; then
  for M in "${METHOD_LIST[@]}"; do
    echo "=== [deltabench_baselines] Scoring method=$M shard=$SHARD_IDX/$NUM_SHARDS ==="
    uv run python -m src.experiments.c008_longcot_deltabench_pilot.deltabench_baselines.score \
      --config "$RESOLVED" --out "$OUT_DIR" --method "$M" \
      --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" $SMOKE_FLAG
  done
fi

if [ "$SHARD_IDX" = "0" ]; then
  uv run python -m src.experiments.c008_longcot_deltabench_pilot.deltabench_baselines.evaluate \
    --config "$RESOLVED" --out "$OUT_DIR" $SMOKE_FLAG
fi

date -Iseconds > "$DONE_FILE"
echo "=== [deltabench_baselines] DONE ($DONE_FILE) ==="
