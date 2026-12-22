#!/bin/bash
set -euo pipefail

if [[ "$(hostname -s)" == "ccdsAAI" ]]; then
  echo "[deltabench_paper_repro] Refusing to run scoring/eval on head node ccdsAAI." >&2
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
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SMOKE="${SMOKE:-0}"
EVAL_ONLY="${EVAL_ONLY:-0}"
MODE="${MODE:-prm}"   # prm | critic
JOB_TAG="${JOB_TAG:-}"
SHARD_IDX="${SHARD_IDX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
METHODS="${METHODS:-qwen25_math_prm_7b}"
read -r -a METHOD_LIST <<< "$METHODS"

if [ "$SMOKE" = "1" ]; then
  OUT_DIR="assets/experiments/c008_longcot_deltabench_pilot/deltabench_paper_repro/smoke"
  SMOKE_FLAG="--smoke"
else
  OUT_DIR="assets/experiments/c008_longcot_deltabench_pilot/deltabench_paper_repro"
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
  echo "[deltabench_paper_repro] $DONE_FILE already exists, exiting cleanly."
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
    echo "=== [deltabench_paper_repro] mode=$MODE method=$M shard=$SHARD_IDX/$NUM_SHARDS ==="
    if [ "$MODE" = "prm" ]; then
      uv run python -m src.experiments.c008_longcot_deltabench_pilot.deltabench_paper_repro.score_prms \
        --config "$RESOLVED" --out "$OUT_DIR" --method "$M" \
        --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" $SMOKE_FLAG
    elif [ "$MODE" = "critic" ]; then
      uv run python -m src.experiments.c008_longcot_deltabench_pilot.deltabench_paper_repro.score_critics \
        --config "$RESOLVED" --out "$OUT_DIR" --method "$M" \
        --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS" $SMOKE_FLAG
    else
      echo "Unknown MODE=$MODE" >&2
      exit 1
    fi
  done
fi

if [ "$SHARD_IDX" = "0" ]; then
  uv run python -m src.experiments.c008_longcot_deltabench_pilot.deltabench_paper_repro.evaluate \
    --config "$RESOLVED" --out "$OUT_DIR" $SMOKE_FLAG
fi

date -Iseconds > "$DONE_FILE"
echo "=== [deltabench_paper_repro] DONE ($DONE_FILE) ==="
