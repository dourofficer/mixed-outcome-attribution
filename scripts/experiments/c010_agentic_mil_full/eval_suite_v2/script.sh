#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO_ROOT"

# Hostname guard: refuse heavy tokenization / eval workloads directly on shared login node ccdsAAI
HOST_SHORT="$(hostname -s)"
if [[ "$HOST_SHORT" == "ccdsAAI" && "${ALLOW_HEAD_NODE:-0}" != "1" ]]; then
  echo "ERROR: Refusing to run eval_suite_v2 directly on login node ccdsAAI. Offload to node21 or a Slurm compute node." >&2
  exit 2
fi

export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SMOKE="${SMOKE:-0}"
RUN_STAGE0_GPU="${RUN_STAGE0_GPU:-0}"
BASE_OUT="assets/experiments/c010_agentic_mil_full/eval_suite_v2"
OUT_DIR="$BASE_OUT"
SMOKE_FLAG=""
if [[ "$SMOKE" == "1" ]]; then
  OUT_DIR="$BASE_OUT/smoke"
  SMOKE_FLAG="--smoke"
fi

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR/.failed"
trap 'touch "$OUT_DIR/.failed"' ERR

CFG_IN="scripts/experiments/c010_agentic_mil_full/eval_suite_v2/config.yaml"
CFG_RES="$OUT_DIR/config.resolved.yaml"
uv run python -m src.utils.config resolve "$CFG_IN" --out "$OUT_DIR"

if [[ ! -f "$OUT_DIR/.prepare.done" ]]; then
  uv run python src/experiments/c010_agentic_mil_full/eval_suite_v2/build_and_eval.py \
    --config "$CFG_RES" \
    --out-dir "$OUT_DIR" \
    --stage prepare \
    $SMOKE_FLAG
fi

if [[ "$RUN_STAGE0_GPU" == "1" && ! -f "$OUT_DIR/.stage0_eval.done" ]]; then
  uv run python src/experiments/c010_agentic_mil_full/eval_suite_v2/build_and_eval.py \
    --config "$CFG_RES" \
    --out-dir "$OUT_DIR" \
    --stage stage0_eval \
    $SMOKE_FLAG
fi

if [[ "$RUN_STAGE0_GPU" == "1" ]]; then
  [[ -f "$OUT_DIR/.prepare.done" && -f "$OUT_DIR/.stage0_eval.done" ]] && touch "$OUT_DIR/.done"
else
  [[ -f "$OUT_DIR/.prepare.done" ]] && touch "$OUT_DIR/.done"
fi
echo "eval_suite_v2 finished cleanly -> $OUT_DIR"
