#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO"

HOST="$(hostname -s 2>/dev/null || hostname)"
if [[ "$HOST" == "ccdsAAI" ]]; then
  echo "ERROR: Refusing to run p1_data_and_coldstart on shared head node ccdsAAI. Offload CPU prepare/tests to node21 or Slurm compute nodes." >&2
  exit 1
fi

SMOKE="${SMOKE:-0}"
STAGE="${STAGE:-all}"          # prepare | train | analyze | all
SYSTEM="${SYSTEM:-both}"       # m1 | captain | both (for prepare)
SKIP_MISSING="${SKIP_MISSING:-0}"
ARM="${ARM:-}"                 # single arm name, or empty for all 6 arms

CFG="scripts/experiments/c010_agentic_mil_full/p1_data_and_coldstart/config.yaml"
OUT_ROOT="assets/experiments/c010_agentic_mil_full/p1_data_and_coldstart"
if [[ "$SMOKE" == "1" ]]; then
  OUT_ROOT="${OUT_ROOT}/smoke"
fi
mkdir -p "$OUT_ROOT"
rm -f "$OUT_ROOT/.failed"
trap 'touch "$OUT_ROOT/.failed"' ERR

RESOLVED="$OUT_ROOT/config.resolved.yaml"
uv run python -m src.utils.config resolve "$CFG" --out "$OUT_ROOT"

SMOKE_FLAG=()
if [[ "$SMOKE" == "1" ]]; then
  SMOKE_FLAG=(--smoke)
fi
SKIP_FLAG=()
if [[ "$SKIP_MISSING" == "1" ]]; then
  SKIP_FLAG=(--skip-missing)
fi

if [[ "$STAGE" == "prepare" || "$STAGE" == "all" ]]; then
  PREP_MARKER="$OUT_ROOT/.prepare_${SYSTEM}.done"
  if [[ ! -f "$PREP_MARKER" ]]; then
    uv run python src/experiments/c010_agentic_mil_full/p1_data_and_coldstart/prepare_subsets.py \
      --config "$RESOLVED" \
      --out-dir "$OUT_ROOT" \
      --system "$SYSTEM" \
      "${SKIP_FLAG[@]}" \
      "${SMOKE_FLAG[@]}"
    touch "$PREP_MARKER"
  else
    echo "[p1] Skipping prepare (marker present: $PREP_MARKER)"
  fi
fi

if [[ "$STAGE" == "train" || "$STAGE" == "all" ]]; then
  if [[ -n "$ARM" ]]; then
    ARM_LIST=("$ARM")
  else
    ARM_LIST=(m1_cold_mixed m1_warm_mixed m1_cold_disjoint cap_cold_mixed cap_warm_mixed cap_cold_disjoint)
  fi
  for a in "${ARM_LIST[@]}"; do
    ARM_MARKER="$OUT_ROOT/arms/$a/.done"
    if [[ ! -f "$ARM_MARKER" ]]; then
      uv run python src/experiments/c010_agentic_mil_full/p1_data_and_coldstart/train_p1.py \
        --config "$RESOLVED" \
        --out-dir "$OUT_ROOT" \
        --arm "$a" \
        "${SMOKE_FLAG[@]}"
      touch "$ARM_MARKER"
    else
      echo "[p1] Skipping finished arm $a ($ARM_MARKER)"
    fi
  done
fi

if [[ "$STAGE" == "analyze" || "$STAGE" == "all" ]]; then
  uv run python src/experiments/c010_agentic_mil_full/p1_data_and_coldstart/analyze_p1.py \
    --out-dir "$OUT_ROOT"
  touch "$OUT_ROOT/.analyze.done"
fi

if [[ "$STAGE" == "all" && -z "$ARM" ]]; then
  touch "$OUT_ROOT/.done"
fi
echo "[p1] Finished STAGE=$STAGE SMOKE=$SMOKE ARM=${ARM:-ALL} -> $OUT_ROOT"
