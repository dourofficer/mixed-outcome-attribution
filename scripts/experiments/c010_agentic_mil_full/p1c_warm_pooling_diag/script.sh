#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO"

HOST="$(hostname -s 2>/dev/null || hostname)"
if [[ "$HOST" == "ccdsAAI" ]]; then
  echo "ERROR: Refusing to run p1c_warm_pooling_diag on shared head node ccdsAAI. Offload CPU prepare/tests to node21 or Slurm compute nodes." >&2
  exit 1
fi

SMOKE="${SMOKE:-0}"
STAGE="${STAGE:-all}"          # prepare | train | analyze | all
SYSTEM="${SYSTEM:-both}"       # m1 | captain | both (for prepare)
ARM="${ARM:-}"                 # single arm name, or empty for all 8 arms
NPROC="${NPROC:-1}"            # 1 for single-GPU (default), 2+ for torchrun DDP

CFG="scripts/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/config.yaml"
OUT_ROOT="assets/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag"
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

if [[ "$STAGE" == "prepare" || "$STAGE" == "all" ]]; then
  PREP_MARKER="$OUT_ROOT/.prepare_${SYSTEM}.done"
  if [[ ! -f "$PREP_MARKER" ]]; then
    uv run python src/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/prepare_p1c.py \
      --config "$RESOLVED" \
      --out-dir "$OUT_ROOT" \
      --system "$SYSTEM" \
      "${SMOKE_FLAG[@]}"
    touch "$PREP_MARKER"
  else
    echo "[p1c] Skipping prepare (marker present: $PREP_MARKER)"
  fi
fi

if [[ "$STAGE" == "train" || "$STAGE" == "all" ]]; then
  if [[ -n "$ARM" ]]; then
    ARM_LIST=("$ARM")
  elif [[ "$SMOKE" == "1" ]]; then
    ARM_LIST=(m1_warm_softmin_k05 cap_warm_botk_frac_20)
  else
    ARM_LIST=(
      m1_warm_softmin_k05 m1_warm_softmin_k10 m1_warm_botk_mean_k3 m1_warm_botk_frac_20
      cap_warm_softmin_k05 cap_warm_softmin_k10 cap_warm_botk_mean_k3 cap_warm_botk_frac_20
    )
  fi
  for a in "${ARM_LIST[@]}"; do
    ARM_MARKER="$OUT_ROOT/arms/$a/.done"
    if [[ ! -f "$ARM_MARKER" ]]; then
      if [[ "$NPROC" -gt 1 ]]; then
        uv run torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
          src/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/train_p1c.py \
          --config "$RESOLVED" \
          --out-dir "$OUT_ROOT" \
          --arm "$a" \
          "${SMOKE_FLAG[@]}"
      else
        uv run python src/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/train_p1c.py \
          --config "$RESOLVED" \
          --out-dir "$OUT_ROOT" \
          --arm "$a" \
          "${SMOKE_FLAG[@]}"
      fi
      touch "$ARM_MARKER"
    else
      echo "[p1c] Skipping finished arm $a ($ARM_MARKER)"
    fi
  done
fi

if [[ "$STAGE" == "analyze" || "$STAGE" == "all" ]]; then
  uv run python src/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/analyze_p1c.py \
    --out-dir "$OUT_ROOT"
  touch "$OUT_ROOT/.analyze.done"
fi

if [[ "$STAGE" == "all" && -z "$ARM" ]]; then
  touch "$OUT_ROOT/.done"
fi
echo "[p1c] Finished STAGE=$STAGE SMOKE=$SMOKE ARM=${ARM:-ALL} NPROC=$NPROC -> $OUT_ROOT"
