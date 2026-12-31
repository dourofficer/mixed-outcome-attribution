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
  echo "ERROR: Refusing to run p234_method_design on shared head node ccdsAAI. Offload CPU tests/analyze to node21 or GPU runs to node06." >&2
  exit 1
fi

RUNTIME_CACHE="$HOME/.cache/p234_runtime/${HOST}"
export TMPDIR="$RUNTIME_CACHE/tmp"
export TORCHINDUCTOR_CACHE_DIR="$RUNTIME_CACHE/inductor"
export TRITON_CACHE_DIR="$RUNTIME_CACHE/triton"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

SMOKE="${SMOKE:-0}"
STAGE="${STAGE:-all}"          # train | analyze | all
ARM="${ARM:-}"
NPROC="${NPROC:-1}"

CFG="scripts/experiments/c010_agentic_mil_full/p234_method_design/config.yaml"
OUT_ROOT="assets/experiments/c010_agentic_mil_full/p234_method_design"
if [[ "$SMOKE" == "1" ]]; then
  OUT_ROOT="${OUT_ROOT}/smoke"
fi
mkdir -p "$OUT_ROOT"
rm -f "$OUT_ROOT/.failed"
trap 'touch "$OUT_ROOT/.failed"' ERR

RESOLVED="$OUT_ROOT/config.resolved.yaml"
if [[ ! -f "$RESOLVED" ]]; then
  TMP_RESOLVE_DIR="$OUT_ROOT/.resolve_tmp_$$"
  mkdir -p "$TMP_RESOLVE_DIR"
  uv run python -m src.utils.config resolve "$CFG" --out "$TMP_RESOLVE_DIR"
  mv -f "$TMP_RESOLVE_DIR/config.resolved.yaml" "$RESOLVED"
  rmdir "$TMP_RESOLVE_DIR" || true
fi

SMOKE_FLAG=()
if [[ "$SMOKE" == "1" ]]; then
  SMOKE_FLAG=(--smoke)
fi

if [[ "$STAGE" == "train" || "$STAGE" == "all" ]]; then
  if [[ -n "$ARM" ]]; then
    ARM_LIST=("$ARM")
  elif [[ "$SMOKE" == "1" ]]; then
    ARM_LIST=(cap_v24_lookw2_sm10_pref25 m1_v24_lookw2_sm10_pref25)
  else
    ARM_LIST=(
      m1_v24_causal_sm10
      m1_v24_lookw2_sm10
      m1_v24_causal_sm10_pref25
      m1_v24_lookw2_sm10_pref25
      cap_v24_causal_sm10
      cap_v24_lookw2_sm10
      cap_v24_causal_sm10_pref25
      cap_v24_lookw2_sm10_pref25
    )
  fi

  for a in "${ARM_LIST[@]}"; do
    ARM_MARKER="$OUT_ROOT/.train_${a}.done"
    ARM_DIR_MARKER="$OUT_ROOT/arms/$a/.done"
    if [[ ! -f "$ARM_MARKER" && ! -f "$ARM_DIR_MARKER" ]]; then
      if [[ "$NPROC" -gt 1 ]]; then
        uv run torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
          src/experiments/c010_agentic_mil_full/p234_method_design/train_p234.py \
          --config "$RESOLVED" \
          --out-dir "$OUT_ROOT" \
          --arm "$a" \
          "${SMOKE_FLAG[@]}"
      else
        uv run python src/experiments/c010_agentic_mil_full/p234_method_design/train_p234.py \
          --config "$RESOLVED" \
          --out-dir "$OUT_ROOT" \
          --arm "$a" \
          "${SMOKE_FLAG[@]}"
      fi
      touch "$ARM_MARKER" "$ARM_DIR_MARKER"
    else
      echo "[p234] Skipping finished arm $a ($ARM_DIR_MARKER)"
    fi
  done
fi

if [[ "$STAGE" == "analyze" || "$STAGE" == "all" ]]; then
  uv run python src/experiments/c010_agentic_mil_full/p234_method_design/analyze_p234.py \
    --out-dir "$OUT_ROOT"
  touch "$OUT_ROOT/.analyze.done"
fi

if [[ "$STAGE" == "all" && -z "$ARM" ]]; then
  touch "$OUT_ROOT/.done"
fi
echo "[p234] Finished STAGE=$STAGE SMOKE=$SMOKE ARM=${ARM:-ALL} NPROC=$NPROC -> $OUT_ROOT"
