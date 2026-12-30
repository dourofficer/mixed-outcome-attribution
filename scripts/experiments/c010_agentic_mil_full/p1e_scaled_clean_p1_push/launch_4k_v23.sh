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
  echo "ERROR: Refusing to run on shared head node ccdsAAI." >&2
  exit 1
fi

ARM="${ARM:?ARM must be set}"
SMOKE="${SMOKE:-0}"
NPROC="${NPROC:-${NUM_GPUS:-1}}"
STAGGER_S="${STAGGER_S:-0}"
MAX_RETRIES="${MAX_RETRIES:-3}"
OUT_ROOT="assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push"
if [[ "$SMOKE" == "1" ]]; then
  OUT_ROOT="${OUT_ROOT}/smoke_4k_v23"
fi
CFG="scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/config_4k_v23.yaml"
ARM_DIR="$OUT_ROOT/arms_v23/$ARM"
mkdir -p "$ARM_DIR"
rm -f "$ARM_DIR/.failed"

RUNTIME_CACHE="$HOME/.cache/p1e_v23_runtime/${HOST}/${ARM}"
export TMPDIR="$RUNTIME_CACHE/tmp"
export TORCHINDUCTOR_CACHE_DIR="$RUNTIME_CACHE/inductor"
export TRITON_CACHE_DIR="$RUNTIME_CACHE/triton"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

SMOKE_FLAG=()
if [[ "$SMOKE" == "1" ]]; then
  SMOKE_FLAG=(--smoke)
fi

if [[ "$STAGGER_S" -gt 0 ]]; then
  echo "[p1e_4k_v23] Staggering $ARM startup by ${STAGGER_S}s to avoid concurrent FD spikes on $HOST"
  sleep "$STAGGER_S"
fi

RESOLVED="$ARM_DIR/config.resolved.yaml"
for try in 1 2 3; do
  if uv run python -m src.utils.config resolve "$CFG" --out "$ARM_DIR"; then
    break
  fi
  echo "[p1e_4k_v23] config resolve failed (try $try), retrying in 15s..." >&2
  sleep 15
done

ARM_MARKER="$ARM_DIR/.done"
if [[ -f "$ARM_MARKER" ]]; then
  echo "[p1e_4k_v23] Skipping finished arm $ARM ($ARM_MARKER)"
  exit 0
fi

attempt=1
while [[ "$attempt" -le "$MAX_RETRIES" ]]; do
  echo "[p1e_4k_v23] Starting $ARM on $HOST (NPROC=$NPROC SMOKE=$SMOKE attempt $attempt/$MAX_RETRIES)"
  set +e
  if [[ "$NPROC" -gt 1 ]]; then
    uv run torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
      src/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/train_p1e.py \
      --config "$RESOLVED" \
      --out-dir "$OUT_ROOT" \
      --arm "$ARM" \
      "${SMOKE_FLAG[@]}"
  else
    uv run python src/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/train_p1e.py \
      --config "$RESOLVED" \
      --out-dir "$OUT_ROOT" \
      --arm "$ARM" \
      "${SMOKE_FLAG[@]}"
  fi
  rc=$?
  set -e
  if [[ "$rc" -eq 0 ]]; then
    touch "$ARM_MARKER" "$OUT_ROOT/.train_v23_${ARM}.done"
    echo "[p1e_4k_v23] Finished ARM=$ARM -> $ARM_DIR"
    exit 0
  fi
  echo "[p1e_4k_v23] ARM=$ARM exited with rc=$rc on attempt $attempt/$MAX_RETRIES" >&2
  if [[ "$attempt" -lt "$MAX_RETRIES" ]]; then
    echo "[p1e_4k_v23] Sleeping 30s before automatic resume retry..." >&2
    sleep 30
  fi
  attempt=$((attempt + 1))
done

touch "$ARM_DIR/.failed"
echo "[p1e_4k_v23] ERROR: ARM=$ARM failed after $MAX_RETRIES attempts" >&2
exit 1
