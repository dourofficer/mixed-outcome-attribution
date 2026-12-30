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
STAGGER_S="${STAGGER_S:-0}"
MAX_RETRIES="${MAX_RETRIES:-3}"
OUT_ROOT="assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push"
CFG="scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/config_scaled.yaml"
ARM_DIR="$OUT_ROOT/arms/$ARM"
mkdir -p "$ARM_DIR"
rm -f "$ARM_DIR/.failed"

if [[ "$STAGGER_S" -gt 0 ]]; then
  echo "[p1e_scaled] Staggering $ARM startup by ${STAGGER_S}s to avoid concurrent FD spikes on $HOST"
  sleep "$STAGGER_S"
fi

RESOLVED="$ARM_DIR/config.resolved.yaml"
for try in 1 2 3; do
  if uv run python -m src.utils.config resolve "$CFG" --out "$ARM_DIR"; then
    break
  fi
  echo "[p1e_scaled] config resolve failed (try $try), retrying in 15s..." >&2
  sleep 15
done

ARM_MARKER="$ARM_DIR/.done"
if [[ -f "$ARM_MARKER" ]]; then
  echo "[p1e_scaled] Skipping finished arm $ARM ($ARM_MARKER)"
  exit 0
fi

attempt=1
while [[ "$attempt" -le "$MAX_RETRIES" ]]; do
  echo "[p1e_scaled] Starting $ARM on $HOST (attempt $attempt/$MAX_RETRIES)"
  set +e
  uv run python src/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/train_p1e.py \
    --config "$RESOLVED" \
    --out-dir "$OUT_ROOT" \
    --arm "$ARM"
  rc=$?
  set -e
  if [[ "$rc" -eq 0 ]]; then
    touch "$ARM_MARKER" "$OUT_ROOT/.train_${ARM}.done"
    echo "[p1e_scaled] Finished ARM=$ARM -> $ARM_DIR"
    exit 0
  fi
  echo "[p1e_scaled] ARM=$ARM exited with rc=$rc on attempt $attempt/$MAX_RETRIES" >&2
  if [[ "$attempt" -lt "$MAX_RETRIES" ]]; then
    echo "[p1e_scaled] Sleeping 30s before automatic resume retry..." >&2
    sleep 30
  fi
  attempt=$((attempt + 1))
done

touch "$ARM_DIR/.failed"
echo "[p1e_scaled] ERROR: ARM=$ARM failed after $MAX_RETRIES attempts" >&2
exit 1
