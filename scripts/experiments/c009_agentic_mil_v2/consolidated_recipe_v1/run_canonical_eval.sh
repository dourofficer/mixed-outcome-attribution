#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

HOST="$(hostname -s || true)"
if [ "$HOST" = "ccdsAAI" ]; then
  echo "[consolidated_recipe_v1] ERROR: Refusing to run directly on head node ccdsAAI." >&2
  exit 1
fi

EXTRA_ARGS=()
if [ -n "${ARMS:-}" ]; then
  EXTRA_ARGS+=(--arms "${ARMS}")
fi

uv run python -m src.experiments.c009_agentic_mil_v2.consolidated_recipe_v1.eval_canonical \
  --mode "${MODE}" \
  --out "${OUT_JSON}" \
  "${EXTRA_ARGS[@]}"
