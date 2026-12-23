#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"
cd "$ROOT"

export UV_NO_SYNC=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"

HOST="$(hostname -s || true)"
if [ "$HOST" = "ccdsAAI" ]; then
  echo "[mean_mil:eval_canonical] ERROR: Refusing to run directly on head node ccdsAAI." >&2
  exit 1
fi

OUT_DIR="assets/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil"
CKPT_DIR="$OUT_DIR/cur5_mean_prefix_bt025_s1/checkpoints"
DONE_FILE="$OUT_DIR/.canonical_eval.done"
FAIL_FILE="$OUT_DIR/.canonical_eval.failed"

if [ -f "$DONE_FILE" ]; then
  echo "[mean_mil:eval_canonical] $DONE_FILE already exists, exiting cleanly."
  exit 0
fi
rm -f "$FAIL_FILE"
trap 'date -Iseconds > "$FAIL_FILE"' ERR

uv run python -m src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.mean_mil.eval_canonical \
  --ckpt-dir "$CKPT_DIR" \
  --out "$OUT_DIR/canonical_eval.json" \
  --ckpts "ckpt_ep3,ckpt_best_val,ckpt_ep1,ckpt_ep2" \
  --extra-ckpt "cur5_botk_mean_k3_no_bt__ckpt_ep3=sym_botk_mean=assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_botk_mean_k3/checkpoints/ckpt_ep3.pt" \
  --extra-ckpt "cur5_botk_mean_k3_no_bt__ckpt_best_val=sym_botk_mean=assets/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_botk_mean_k3/checkpoints/ckpt_best_val.pt"

uv run python -m src.experiments.c009_agentic_mil_v2.report_baselines_and_mean_mil_v1.mean_mil.scan_figure_candidates \
  --mean-scores-dir "$OUT_DIR/cur5_mean_prefix_bt025_s1/scores" \
  --out "$OUT_DIR/figure_candidates.json"

date -Iseconds > "$DONE_FILE"
echo "=== [mean_mil:eval_canonical] COMPLETE -> $OUT_DIR/canonical_eval.json & figure_candidates.json ==="
