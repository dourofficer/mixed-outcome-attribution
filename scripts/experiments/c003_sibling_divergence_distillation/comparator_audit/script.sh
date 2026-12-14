#!/usr/bin/env bash
# Gate 1b: Qwen3-8B single-trace vs sibling comparator audit on mixed-task validation failures.
# Supports 2-GPU parallel execution (one dataset per GPU) when 2+ GPUs are visible, or 1-GPU sequential.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_SYNC=1

CAMPAIGN=c003_sibling_divergence_distillation
NAME=comparator_audit
SMOKE=${SMOKE:-0}
OUT=assets/experiments/$CAMPAIGN/$NAME
[[ "$SMOKE" == 1 ]] && OUT=$OUT/smoke
mkdir -p "$OUT/logs"

rm -f "$OUT/.failed" "$OUT/.done"
trap 'rc=$?; if [[ $rc -ne 0 ]]; then touch "$OUT/.failed"; fi' EXIT

uv run python -m src.utils.config resolve "scripts/experiments/$CAMPAIGN/$NAME/config.yaml" --out "$OUT"
CONFIG=$OUT/config.resolved.yaml
FLAG=""
[[ "$SMOKE" == 1 ]] && FLAG="--smoke"

if [[ -f "$OUT/.run.done" ]]; then
  echo "run: already done, skipping"
else
  NGPU=$(uv run python -c "import torch; print(torch.cuda.device_count())")
  echo "Detected $NGPU GPU(s)"
  if [[ "$NGPU" -ge 2 ]]; then
    CUDA_VISIBLE_DEVICES=0 uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run --dataset versaprm $FLAG \
      > "$OUT/logs/run_versaprm.log" 2>&1 &
    PID0=$!
    CUDA_VISIBLE_DEVICES=1 uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run --dataset prm800k $FLAG \
      > "$OUT/logs/run_prm800k.log" 2>&1 &
    PID1=$!
    wait "$PID0"
    wait "$PID1"
  else
    uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
      --config "$CONFIG" --out "$OUT" --stage run $FLAG 2>&1 | tee "$OUT/logs/run.log"
  fi
  touch "$OUT/.run.done"
fi

if [[ -f "$OUT/.score.done" ]]; then
  echo "score: already done, skipping"
else
  uv run python -m "src.experiments.$CAMPAIGN.$NAME.run" \
    --config "$CONFIG" --out "$OUT" --stage score $FLAG 2>&1 | tee "$OUT/logs/score.log"
  if [[ ! -s "$OUT/comparator_audit_val.json" ]]; then echo "missing $OUT/comparator_audit_val.json" >&2; exit 1; fi
  touch "$OUT/.score.done"
fi

touch "$OUT/.done"
echo "done -> $OUT/comparator_audit_val.json"
