#!/usr/bin/env bash
# Quick progress check for C005 prm800k_step_lora.
set -euo pipefail
OUT=assets/experiments/c005_discriminative_step_lora/prm800k_step_lora
echo "=== Markers ==="
ls -la "$OUT"/.*done "$OUT"/.*failed 2>/dev/null || true
echo "=== Training logs (last 5 lines each) ==="
for arm in pooled_survival within_task_hybrid divergence_aligned; do
  if [[ -f "$OUT/logs/train_${arm}.log" ]]; then
    echo "--- $arm ---"
    tail -n 5 "$OUT/logs/train_${arm}.log"
  fi
done
if [[ -f "$OUT/summary.md" ]]; then
  echo "=== Current summary.md ==="
  cat "$OUT/summary.md"
fi
