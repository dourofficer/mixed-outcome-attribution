#!/usr/bin/env bash
# Progress snapshot for C004 gen_ab_sft_pilot.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=assets/experiments/c004_lora_outcome_attribution/gen_ab_sft_pilot
echo "=== Markers ==="
ls -la "$OUT"/.*.done "$OUT"/.failed 2>/dev/null || echo "(no top-level markers yet)"
echo "=== Training logs (last 2 lines each) ==="
for f in "$OUT"/logs/train_*.log; do
  [[ -f "$f" ]] || continue
  echo "--- $(basename "$f") ---"
  tail -n 2 "$f" | tr '\r' '\n' | tail -n 2
done
echo "=== Score shard counts ==="
for arm in mixed_within_task pooled_matched pooled_full; do
  [[ -d "$OUT/scores/$arm" ]] || continue
  echo "[$arm]"
  wc -l "$OUT/scores/$arm"/*.jsonl 2>/dev/null || true
done
if [[ -f "$OUT/summary.md" ]]; then
  echo "=== Latest summary.md ==="
  cat "$OUT/summary.md"
fi
