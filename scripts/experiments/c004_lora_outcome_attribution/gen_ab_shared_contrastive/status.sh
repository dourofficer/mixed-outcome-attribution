#!/usr/bin/env bash
set -euo pipefail
OUT=assets/experiments/c004_lora_outcome_attribution/gen_ab_shared_contrastive
echo "=== Markers ==="
ls -la "$OUT"/.??* "$OUT"/adapters/*/.*.done "$OUT"/cache/.*.done "$OUT"/scores/*/.*.done 2>/dev/null || true
echo "=== Slurm queue ==="
squeue -u "$USER" -o "%.10i %.10P %.16j %.8T %.10M %.12R" 2>/dev/null || true
echo "=== Recent logs ==="
for f in "$OUT"/logs/*.log; do
  [[ -f "$f" ]] || continue
  echo "--- $(basename "$f") ---"
  tail -n 3 "$f" | tr '\r' '\n' | tail -n 3
done
if [[ -f "$OUT/summary.md" ]]; then
  echo "=== Latest summary.md (first 25 lines) ==="
  head -n 25 "$OUT/summary.md"
fi
