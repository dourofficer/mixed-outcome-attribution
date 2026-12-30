#!/usr/bin/env bash
set -euo pipefail
OUT_ROOT="assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push"
for d in "$OUT_ROOT"/arms/*; do
  [[ -d "$d" ]] || continue
  arm="$(basename "$d")"
  state="running"
  [[ -f "$d/.done" ]] && state="DONE"
  [[ -f "$d/.failed" ]] && state="FAILED"
  ep="$(ls -1 "$d/per_trace"/ep* 2>/dev/null | sed 's/.*ep\([0-9.]*\)_.*/\1/' | sort -nu | tail -n 1 || true)"
  echo "$arm | state=$state | latest_ep=${ep:-none}"
done
