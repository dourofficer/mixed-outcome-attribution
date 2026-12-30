#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${1:-assets/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling}"
echo "=== Pillar 1D Status: $OUT_ROOT ==="
for m in .analyze.done .done .failed; do
  [[ -f "$OUT_ROOT/$m" ]] && echo "  marker: $m"
done
for arm in m1_warm_dual_notail_sm05 m1_warm_dual_notail_cvar35 cap_warm_dual_notail_sm05 cap_warm_dual_notail_cvar35; do
  d="$OUT_ROOT/arms/$arm"
  if [[ -f "$d/.done" ]]; then
    st="DONE"
  elif [[ -f "$d/.failed" ]]; then
    st="FAILED"
  elif [[ -f "$d/eval_history.json" ]]; then
    st="RUNNING"
  else
    st="PENDING"
  fi
  n_eval=0
  if [[ -f "$d/eval_history.json" ]]; then
    n_eval="$(grep -c '"tag":' "$d/eval_history.json" || true)"
  fi
  printf "  %-28s %-8s evals=%s\n" "$arm" "$st" "$n_eval"
done
