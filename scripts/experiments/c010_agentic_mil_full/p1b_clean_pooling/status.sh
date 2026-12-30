#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${1:-assets/experiments/c010_agentic_mil_full/p1b_clean_pooling}"
echo "=== Pillar 1B Status: $OUT_ROOT ==="
for m in .prepare_both.done .prepare_m1.done .prepare_captain.done .analyze.done .done .failed; do
  [[ -f "$OUT_ROOT/$m" ]] && echo "  marker: $m"
done
for arm in m1_softmin_k05 m1_softmin_k10 m1_per_prefix_bce m1_hybrid_k05_prefix cap_softmin_k05 cap_softmin_k10 cap_per_prefix_bce cap_hybrid_k05_prefix; do
  d="$OUT_ROOT/arms/$arm"
  if [[ -f "$d/.done" ]]; then
    st="DONE"
  elif [[ -f "$d/eval_history.json" ]]; then
    st="RUNNING"
  else
    st="PENDING"
  fi
  n_eval=0
  if [[ -f "$d/eval_history.json" ]]; then
    n_eval="$(grep -c '"tag":' "$d/eval_history.json" || true)"
  fi
  printf "  %-24s %-8s evals=%s\n" "$arm" "$st" "$n_eval"
done
