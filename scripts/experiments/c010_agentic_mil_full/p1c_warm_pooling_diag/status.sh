#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${1:-assets/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag}"
echo "=== Pillar 1C Status: $OUT_ROOT ==="
for m in .prepare_both.done .prepare_m1.done .prepare_captain.done .analyze.done .done .failed; do
  [[ -f "$OUT_ROOT/$m" ]] && echo "  marker: $m"
done
for arm in m1_warm_softmin_k05 m1_warm_softmin_k10 m1_warm_botk_mean_k3 m1_warm_botk_frac_20 cap_warm_softmin_k05 cap_warm_softmin_k10 cap_warm_botk_mean_k3 cap_warm_botk_frac_20; do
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
