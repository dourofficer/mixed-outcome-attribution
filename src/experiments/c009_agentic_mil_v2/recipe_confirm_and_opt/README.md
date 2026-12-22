# `recipe_confirm_and_opt` (C009 Exp 5 — Wave 4)

Combines C009's winning data scaling (`cur4_expanded_web_balanced`, `3,201` traces, `95.9%` web-hybrid, `Len-Only AUROC 0.519` from Exp 2), winning step representation (`last_token`, `drop_final_answer_turn=False` from Exp 3), and winning symmetric MIL aggregators (`sym_botk_softmin_k5`, `sym_botk_mean_k3`, and Same-Task Pairwise BT `λ=0.5` from Exp 4).

- **Wave 4a (`4×1 H100`):** `cur4_botk_softmin_k5`, `cur4_botk_mean_k3`, `cur4_botk_softmin_k5_bt05`, and `cur4_botk_softmin_k5_cold` (cold-start vs. C005 math warm-start control).
- **Wave 4b (`4×1 H100`):** multi-seed confirmation (`seed2`, `seed3`) of the Wave 4a val-selected winner plus targeted follow-up arms, aggregated with `mean ± std` and full per-readout / per-agent / `within1_top1` diagnostics against Exp 2 (`cur4_softmin_k10`) and Exp 4 (`cur2_botk_softmin_k5`) anchors.

Run smoke: `SMOKE=1 ARM_NAME=cur4_botk_softmin_k5_cold bash scripts/experiments/c009_agentic_mil_v2/recipe_confirm_and_opt/script.sh`
Run arm: `ARM_NAME=<arm> bash scripts/experiments/c009_agentic_mil_v2/recipe_confirm_and_opt/script.sh`
Aggregate: `EVAL_ONLY=1 bash scripts/experiments/c009_agentic_mil_v2/recipe_confirm_and_opt/script.sh`
