# `cur4_botk_mean_refine` (C009 Exp 7, Stage B)

Controlled zero-filler refinement of Wave 4a's winning clean `cur4` `sym_botk_mean` recipe (`3,201` traces, `last_token`, C005 warm-start) across 4 parallel 1-GPU arms on `node07`:

- `cur4_botk_mean_k3_bt05`: adds Same-Task Pairwise Bradley-Terry ($\lambda=0.5$) to `sym_botk_mean K=3`.
- `cur4_botk_mean_k5_bt05`: wider bottom-5 uniform mean + Pairwise BT ($\lambda=0.5$) to distribute gradient into earlier interior error steps.
- `cur4_botk_mean_k3_lr1e5`: gentler LR (`lr_lora=1e-5`, `lr_head=5e-5`) to preserve `ckpt_ep1`'s `TE-M1` peak (`0.244`) while climbing `WW-HC` and `MP-Bench`.
- `cur4_botk_mean_k3_nofinal`: symmetric `drop_final_answer_turn=True` on clean zero-filler `cur4` (after v0.2 `nofinal` set the `TE-M1` high of `0.256`).

Run unit tests: `uv run pytest src/experiments/c009_agentic_mil_v2/cur4_botk_mean_refine/tests/`
Run smoke: `SMOKE=1 ARM_NAME=cur4_botk_mean_k3_bt05 bash scripts/experiments/c009_agentic_mil_v2/cur4_botk_mean_refine/script.sh`
Run arm: `ARM_NAME=<arm> bash scripts/experiments/c009_agentic_mil_v2/cur4_botk_mean_refine/script.sh`
Aggregate: `EVAL_ONLY=1 bash scripts/experiments/c009_agentic_mil_v2/cur4_botk_mean_refine/script.sh`
