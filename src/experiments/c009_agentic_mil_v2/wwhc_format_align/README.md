# `wwhc_format_align` (C009 Exp 6)

Resolves the AutoGen v0.4 (`trajectories-v2`) vs. AutoGen v0.2 (`Who&When Hand-Crafted`) structural format mismatch discovered during WW-HC error forensics (where `23/58` = `40%` of `sym_botk_mean_k3`'s `logit_drop` predictions landed on the unseen 22-char `Orchestrator (thought): Next speaker WebSurfer` step, creating a `+1.13` OOD sawtooth crash that masked real `-0.61` `WebSurfer` error signal).

- **Strictly pass/fail symmetric transform (`align.py`):** deterministically converts `trajectories-v2` (`cur4_expanded_web_balanced`) trajectories into AutoGen v0.2's 4-step-per-round layout (`Initial plan:`, 5-key `Updated Ledger:` JSON, `Orchestrator (-> <Agent>)`, `Next speaker <Agent>`, `WebSurfer` `"Here is a screenshot of"`, `Coder -> Assistant`, and symmetric `Orchestrator (termination condition)`) without ever inspecting `outcome_y` or touching any OOD eval file.
- **4 parallel 1-GPU arms (`4×1 H100`):** `v02_aug50_botk_mean_k3`, `v02_aug100_botk_mean_k3`, `v02_aug100_botk_mean_k5_bt05`, and `v02_aug100_botk_mean_k5_nofinal`, evaluated untouched on all 4 official OOD suites (`WW-HC`, `TE-GAIA`, `TE-AB`, `MP-Bench`) across `ckpt_best_val` and every end-of-epoch checkpoint (`ckpt_ep1/2/3`).

Run unit tests: `uv run pytest src/experiments/c009_agentic_mil_v2/wwhc_format_align/tests/`
Run smoke: `SMOKE=1 ARM_NAME=v02_aug50_botk_mean_k3 bash scripts/experiments/c009_agentic_mil_v2/wwhc_format_align/script.sh`
Run arm: `ARM_NAME=<arm> bash scripts/experiments/c009_agentic_mil_v2/wwhc_format_align/script.sh`
Aggregate: `EVAL_ONLY=1 bash scripts/experiments/c009_agentic_mil_v2/wwhc_format_align/script.sh`
