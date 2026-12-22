# `pooling_token_ablation` (C009 Exp 3 — Wave 2)

Holding the winning pure-agentic data curation from Exp 2 and Soft-Min MIL ($\kappa=1.0$) fixed, compares 4 step-embedding / token-pooling strategies in parallel on `4×1 H100` (`node07`) against Exp 2's `last_token` anchor:

1. `mean_all` — uniform mean over all tokens in each step span.
2. `action_only_mean` — mean strictly over agent-action tokens (`action_spans`), excluding webpage/ToolLogs/stdout dumps.
3. `action_status_mean` — mean over agent action + 1-line tool status header (`action_status_spans`), keeping page title / URL / exit code while excluding the body dump.
4. `learned_token_attn` — lightweight gated token-level attention pooling inside each step span, trained end-to-end with LoRA.

Selects the winning pooling strategy strictly on held-out `val_mixed` while reporting fair `ckpt_best_val` and `ckpt_end` tables across `Who&When HC`, `TraceElephant M1`, and `MP-Bench M1 GAIA` (including per-mistake-agent `WebSurfer` vs `Orchestrator` slices).
