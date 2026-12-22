# C009 Exp 14: `consolidated_recipe_v1`

Consolidates every verified pure-MIL winner from Exp 1–13 into **one single recipe** on our fixed architecture (`Qwen3.5-9B` bf16 + LoRA `r=16, alpha=32` + linear `StepValueHead`, no `StepBiTransformer`, no reranking) targeting strong unified performance across `WW-HC`, `TE-M1`, and `MP-Bench` from one checkpoint and one simple readout.

## Four Pillars Consolidated

1. **Data curation (`cur10_consolidated`):** Strictly enforces `source_only_auroc = 0.500`, `timeout_only_auroc = 0.500`, and `len_only_auroc ~ 0.50` (the zero-shortcut discipline of `cur6_uniq`) while dropping `506` stale-2026 `fanoutqa` false negatives and capping non-mixed tasks at `max 2` unique traces (the anti-memorization discipline of `cur8`/`cur9`), keeping the full clean same-timeout mixed core first.
2. **Feature extraction (`action_plus_step_last`):** Unanimous 4-for-4 winner over `last_token` across all three benchmarks in Exp 13.
3. **Shortcut-resistant MIL (`sym_botk_mean K=3` + interior `prefix_horizon_bt`):** Full-bag BCE keeps `steps[-1]` visible (`mask_last_step_in_train_pool=False`), while `prefix_horizon_bt` (`prefix_horizon_trim_last=True`) contrasts same-task pass/fail siblings strictly on interior shared horizons $H = \min(T^+, T^-) - 1$. Four arms ablate $\lambda \in \{0.25, 0.50\}$, mild `logit_l2=5e-4`, and a direct `cur6_uniq + action_plus_step_last` control.
4. **Canonical Magentic-One v0.4 3-benchmark alignment (`src/utils/magentic_align.py`):** Exact `L3` on `WW-HC` + `ToolCalls`/`ToolLogs` deduplication & progress-ledger JSON unwrapping (`fix_te_role=True`) on `TE-M1` + harness-footer/role/`## ANSWER` alignment on `MP-Bench`, always reported alongside untouched `L0_raw`.
