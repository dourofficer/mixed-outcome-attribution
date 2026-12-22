# Exp 11 (`wwhc_web_scale_push`): High-Scale Clean Web Curation (`cur7`) + `L4_compact_ledger` + `prefix_horizon_bt` Sweep

Directly targets **`WW-HC` (`≥35%` Top-1)** while preserving `TE-M1` and `MP-Bench` gains under pure outcome-only MIL (`0` step labels, `0` reranking):

1. **`cur7_web_scale_clean`:** Recovers full unique `WebSurfer` failure diversity that `cur6_uniq` dropped (keeping all clean non-timeout web-hybrid failures across `dsqa`, `fanoutqa`, `frames`, `webwalkerqa`, `taskcraft`, soft-capped to control source skew without discarding hundreds of web fails, paired with exact length-matched passes and `≤14%` matched solvable-mixed long traces — zero duplication, zero `math`, zero `<6` step trivia, zero harness/give-up/label noise, zero leakage).
2. **`L4_compact_ledger` + `max_seq_len=24576`:** Compacts verbose AutoGen v0.2 JSON boilerplate in `Updated Ledger:` turns into concise natural prose (preserving all decisions and exact original indices, `n=58` unchanged) while expanding training context to `24k` to close `WW-HC`'s `len > 50` truncation cliff (`43.8% -> 13.0%`).
3. **Algorithmic push (no `pass_var`, no `2×` dup):** Builds directly on Stage C's winning `sym_botk_mean + prefix_horizon_bt`, sweeping `λ ∈ {0.25, 0.50}`, `K ∈ {2, 3}`, and mild `logit_l2=5e-4` (to lift `prob_drop` alongside `logit_drop`).
