# C009 Exp 13: `engineering_refinements_v1`

## Goal

Unify all three benchmarks (`WW-HC`, `TE-M1`, `MP-Bench`) under ONE single checkpoint + ONE single simple readout by combining:
1. **`cur9_clean_web_scaled` (`~2,900–3,200` unique clean traces, `~30k+` WebSurfer steps):** preserves `cur8`'s `506` stale-2026 `fanoutqa` removal + full clean mixed core + exact `timeout_only_auroc=0.500` + tight source/length balance, while raising the non-mixed per-task cap from `1 -> 2` to restore `+60%` `WebSurfer` scale over `cur8` without `cur5`/`cur7`'s `8×` prompt memorization.
2. **Bug-fixed `action_plus_step_last` token pooling:** averages the hidden state at the end of the agent's action/query (`action_char_end`, now fixed for `WW-HC` `"  Here is a screenshot of"`) with the step-last token so `WebSurfer` decisions aren't drowned by 384 tokens of webpage text.
3. **Training-only terminal-step pool masking (`mask_last_step_in_train_pool=True`):** keeps `steps[-1]` (`## ANSWER`) 100% visible in context and scorable at eval, while masking ONLY `steps[-1]` out of the training MIL bag pool (`0..T-2`) so full-bag BCE cannot build the `+5.37` `TE-M1` terminal cliff.

## 2×2 Factorial Arms (`sym_botk_mean K=3` + `prefix_horizon_bt λ=0.25` + `max_seq_len=24576`)
1. `cur9_last_prefbt025` — clean `cur9` web-scale anchor (`last_token`)
2. `cur9_actlast_prefbt025` — bug-fixed `action_plus_step_last` pooling
3. `cur9_last_maskterm_prefbt025` — training-only terminal-step pool masking
4. `cur9_actlast_maskterm_l2` — full unified engineering stack (`action_plus_step_last` + `mask_last_step_in_train_pool` + mild `logit_l2=5e-4`, `pass_var=0.0`)
