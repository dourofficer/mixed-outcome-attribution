# C009 Exp 15: `cur5_last_token_robust_v1`

## Purpose

Following `Exp 14` (`consolidated_recipe_v1`), which cleanly ruled out `action_plus_step_last` pooling under rigorous interior `MP-Bench` and controlled `cur5`/`cur6` pairs (`last_token` beat `action_plus_step_last` by `+5` to `+10.5` pts on `WW-HC`, `TE-M1`, and `MP-Bench interior_step_auroc`), this experiment locks plain **`last_token`** + **`sym_botk_mean K=3`** + **`prefix_horizon_bt=0.25`** (`max_seq_len=16384`, exact `Exp 8` anchor setup) and tests two questions:

1. **Multi-seed reliability of `[RESEARCHER]`'s `cur5` anchor (`ep3 + logit_drop`):** Run 2 new seeds (`s2=20261219`, `s3=20261220`) of exact `cur5_max_clean_balanced.jsonl` (`4,393` traces) to establish an exact 3-seed mean ± std alongside `Exp 8` (`s1=20261218`).
2. **Does surgically cleaned `cur5clean_balanced.jsonl` (`2,982` traces, `505` mixed tasks, `0` stale-2026 `fanoutqa`/crashes/give-ups/`math`, exact `source=0.500`, `timeout=0.495`, `len=0.489`) beat `cur5` under `last_token`?** Run 2 seeds (`s1=20261218`, `s2=20261219`) under identical `last_token` + `sym_botk_mean K=3` + `prefix_horizon_bt=0.25` settings to test whether removing `cur5`'s label noise combines `cur5`'s `WW-HC`/`TE-M1` peak with `cur6`'s `0.73` rigorous `MP-Bench` step calibration.

## Running

```bash
SMOKE=1 ARM_NAME=cur5clean_last_prefbt025_s1 bash scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/script.sh
ARM_NAME=cur5_last_prefbt025_s2 bash scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/script.sh
EVAL_ONLY=1 bash scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/script.sh
OUT_JSON=assets/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/canonical_eval.json bash scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/run_canonical_eval.sh
```
