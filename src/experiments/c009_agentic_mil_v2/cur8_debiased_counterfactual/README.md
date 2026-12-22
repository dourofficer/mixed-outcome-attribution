# C009 Exp 12: `cur8_debiased_counterfactual`

## Goal

Fix the four data-level shortcuts exposed by our forensic audit of `cur5`, `cur6`, and `cur7` while staying 100% pure outcome-only MIL (zero step labels, zero reranking):
1. Remove `fanoutqa` stale-2024-gold temporal false negatives (`"2026"` in `steps[-1]`, `407:49 = 8.3:1` fail:pass skew).
2. Recover 100% of clean solvable mixed tasks (`~500` tasks) with exact `1:1` pass:fail pairing within each task (`~55–60%` mixed share, `prompt_ONLY = 0.500` by construction).
3. Enforce strict `max 1 trace per non-mixed task` (eliminating `501` multi-rollout duplicate prompts that drove `prompt_ONLY = 0.829`).
4. Jointly match non-mixed `(source, is_timeout, n_steps, last_step_len, has_coder)` to slash `last1_ONLY` (`0.844`), `last_step_len` (`0.333`), and `Coder` role bias (`-3.4` logits), paired with interior `prefix_horizon_bt` (`H = min(len_p, len_f) - 1`) and a 1-arm symmetric `25%` `Updated Ledger` JSON exposure ablation (zero filler turns) targeting `WW-HC` `Orchestrator` (`1/19 -> ...`).

## Layout

- `build_cur8.py`: Builds `cur8_debiased_counterfactual.jsonl` + full shortcut-audited `cur8_manifest.json` (including TF-IDF `prompt_ONLY` & `last1_ONLY` CV AUROCs).
- `ledger_exposure.py`: Symmetric `25%` `Updated Ledger: {...}` JSON schema exposure for `Orchestrator` progress/routing steps (zero `"Next speaker"` filler turns), writing `cur8_debiased_ledger25.jsonl`.
- `run.py`: Launches 1-GPU arms and aggregates `ckpt_ep1/2/3/best_val` across raw and filler-stripped `WW-HC`, `TE-M1`, and `MP-Bench`.
- `tests/test_cur8.py`: Unit tests for stale-2026 filtering, exact 1-per-nonmixed-task cap, symmetric ledger exposure invariants, and config resolution.
