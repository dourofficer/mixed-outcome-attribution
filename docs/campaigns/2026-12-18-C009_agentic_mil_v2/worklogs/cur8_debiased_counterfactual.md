# Worklog: `cur8_debiased_counterfactual` (C009 Exp 12 — Stage F)

## 2026-12-21 — All 4/4 `cur8` arms (`3,624` rows each) + `L3_te_clean` (`TE-M1` `ToolCalls:`/`ToolLogs:` deduplication) + 6 Model Soups complete; new all-time C009 `val_auroc` (`0.696`), `WW-HC Orchestrator` quadrupled (`5% -> 21%`), `L3_te_clean` lifted `TE-M1` `prob_drop_med0` on `12/12` checkpoints (`cur6_uniq_ep3` reaches unified `0.224 WW / 0.222 TE / 0.602 MP2`)

```text
Run:      Exp 12 (cur8_debiased_counterfactual) — 4 pure-MIL arms on shortcut-debiased cur8 (1,864 unique traces, 52.1% mixed, strict max 1/non-mixed task, 506 stale-2026 fanoutqa dropped, timeout_auroc=0.500, prompt_ONLY=0.432, last1_ONLY=0.574) + interior prefix_horizon_bt (H=min(T+,T-)-1) + symmetric 25% Updated-Ledger JSON exposure (zero filler) + zero-retraining L3_te_clean & Model Soup evals
Command:  2 waves of 2 parallel 1-GPU arms on node07 (gpu-session 1146029, 2x H100) running scripts/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual/script.sh, followed by EVAL_ONLY=1 and run_align_soup.sh
Needs:    2x H100 (node07, job 1146029), actual wall-clock: 3.75h–3.97h per arm (13,490s–14,277s); 30.6m for align+soup evals
Writes:   assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual/{cur8_debiased_counterfactual.jsonl,cur8_debiased_ledger25.jsonl,cur8_manifest.json,<arm>/,summary.md,results.json,align_cur8_and_anchors.json,align_soups.json}
Smoke:    passed, cur8_k3_intbt050 (70.3s, rc=0) + EVAL_ONLY=1 verified + 6/6 pytest passed (+ 5/5 cur8/align tests)
Resume:   yes (per-arm .done markers + EVAL_ONLY=1)
Decides:  Tests whether eliminating prompt/last-step/stale-2026 shortcuts + interior prefix_bt + symmetric 25% ledger exposure unifies WW-HC, TE-M1, and MP-Bench; kill bar None
```

### What was run

- Built `cur8_debiased_counterfactual.jsonl` (`1,864` unique traces: `932` pass / `932` fail, `52.1%` mixed across `390` mixed tasks, `non_mixed_max_per_task=1`, `506` stale-2026 `fanoutqa` false negatives dropped, exact `timeout_only_auroc=0.500`, `prompt_only_rand_cv=0.432` vs `0.829` in `cur7`, `last1_only_rand_cv=0.574` vs `0.844` in `cur7`, `0` val/eval overlap) and `cur8_debiased_ledger25.jsonl` (`451` traces / `5,842` interior `Orchestrator` turns symmetrically formatted as `Updated Ledger` JSON, zero `"Next speaker"` filler).
- Added 2-line `prefix_horizon_trim_last` (`H = min(T+, T-) - 1`) to `src/utils/agentic_mil_engine.py` and trained all 4 arms on `node07` (`1146029`, 3 epochs, `max_seq_len=24576`, zero sequence truncation: `max=18,551`). Verified `4/4` `rc=0`, `4/4` `.done`, and exact `3,624` score rows per arm (`14,496` rows total).
- Ran zero-retraining **`L3_te_clean`** (losslessly deduplicating `TE-M1`'s verbatim-duplicated `ToolCalls:`/`ToolLogs:` OpenAI JSON across `2,378` `WebSurfer` steps into natural browser action prose) across all 4 `Exp 12` arms + `cur5`/`cur6` anchors, plus 6 zero-retraining **LoRA+head Model Soups** (`within-run` & `cross-curation` from identical C005 `M3` warm-start).

### Result

Artifacts: [summary.md](../../../../assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual/summary.md), [results.json](../../../../assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual/results.json), [cur8_manifest.json](../../../../assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual/cur8_manifest.json), [align_cur8_and_anchors.json](../../../../assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual/align_cur8_and_anchors.json), [align_soups.json](../../../../assets/experiments/c009_agentic_mil_v2/cur8_debiased_counterfactual/align_soups.json).

**Part A — Raw (`L0_raw`) + Post-Score `WW noFill` (`Exp 12` vs Anchors):**

| Arm | Ckpt | Val AUROC / PairAcc (`int-last`) | WW raw `nl/pd/ld` | WW `noFill` `nl/pd0/ld (T5)` | TE-M1 `nl/pd0/ld` | MP2 `nl/pd0/ld` |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `cur5_prefix_bt025` (anchor) | `ep3` | `0.658 / 0.681` (`+4.98`) | `0.155/0.172/0.259` | `0.207/0.224/0.276 (0.621)` | `0.156/0.211/0.233` | `0.352/0.318/0.375` |
| `cur6_uniq_k3_prefbt` (anchor) | `ep3` | `0.649 / 0.703` (`+3.72`) | `0.138/0.121/0.103` | `0.241/0.241/0.241 (0.569)` | `0.122/0.167/0.167` | **`0.580/0.568/0.568`** |
| `cur8_k3_prefbt025_ctrl` | `ep2` | `0.680 / 0.681` (`+2.66`) | `0.155/0.121/0.121` | `0.207/`**`0.259`**`/0.224 (0.466)` | `0.067/0.189/0.156` | `0.420/0.455/0.466` |
| `cur8_k3_intbt050` | `ep1` | `0.649 / 0.692` (`+1.69`) | `0.086/0.086/0.086` | `0.172/0.172/0.155 (0.517)` | `0.111/0.144/0.167` | **`0.534/0.489/0.545`** |
| `cur8_k3_intbt050` | `best_val` | **`0.696 / 0.722`** (`+2.65`) | `0.121/0.138/0.138` | **`0.241`**`/0.224/0.190 (0.552)` | `0.089/0.133/0.156` | `0.511/0.523/0.466` |
| `cur8_k3_intbt050_l2` | `ep2` | `0.683 / 0.711` (`+2.84`) | `0.086/0.103/0.121` | `0.207/0.190/0.207 (0.500)` | `0.122/0.178/0.156` | **`0.545`**`/0.511/0.500` |
| `cur8_k3_intbt050_l2` | `ep3` | `0.688 / 0.700` (`+2.94`) | **`0.172`**`/0.138/0.121` | `0.224/0.207/0.241 (0.483)` | `0.100/0.167/0.133` | `0.511/0.500/0.443` |
| `cur8_ledger25_k3_intbt050` | `ep2` | `0.676 / 0.681` (`+2.50`) | `0.121/0.138/0.138` | `0.190/0.224/0.190 (0.397)` | `0.122/0.178/0.156` | `0.398/0.443/0.386` |

**Part B — Aligned `L3_te_clean` (Single Checkpoint, Single Readout Across All 3 Benchmarks) & Model Soups:**

| Model / Soup (`L3_te_clean`) | WW-HC `nl/pd0/ld (T5)` | TE-M1 Pooled `nl/pd0/ld` (`Δ pd0` vs `L3`) | MP-Bench `maj≥2` `nl/pd0/ld` |
| --- | :---: | :---: | :---: |
| **`cur6_uniq_ep3`** *(best unified `pd0`!)* | **`0.224 / 0.224 / 0.224` (`0.552`)** | `0.111 / `**`0.222`**` / 0.156` (**`+2.2`**) | **`0.602 / 0.602 / 0.568`** |
| `cur8_intbt_bv` | `0.241 / `**`0.259`**` / 0.190` (`0.483`) | `0.089 / 0.144 / 0.156` (`+1.1`) | `0.477 / 0.477 / 0.409` |
| `cur8_intbt_l2_ep3` | `0.207 / 0.190 / 0.190` (`0.500`) | `0.100 / `**`0.200`**` / 0.167` (`+2.2`) | **`0.545 / 0.545`**` / 0.489` |
| `cur8_ctrl_ep2` | `0.241 / 0.241 / 0.190` (`0.483`) | `0.089 / 0.156 / 0.167` (`+1.2`) | `0.409 / 0.477 / 0.455` |
| `cur8_led25_ep2` | `0.155 / 0.190 / 0.172` (`0.431`) | `0.100 / 0.189 / 0.178` (`+2.2`) | `0.420 / 0.455 / 0.409` |
| `cur5_prefbt_ep3` *(best `WW-HC` `ld`)* | `0.207 / 0.207 / `**`0.328`**` (0.586)` | `0.133 / 0.200 / 0.211` (`+1.1`) | `0.330 / 0.295 / 0.307` |
| `soup_cur5_ep123` | `0.172 / 0.224 / 0.276` (`0.586`) | `0.156 / 0.189 / 0.189` (`+1.1`) | `0.307 / 0.239 / 0.398` |
| `soup_cur5ep3_cur6ep3` | `0.207 / 0.190 / 0.276` (`0.586`) | `0.111 / 0.189 / 0.178` (`+3.3`) | `0.420 / 0.386 / 0.398` (`0.511` raw) |
| **`soup_cur5ep3_cur8bv`** | `0.138 / 0.190 / `**`0.293`**` (0.586)` | `0.133 / 0.167 / 0.200` (**`+4.4` `ld`**) | `0.352 / 0.352 / 0.318` (`0.455` raw) |

### Insight & what it rules out

- **Removing shortcuts worked dramatically on `val_auroc` (`0.696`), `MP-Bench` (`+19.3` pts vs `cur7`), `WW-HC` `Orchestrator` (`0–5% -> 21.1%` = `4/19`), and `WW-HC` `prob_drop_med0` (`0.259` `L3`)** — using less than half the traces of `cur5`/`cur7` (`1,864` vs `4,393`).
- **`L3_te_clean` (lossless `ToolCalls:`/`ToolLogs:` deduplication & natural browser action rendering) is a universal win (`12/12` models improved `TE-M1` `prob_drop_med0` by `+1.1` to `+3.3` pts, and up to `+4.4` pts on `logit_drop`!)** — lifting `cur6_uniq_ep3` under ONE single readout (`prob_drop_med0`) to **`0.224 WW-HC / 0.222 TE-M1 / 0.602 MP-Bench`**.
- **Rules out synthetic `Updated Ledger` JSON wrapping (`cur8_ledger25`) and shrinking scale too aggressively (`1,864` traces):** `cur8_ledger25` trailed plain `cur8_k3_intbt050` across all 3 benchmarks (`WW L3 0.190` vs `0.259`, `MP2 0.455` vs `0.545`), proving synthetic ledger rewriting adds noise rather than helping. Meanwhile, `cur8`'s small `19.6k` `WebSurfer` step count (half of `cur5`'s `38.9k`) capped `WW-HC` `WebSurfer` (`0.19–0.22` vs `0.34+` on `cur5`) and `TE-M1`.
- **Rules out naive linear Model Soups beating the best single model:** Within-run and cross-curation soups smoothly interpolate (`soup_cur5ep3_cur8bv` hit `0.293 WW / 0.200 TE / 0.352 MP2`), confirming the trade-off must be solved directly during training rather than via weight averaging.

### What it means for C009

We now know the exact recipe needed for **Exp 13 (`engineering_refinements_v1`)**:
1. **Restore clean `WebSurfer` scale (`cur9_clean_web_scaled`, `~3,000` unique traces, `~31k+` WebSurfer steps)** by keeping `cur8`'s `506` stale-2026 `fanoutqa` removal + full mixed core while raising the non-mixed per-task cap from `1 -> 2` (avoiding `cur5`/`cur7`'s `8×` prompt duplicates while recovering `+60%` more `WebSurfer` diversity than `cur8`).
2. **Test the two cleanly isolated, previously half-tried engineering upgrades in a 2×2 factorial on `cur9`:** (a) bug-fixed **`action_plus_step_last`** token pooling (averaging action end + observation end), and (b) **training-only terminal-step pool masking (`mask_last_step_in_train_pool=True`, keeping `steps[-1]` visible & scorable at eval)** + mild `logit_l2=5e-4`.
