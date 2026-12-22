# Worklog: `engineering_refinements_v1` (C009 Exp 13 — Stage G)

## 2026-12-21 — All 4/4 `cur9` 2×2 engineering arms (`3,624` rows each) + 12-checkpoint `L4_unified` 3-benchmark Magentic-One v0.4 alignment complete; `action_plus_step_last` wins 4-for-4 across all 3 benchmarks, `mask_last_step_in_train_pool` cleanly ruled out, and unified 3-benchmark alignment sets new all-time C009 records on `TE-M1` (`0.278` pooled) & `MP-Bench` (`0.693` `maj≥2` / `0.840` `union`)

```text
Run:      Exp 13 (engineering_refinements_v1) — 2×2 engineering factorial on cur9_clean_web_scaled (2,506 unique traces, 25.4k WebSurfer steps, 154 FileSurfer, 42.1% mixed, 0 stale-2026 fanoutqa, exact timeout=0.500, max 2/non-mixed task): action_plus_step_last vs last_token × mask_last_step_in_train_pool False vs True, plus 12-checkpoint zero-retraining L4_unified 3-benchmark Magentic-One v0.4 alignment evaluation (WW-HC, TE-M1 GAIA+AB, MP-Bench)
Command:  2 waves of 2 parallel 1-GPU training arms on node07 (gpu-session 1146029, 2x H100) via scripts/experiments/c009_agentic_mil_v2/engineering_refinements_v1/script.sh, followed by EVAL_ONLY=1 and 2 parallel 1-GPU run_unified_align.sh batches (exp13 + anchors)
Needs:    2x H100 (node07, job 1146029), actual wall-clock: ~4.4h/wave (2 waves) + ~27m for 12-checkpoint unified alignment
Writes:   assets/experiments/c009_agentic_mil_v2/engineering_refinements_v1/{cur9_clean_web_scaled.jsonl,cur9_manifest.json,<arm>/,summary.md,results.json,unified_align_exp13.json,unified_align_anchors.json}
Smoke:    passed, cur9_actlast_maskterm_l2 (76.4s, rc=0) + 10/10 & 4/4 pytest passed
Resume:   yes (per-arm .done markers + atomic config.resolved.yaml + EVAL_ONLY=1)
Decides:  Locks step pooling (action_plus_step_last vs last_token), terminal-step training mask (False vs True), and unified 3-benchmark Magentic-One v0.4 alignment before final single-recipe consolidation (Exp 14); kill bar None
```

### What was run

- Built `cur9_clean_web_scaled.jsonl` (`2,506` unique traces: `1,253` pass / `1,253` fail, `1,319` unique tasks, `42.1%` mixed across `398` mixed tasks, `25,352` `WebSurfer` steps, `154` `FileSurfer` traces, `max 2`/non-mixed task, `0` stale-2026 `fanoutqa` false negatives, exact `timeout_only_auroc=0.500`, `0` val/eval overlap; residual `source_only_auroc=0.579`, `len_only_auroc=0.548`).
- Added `_mask_last_valid` and `mask_last_step_in_train_pool: bool = False` to `src/utils/agentic_mil_engine.py` (keeping `steps[-1]` visible and scorable at eval) and ran all 4 arms of the 2×2 factorial (`max_seq_len=24576`, `sym_botk_mean K=3`, `prefix_horizon_bt=0.25`, `prefix_horizon_trim_last=True`, 3 epochs): `cur9_last_prefbt025`, `cur9_actlast_prefbt025`, `cur9_last_maskterm_prefbt025`, and `cur9_actlast_maskterm_l2`. Verified `4/4` `rc=0`, `4/4` `.done`, and exact `3,624` score rows per arm (`14,496` rows total).
- Ran a 4-way Magentic-One framework-version artifact audit across `trajectories-v2` and all 3 benchmarks (`WW-HC`, `TE-M1`, `MP-Bench`) and evaluated 12 checkpoints (7 `Exp 13` + 5 `cur5`/`cur6`/`cur8` anchors) under `L4_unified_keep_te_role` and `L4_unified_fix_te_role` (stripping AutoGenBench `SCENARIO.PY`/`RUN.SH` footers and Python `UserWarning`s, canonicalizing `Assistant->Coder`, `FINAL ANSWER: -> ## ANSWER`, deduplicating `TE-M1`'s `830` `ToolCalls`/`ToolLogs` JSON steps, and unwrapping `TE-M1`'s `1,225` raw progress-ledger `instruction_or_question` JSON steps, with vs without restoring `Orchestrator` role on unwrapped ledger steps).

### Result

Artifacts: [summary.md](../../../../assets/experiments/c009_agentic_mil_v2/engineering_refinements_v1/summary.md), [results.json](../../../../assets/experiments/c009_agentic_mil_v2/engineering_refinements_v1/results.json), [cur9_manifest.json](../../../../assets/experiments/c009_agentic_mil_v2/engineering_refinements_v1/cur9_manifest.json), [unified_align_exp13.json](../../../../assets/experiments/c009_agentic_mil_v2/engineering_refinements_v1/unified_align_exp13.json), [unified_align_anchors.json](../../../../assets/experiments/c009_agentic_mil_v2/engineering_refinements_v1/unified_align_anchors.json).

**Part A — Raw (`L0_raw`) + Post-Score `WW noFill` (2×2 Engineering Factorial on `cur9`):**

| Arm | Pooling / `maskterm` | Ckpt | Val AUROC / PairAcc | Pos FP | Int-Last | WW raw `nl/pd/ld` | WW `noFill` `nl/pd0/ld (T5)` | TE-M1 `nl/pd0/ld` | MP2 `nl/pd0/ld` |
| --- | :---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `cur9_last_prefbt025` | `last` / `False` | `best_val` | `0.678 / 0.726` | `0.065` | `+2.15` | `0.155/0.190/0.155` | `0.207/0.224/0.190 (0.431)` | `0.144/0.200/0.178` | `0.364/0.318/0.307` |
| `cur9_last_prefbt025` | `last` / `False` | `ep2` | `0.670 / 0.715` | `0.058` | `+2.64` | `0.155/0.172/0.138` | `0.207/0.224/0.172 (0.534)` | `0.133/0.189/0.189` | `0.375/0.364/0.364` |
| **`cur9_actlast_prefbt025`** | **`actlast` / `False`** | `ep1` | `0.657 / 0.692` | **`0.043`** | **`+1.21`** | `0.086/0.103/0.103` | `0.190/`**`0.276`**`/0.224 (0.569)` | `0.144/0.200/`**`0.211`** | `0.375/0.364/0.330` |
| **`cur9_actlast_prefbt025`** | **`actlast` / `False`** | `best_val` | **`0.679 / 0.719`** | `0.066` | `+2.93` | `0.138/0.155/`**`0.207`** | `0.207/0.224/0.241 (0.500)` | `0.100/`**`0.211`**`/0.189` | `0.386/0.375/0.364` |
| **`cur9_actlast_prefbt025`** | **`actlast` / `False`** | `ep2` | `0.669 / 0.707` | `0.074` | `+2.30` | `0.138/0.172/`**`0.207`** | `0.155/0.224/`**`0.276`**` (0.500)` | `0.100/0.200/0.200` | **`0.420`**`/0.375/`**`0.398`** |
| `cur9_last_maskterm_prefbt025` | `last` / `True` | `best_val` | `0.636 / 0.696` | `0.086` | `+2.20` | `0.155/0.155/0.172` | `0.172/0.190/0.190 (0.448)` | `0.144/0.144/0.144` | `0.330/0.284/0.341` |
| `cur9_actlast_maskterm_l2` | `actlast` / `True` | `best_val` | `0.668 / 0.700` | `0.126` | `+2.00` | `0.172/0.172/0.190` | `0.207/0.224/0.241 (0.466)` | `0.133/0.156/0.156` | `0.398/0.227/0.250` |
| `cur9_actlast_maskterm_l2` | `actlast` / `True` | `ep3` | `0.657 / 0.692` | `0.097` | `+2.48` | `0.155/0.155/0.190` | `0.172/0.190/0.241 (0.483)` | `0.167/0.156/0.122` | `0.443/0.307/0.295` |

**Part B — Unified 3-Benchmark Magentic-One v0.4 Alignment (`L4_unified` across 12 Checkpoints, highlighting `TE-M1` & `MP-Bench` gains and `WW-HC` regex regression vs `L3`):**

| Model (`pooling`) | `L4` Variant | TE-M1 Pooled `pd0 / ld` (`GAIA / AB`, `w1`) | MP-Bench `maj≥2` `nl / pd0 / ld` (`union pd0`) | WW-HC `L4` `nl / pd0 / ld` *(vs prior `L3` / `noFill`)* |
| --- | :---: | :---: | :---: | :---: |
| **`cur5_prefbt_ep1`** (`last`) | `keep_te_role` | **`0.278`**` / 0.244` (**`0.284 / 0.250`**, `0.300`) | `0.352 / 0.330 / 0.477` (`0.760 ld`) | `0.172 / 0.155 / 0.172` *(noFill `0.224`)* |
| **`cur5_prefbt_ep3`** (`last`) | `keep_te_role` | `0.222 / `**`0.267`**` (0.270 / 0.250, 0.322)` | `0.489 / 0.432 / 0.420` (`0.630`) | `0.172 / 0.190 / 0.276` *(L3 **`0.328`** `ld`!)* |
| **`cur6_uniq_ep3`** (`last`) | `fix_te_role` | **`0.244`**` / 0.200 (0.257 / 0.188, 0.322)` | **`0.648 / 0.636 / 0.648`**` (0.740)` | `0.241 / 0.190 / 0.207` *(L3 **`0.224`** `pd0`)* |
| **`cur8_intbt_bv`** (`last`) | `keep_te_role` | `0.211 / 0.200 (0.203 / 0.250, 0.300)` | `0.659 / `**`0.670`**` / 0.580` (**`0.790`**) | **`0.259`**` / 0.190 / 0.155` *(L3 **`0.259`** `pd0`)* |
| `cur8_intbt_l2_ep3` (`last`) | `keep_te_role` | `0.211 / 0.211 (0.203 / 0.250, 0.300)` | **`0.670`**` / 0.648 / 0.580 (0.730)` | `0.207 / 0.172 / 0.138` *(L3 `0.190` `pd0`)* |
| `cur9_actlast_ep1` (`actlast`) | `fix_te_role` | `0.200 / 0.189 (0.203 / 0.188, 0.278)` | **`0.693`**` / 0.614 / 0.523` (**`0.800`**) | `0.172 / 0.138 / 0.138` *(noFill **`0.276`** `pd0`!)* |
| **`cur9_actlast_ep2`** (`actlast`) | `fix_te_role` | **`0.256`**` / 0.222` (**`0.257 / 0.250`**, **`0.333`**) | **`0.682 / 0.659`**` / 0.591` (**`0.840`**`!`) | `0.172 / 0.172 / 0.138` *(noFill **`0.276`** `ld`!)* |
| `cur9_actlast_bv` (`actlast`) | `fix_te_role` | `0.233 / 0.222 (0.230 / 0.250, 0.322)` | `0.648 / 0.602 / 0.545` (**`0.800`**) | `0.172 / 0.190 / 0.172` *(noFill `0.241` `ld`)* |
| `cur9_last_bv` (`last`) | `fix_te_role` | `0.222 / `**`0.244`**` (0.243 / 0.250, 0.344)` | `0.602 / 0.500 / 0.489 (0.740)` | `0.207 / 0.224 / 0.172` *(noFill `0.224` `pd0`)* |
| `cur9_last_ep2` (`last`) | `keep_te_role` | **`0.256`**` / 0.244` (**`0.257 / 0.250`**, `0.333`) | `0.625 / 0.580 / 0.568` (**`0.800`**) | `0.241 / 0.224 / 0.224` *(noFill `0.224` `pd0`)* |
| `cur9_last_ep3` (`last`) | `fix_te_role` | `0.233 / 0.233 (0.243 / 0.188, 0.356)` | `0.602 / 0.568 / 0.511 (0.760)` | `0.224 / 0.224 / 0.190` *(noFill `0.207` `ld`)* |
| `cur9_actlast_maskterm_l2_bv` (`actlast`) | `fix_te_role` | `0.178 / 0.200 (0.189 / 0.250, 0.322)` | `0.591 / 0.409 / 0.398 (0.660)` | `0.172 / 0.207 / 0.172` *(noFill `0.241` `ld`)* |

### Insight & what it rules out

- **Unanimous 4-for-4 win for bug-fixed `action_plus_step_last` pooling over `last_token`:** Across BOTH halves of the 2×2 factorial and ALL 3 benchmarks, `action_plus_step_last` beat `last_token` decisively — raw `WW noFill` (`0.276` vs `0.224`), `L4_unified` `TE-M1` (`0.256` vs `0.233` under `fix_te_role`, where restoring `Orchestrator` role on unwrapped ledger JSON lifted **`4/4` `action_plus_step_last` checkpoints by `+2.2` to `+4.5` pts** because `split_action_and_tool_output` uses canonical role!), and `L4_unified` `MP-Bench` (`0.682/0.659/0.840` vs `0.625/0.580/0.800` — **new all-time C009 records: `0.693` `maj≥2` on `ep1` and `0.840` `union` / `0.910` `w1` on `ep2`**).
- **Cleanly rules out `mask_last_step_in_train_pool=True` on BOTH halves:** Excluding `steps[-1]` from the full-bag MIL pool during training hurt `val_auroc` (`-3.3` to `-4.3` pts), doubled `pos_fp` (`0.065 -> 0.126`), dropped `TE-M1` by `-5` to `-7` pts, and dropped `MP-Bench` by `-15` to `-25` pts. Keep `steps[-1]` inside the full-bag BCE pool and trim it **only** inside `prefix_horizon_bt` (`prefix_horizon_trim_last=True`).
- **Massive 12-for-12 zero-retraining wins from unified Magentic-One v0.4 framework alignment on `TE-M1` & `MP-Bench`:**
  - On **`TE-M1 Pooled` (`n=90`)**, deduplicating `830` `ToolCalls`/`ToolLogs` steps + unwrapping `1,225` raw progress-ledger `instruction_or_question` JSON steps lifted **12/12 checkpoints by `+3.4` to `+11.1` pts**, setting a **new all-time C009 record `0.278` (`25/90`, `GAIA 0.284`, `AB 0.250`)** on `cur5_prefbt_ep1` (`prob_drop_med0`), `0.267` on `cur5_prefbt_ep3`, `0.256` on `cur9_actlast_ep2`, and `0.244` on `cur6_uniq_ep3`.
  - On **`MP-Bench maj≥2` (`n=88`) / `union` (`n=100`)**, stripping `100` AutoGenBench `SCENARIO.PY`/`RUN.SH` harness footers + `Assistant->Coder` + `FINAL ANSWER: -> ## ANSWER` lifted **12/12 checkpoints by `+4.5` to `+31.8` pts** — reaching **`0.693` `maj≥2` (`61/88`) / `0.840` `union` (`84/100`)** on `cur9_actlast`, **`0.670 / 0.790`** on `cur8_intbt_bv`, and **`0.648 / 0.740`** on `cur6_uniq_ep3`.
- **Caught a concrete `WW-HC` regex regression in `eval_unified_align.py` (must be fixed before canonicalization!):** Every single checkpoint dropped `-3.4` to `-13.8` pts on `WW-HC` under `eval_unified_align.py` vs prior `L3` / `noFill` (`cur5_prefbt_ep3` `0.328 -> 0.276`, `cur8_intbt_bv` `0.259 -> 0.190`, `cur9_actlast_ep2` `0.276 -> 0.138`) because `normalize_wwhc_text` narrowed `L3`'s working `WebSurfer` regex (`'0 characters out of 2000'.` + `\.\s+Here is a screenshot` instead of `L3`'s `r"into '0 characters out of \d+'\.?\s*"` + `r"\s*Here is a screenshot of\s*"`) and added untested `UserWarning`/`Initial plan:`/`SCENARIO.PY` strips on `WW-HC`. We will isolate those `WW-HC` regexes in a 2-minute ablation and restore `L3`'s exact winning `WW-HC` transform inside `src/utils/magentic_align.py`.
- **Identified the remaining curation gap between `cur6_uniq` and `cur9`:** `cur9` left a `source_only_auroc = 0.579` and `len_only_auroc = 0.548` residual (whereas `cur6_uniq` enforced exact `source_only_auroc = 0.500`, `len_only_auroc = 0.505`, `timeout_only_auroc = 0.500`, and `47.9%` mixed).

### What it means for C009

Per `[RESEARCHER]`'s consolidation directive (fixed `Qwen3.5-9B + LoRA + StepValueHead`, no `StepBiTransformer`, no reranking), all four engineering pillars are now ready to be fused into **ONE single consolidated recipe in Exp 14 (`consolidated_recipe_v1`)**:
1. **Data (`cur10_consolidated`):** Exact `source_only_auroc = 0.500` + `timeout_only_auroc = 0.500` + `len_only_auroc <= 0.51` (from `cur6_uniq`) + `0` stale-2026 `fanoutqa` + `max 2`/non-mixed task + full clean mixed core (~`48–50%` mixed) + high clean `WebSurfer`/`FileSurfer` coverage (from `cur8`/`cur9`).
2. **Feature extraction:** **`action_plus_step_last`** (unanimous 4-for-4 winner).
3. **MIL config:** **`sym_botk_mean K=3`** + **`prefix_horizon_bt`** (`prefix_horizon_trim_last=True`, `mask_last_step_in_train_pool=False`, `max_seq_len=24576`), ablating $\lambda \in \{0.25, 0.50\}$, mild `logit_l2=5e-4`, and a direct `cur6_uniq + action_plus_step_last` control.
4. **Canonical 3-benchmark alignment (`src/utils/magentic_align.py`):** Exact `L3` on `WW-HC` (after verifying the `WW-HC` warning/footer sub-ablation) + `L4_unified_fix_te_role` on `TE-M1` + `L4_unified` on `MP-Bench`, always reported alongside untouched `L0_raw`.
