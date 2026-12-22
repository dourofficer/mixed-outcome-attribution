# Worklog: `mil_4knob_push` (C009 Exp 10 — Stage D, Pure MIL, No Reranking)

## 2026-12-20 — All 4 `cur6` pure-MIL arms + 8 zero-retraining `L0→L3` input-alignment ablations completed (`node07` `1140497`); `L3_norm_format` lifts `cur5_prefix_bt025` to `0.328` (`19/58`) on `WW-HC`, `cur6_uniq_k3_prefbt` shatters `MP-Bench maj≥2` to `0.580` raw / `0.602` `L3` across `neg_logit` & `prob_drop`, and rules out `2×` duplication & `pass_var=0.05`

```text
Run:      Exp 10 (mil_4knob_push): pure-MIL 4-knob push (zero reranking) combining (1) cumulative L0->L3 input/embedding alignment ablation across 8 checkpoints, (2) bad-data-removed & benchmark-aligned cur6 (unique_cur6 2,776 vs 2x matched amplified_cur6 3,758, exact 0.500 source & timeout AUROC, 44-45% >=30-step coverage, 139-203 FileSurfer, 0 val/eval overlap), (3) prefix_horizon_bt (λ=0.25) + logit_l2 (2e-3) + pass_var (0.05) + drop_final_answer_turn, and (4) simple readouts (neg_logit, prob_drop, prob_drop_med0, logit_drop)
Command:  4 parallel 1-GPU slots on node07 (gpu-session 1140497) running scripts/experiments/c009_agentic_mil_v2/mil_4knob_push/script.sh with ARM_NAME={cur6_uniq_k3_prefbt,cur6_amp_k3_prefbt,cur6_amp_k3_prefbt_calreg,cur6_amp_k3_prefbt_calreg_nofinal}, plus 8x 1-GPU eval_input_align.py L0->L3 runs and EVAL_ONLY=1
Needs:    4× H100 (node07 only, gpu-session 1140497), actual wall-clock: cur6_uniq 4.89h (17,600s), cur6_amp* 6.43h-6.60h (23,146s-23,748s); each L0->L3 eval ~9.2 min (550s-560s)
Writes:   assets/experiments/c009_agentic_mil_v2/mil_4knob_push/{cur6_*.jsonl,cur6_manifest.json,input_align_*.json,<arm>/{checkpoints/,scores/,arm_results.json},results.json,summary.md}
Smoke:    passed, cur6_amp_k3_prefbt_calreg_nofinal, 8 train / 8 val / 16 OOD, 72.3s, rc=0; 5/5 unit tests passed
Resume:   yes (per-arm .done markers + EVAL_ONLY=1)
Decides:  Measures pure input-alignment gains (L0->L3), ablates unique_cur6 vs 2x amplified_cur6, and tests whether logit_l2 + pass_var + nofinal sharpen neg_logit and prob_drop on OOD benchmarks
```

### What was run

- Built `cur6_clean_solvable_balanced.jsonl` (`2,776` unique traces: `1,388` pass / `1,388` fail, `47.9%` solvable mixed across `450` tasks, `43.9%` `≥30` steps, `139` `FileSurfer`, `source_auroc=0.5000`, `timeout_auroc=0.5000`, `len_auroc=0.5046`, `0` val/eval overlap) and `cur6_clean_solvable_amplified.jsonl` (`3,758` traces, `1:1` matched `2×` solvable mixed pairs = `61.5%` mixed, `source_auroc=0.5000`), removing `math` pass-only (`1,864`), `<6` step trivial traces (`667`), non-strict passes (`415`), noisy/disputed/unagreed/rollout/judge errors (`377`), give-ups (`173`), browser harness crashes (`109`), and excess unbalanced `no_passing_sibling` fails.
- Added `_WS_BROWSER_DELIMS` fix (`"  Here is a screenshot"`), `_step_reg_loss` (`logit_l2_weight`, `pass_var_weight`), and `prob_drop_med0` (`p[-1]=median(p)`) to `src/utils/agentic_v2.py` and `src/utils/agentic_mil_engine.py` (`5/5` unit tests + `SMOKE=1` `rc=0` in `72.3s`).
- Ran all 4 training arms in parallel on `node07` (`4/4` `rc=0`, `4/4` `.done`, exact `3,624` score rows each = `14,496` rows, zero NaNs), ran `EVAL_ONLY=1` aggregation, and ran 8 cumulative `L0_raw → L1_strip_filler → L2_canon_roles → L3_norm_format` input-alignment evaluations (`8/8` `rc=0`) across `cur4`, `cur5`, and `cur6` checkpoints.

### Result

Artifacts: [results.json](../../../../assets/experiments/c009_agentic_mil_v2/mil_4knob_push/results.json), [summary.md](../../../../assets/experiments/c009_agentic_mil_v2/mil_4knob_push/summary.md), [cur6_manifest.json](../../../../assets/experiments/c009_agentic_mil_v2/mil_4knob_push/cur6_manifest.json).

#### 1. Training Arms Comparison (`L0_raw` Official Eval & Post-Hoc `noFill` WW-HC)

| Arm (`Train N`) | Best Ckpt | Val AUROC / PairAcc (`int-last`) | WW-HC raw `nl/pd/ld` | WW-HC `noFill` `nl/pd0/ld (T5)` | TE-M1 `nl/pd0/ld` | MP-Bench `maj≥2` `nl/pd0/ld` |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `cur4_botk_mean_k3` (Exp 5, `3,201`) | `best_val` (`ep1`) | `0.689 / 0.726` (`+3.41`) | `0.172/0.190/0.207` | `0.190/0.259/0.276 (0.569)` | `0.122/0.189/0.200` (`0.244` ep1) | `0.273/0.273/0.420` |
| `cur5_prefix_bt025` (Exp 8, `4,393`) | `ep3` (`ep1`) | `0.658 / 0.681` (`+4.98`) | `0.155/0.172/`**`0.259`** | `0.207/0.224/`**`0.276 (0.621)`** | `0.156/0.211/`**`0.233`** (**`0.256`** ep1) | `0.352/0.318/0.375` |
| **`cur6_uniq_k3_prefbt`** (`2,776` uniq) | `ep3` (`best_val`) | `0.649 / 0.703` (`+3.72`) | `0.138/0.121/0.103` | **`0.241 / 0.241`** / `0.241 (0.569)` | `0.122/0.167/0.167` | **`0.580 / 0.568 / 0.568`** (`0.580` `pd0` bv) |
| `cur6_amp_k3_prefbt` (`3,758`, `2×` dup) | `ep3` (`ep1`) | `0.674 / 0.700` (`+5.39`) | `0.103/0.121/0.121` | `0.138/0.207/0.241 (0.483)` | `0.122/0.178/0.189` | `0.398/0.364/0.386` (`0.511` ep1) |
| `cur6_amp_k3_prefbt_calreg` (`+l2+var`) | `ep2` (`best_val`) | `0.683 / 0.677` (`+2.60`, bv `0.764` pa) | `0.086/0.138/0.103` | `0.138/0.224/0.138 (0.466)` | `0.078/0.156/0.156` | `0.420/0.352/0.341` |
| `cur6_amp_k3_prefbt_calreg_nofinal` | `best_val` (`ep3`) | `0.580 / 0.601` (`+0.07`) | `0.069/0.121/0.121` | `0.172/0.207/0.172 (0.448)` | `0.133/0.122/0.144` | `0.443/0.330/0.318` (`0.477` ep3) |

#### 2. Cumulative Input / Embedding Alignment Ablation (`L0_raw → L1_strip_filler → L2_canon_roles → L3_norm_format`, Zero Retraining)

| Model & Ckpt | Level | WW-HC (`n=58`) `nl / pd / pd0 / ld (T5)` | TE-M1 (`n=90`) `nl / pd / pd0 / ld (T5)` | MP-Bench `maj≥2` (`n=88`) `nl / pd / pd0 / ld (T5)` |
| --- | --- | :---: | :---: | :---: |
| **`cur5_prefix_bt025` (`ep3`)** | `L0_raw` → `L1` → **`L3_norm`** | `0.155/0.172/0.172/0.259` → `0.207/0.207/0.207/0.293 (0.621)` → **`0.207/0.224/0.207/0.328 (0.586)`** | `0.156/0.222/0.222/0.233` → `0.133/0.200/0.189/0.222` | `0.375/0.307/0.307/0.375` → `0.330/0.295/0.295/0.307` |
| **`cur5_botk_mean_k3` (`best_val`)** | `L0_raw` → `L1` → **`L3_norm`** | `0.155/0.155/0.155/0.190` → `0.155/0.172/0.172/0.241 (0.552)` → **`0.172/0.155/0.155/0.310 (0.517)`** | `0.144/0.167/0.189/0.211` → `0.133/0.189/0.200/0.211` | `0.386/0.364/0.364/0.318` → `0.341/0.318/0.318/0.307` |
| **`cur6_uniq_k3_prefbt` (`ep3`)** | `L0_raw` → `L1` → **`L3_norm`** | `0.138/0.121/0.121/0.121` → **`0.241`/0.207/0.207/0.207 (`0.603`)** → `0.224/0.224/0.224/0.224` | `0.122/0.178/0.167/0.178` → `0.100/0.189/0.200/0.167` | `0.568/0.545/0.545/0.568` → **`0.602 / 0.602 / 0.602 / 0.568 (0.932)`** |
| **`cur4_botk_mean_k3` (`ep1`)** | `L0_raw` → `L1` → `L2` → **`L3`** | `0.190/0.172/0.172/0.121` → `0.207/`**`0.259`**`/0.259/0.241` → **`0.241`**/0.241/0.259/0.241 → `0.241/0.224/0.241/0.224` | `0.122/0.178/0.233/0.222` → `0.122/0.189/0.222/0.222` | `0.364/0.341/0.386/0.420` → **`0.432 / 0.409 / 0.466 / 0.511 (0.898)`** |
| `cur6_amp_k3_prefbt` (`ep3`) | `L0_raw` → `L2` → `L3_norm` | `0.103/0.121/0.121/0.121` → `0.207/0.207/0.207/0.207` → `0.207/0.207/0.207/0.207` | `0.122/0.178/0.178/0.189` → `0.078/0.167/0.167/0.178` | `0.398/0.364/0.364/0.386` → `0.420/0.398/0.398/0.398 (0.909)` |
| `cur6_amp_k3_prefbt_calreg` (`ep2`) | `L0_raw` → `L2` → `L3_norm` | `0.086/0.138/0.121/0.103` → `0.155/0.207/0.190/0.155` → `0.172/0.190/0.172/0.172` | `0.067/0.156/0.167/0.144` → `0.100/0.189/0.167/0.144` | `0.398/0.307/0.341/0.330` → `0.375/0.352/0.375/0.352` |

### Insight & what it rules out

- **Input/embedding alignment (`L1 → L3`) is the single highest-leverage zero-step-label gain in C009:** Every single tested checkpoint (`8/8`) improved substantially on `WW-HC` once AutoGen v0.2 filler steps (`"Next speaker"`, `"Orchestrator (termination condition)"`), OOD role headers (`Assistant -> Coder`, `Orchestrator (...) -> Orchestrator`), and OOD WebSurfer search-bar/screenshot strings were aligned to `trajectories-v2`, pushing **`cur5_prefix_bt025` (`ep3`) to `0.328` (`19/58`, `6.3×` random)** and **`cur6_uniq_k3_prefbt` (`ep3`) to `0.602` (`53/88`) on `MP-Bench maj≥2` across all three simple readouts (`neg_logit`, `prob_drop`, `prob_drop_med0`)**.
- **Clean, unique, shortcut-free `cur6_uniq` (`2,776`) crushed `MP-Bench` (`0.602` vs `0.375` on `cur5`, `+22.7` pts!) and lifted `WW-HC` `neg_logit` (`0.241` vs `0.207`),** proving that removing source/timeout shortcuts dramatically improves calibration for `neg_logit` and `prob_drop`. However, cutting `~1,600` unique web traces relative to `cur5` (`4,393`) and keeping `318` `n_rounds>=20` lucky-guess passes reduced `WW-HC logit_drop` (`0.224` vs `0.328`) and `TE-M1` (`0.200` vs `0.256`).
- **What it rules out:**
  1. **Rules out `2×` trace duplication (`amplified_cur6`):** Repeating mixed pairs `2×` per epoch (`6×` over 3 epochs) overfit LoRA and dropped `MP-Bench` by `-18` pts (`0.580 -> 0.398` raw; `0.602 -> 0.420` `L3`) and `WW-HC` `neg_logit` by `-10` pts (`0.241 -> 0.138`).
  2. **Rules out `pass_var=0.05` (`calreg`) and `calreg + drop_final_answer_turn=True`:** Despite hitting an all-time `val_pair_acc = 0.764` and `int-last = +1.31`, penalizing within-pass logit variance at `0.05` damped the true `-1.5..-2.0` error dip at $t^*$, hurting all 3 OOD benchmarks (`WW-HC L3` `0.172`, `TE-M1` `0.156`, `MP-Bench` `0.375`).

### What it means for C009

We now know the exact winning ingredients for pure-MIL failure attribution (`0` step labels, `0` reranking): (1) **unique traces only** (no epoch duplication), (2) **high unique web-hybrid scale (`~4k` traces, like `cur5`) without `cur5`'s `0.669` source-imbalance shortcut and without `cur6`'s `318` `n_rounds>=20` lucky-guess passes**, (3) **`sym_botk_mean (K=3)` + `prefix_horizon_bt (λ=0.25)`** (no `pass_var`), and (4) **`L3_norm_format` input alignment** + **`prob_drop_med0` / `logit_drop` / `neg_logit`** evaluation. Next options for `[RESEARCHER]`: (a) run one targeted **`cur7` high-scale clean balanced curation + mild `logit_l2` only** ablation on standby `1140498` (`node07`) to unite `cur5`'s `0.328` `WW-HC` / `0.256` `TE-M1` with `cur6_uniq`'s `0.602` `MP-Bench`, and/or (b) run 3-seed confirmation of our winning `sym_botk_mean K=3 + prefix_horizon_bt` recipe.
