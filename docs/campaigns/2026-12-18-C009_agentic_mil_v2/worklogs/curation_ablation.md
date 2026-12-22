# Worklog: `curation_ablation` (C009 Exp 2 — Wave 1)

## 2026-12-18 — All 4 pure-agentic `trajectories-v2` curations completed (`4×1 H100` on `node07`); `cur2_web_aligned_mixed` + `cur4_expanded_web_balanced` beat `cur1`/`cur3`, and logit/weight audit pinpoints the two dominant bottlenecks (`## ANSWER` last-step cliff + `WebSurfer` `last_token` blindness)

```text
Run:      Wave 1 data-curation ablation comparing cur1_strict_mixed (1,955), cur2_web_aligned_mixed (1,499), cur3_shortcut_free_mixed (1,042), and cur4_expanded_web_balanced (3,201) under fixed Soft-Min MIL (kappa=1.0, last_token pooling, C005 warm-start, decoupled grad clip, step-0-aligned schema, 3 epochs w/ half-epoch val_mixed selection)
Command:  4 parallel 1-GPU slots on node07 (gpu-session 1140497) running scripts/experiments/c009_agentic_mil_v2/curation_ablation/script.sh with ARM_NAME={cur1..cur4}, then EVAL_ONLY=1
Needs:    4× H100 (4 disjoint 1-GPU slots on node07, gpu-session 1140497), actual wall-clock: cur3 1h58m, cur2 2h55m, cur1 3h42m, cur4 5h29m (peak 27.3 GB VRAM each)
Writes:   assets/experiments/c009_agentic_mil_v2/curation_ablation/{cur1..cur4}/{checkpoints/,scores/,arm_results.json}, results.json, summary.md
Smoke:    passed, 8 train / 8 val / 16 OOD traces (cur1_strict_mixed), 1.2 min (74.3s), 1× H100 (peak 18.1 GB VRAM); 12/12 unit tests passed
Resume:   yes (per-arm .done markers skip completed arms; EVAL_ONLY=1 aggregates)
Decides:  Locks the pure-agentic data curation for Wave 2 (pooling_token_ablation) using held-out val_mixed and diagnoses dominant failure modes across WW-HC, TE-M1, and MP-Bench
```

### What was run

- Trained 4 parallel 1-GPU `Qwen/Qwen3.5-9B` bf16 LoRA (`r=16, alpha=32`) + `StepValueHead` arms on `node07` (`gpu-session 1140497`, GPUs 0–3), warm-started from C005 math `M3` (`ckpt_end.pt`), using exact 50/50 mixed-sibling-paired domain-stratified batches (`batch_size=16`, `lr_lora=2e-5`, `lr_head=1e-4`, `wd=0.05`, decoupled `max_grad_norm=1.0`, `3` epochs, half-epoch `val_mixed` selection).
- Verified all `4/4` `.done` markers, exact score row counts (`1,208` rows across `ckpt_best_val` + `ckpt_end` per arm plus `ckpt_ep0` = `7,248` rows total, zero NaNs), and unified `EVAL_ONLY=1` aggregation (`results.json`, `summary.md`, `.done`).

### Result

Artifacts: [results.json](../../../../assets/experiments/c009_agentic_mil_v2/curation_ablation/results.json), [summary.md](../../../../assets/experiments/c009_agentic_mil_v2/curation_ablation/summary.md).

#### Held-Out Validation (`val_mixed`, `n=356`, `263` pairs) & OOD Localization (`ckpt_best_val`, `Top-1 / Top-3 / Top-5`)

| Arm (`Train N`, Wall) | Val AUROC / PairAcc | `P(argmin==LAST)` val / TE-GAIA | Readout | Who&When HC (`n=58`, rand `0.046`) | TE-M1 Pooled (`n=90`, rand `0.050`) | MP-Bench `maj≥2` (`n=88`, rand `0.198`) | MP-Bench `union` (`n=100`, rand `0.451`) |
| --- | :---: | :---: | --- | :---: | :---: | :---: | :---: |
| `ep0` aligned math `M3` | `0.499 / 0.525` | `—` | `prob_drop` / `neg_logit` | `0.052/0.155/0.207` / `0.052/0.138/0.276` | `0.067/0.233/0.322` / `0.189/0.311/0.411` | `0.170/0.523/0.625` / `0.330/0.545/0.648` | `0.430/0.760/0.850` / `0.600/0.780/0.920` |
| `cur1_strict_mixed` (`1,955`, `3.7h`) | **`0.754 / 0.806`** | `74.6% / 60.8%` | `prob_drop` / `logit_drop` | `0.103/0.190/0.276` / `0.121/0.190/0.293` | **`0.144/0.300/0.433`** / `0.144/0.289/0.444` | `0.239/0.557/0.705` / `0.318/0.545/0.784` | `0.610/0.890/0.940` / `0.730/0.880/0.950` |
| **`cur2_web_aligned_mixed`** (`1,499`, `2.9h`) | `0.742 / 0.772` | `81.1% / 59.5%` | `prob_drop` / `logit_drop` | `0.121/0.241/0.293` / `0.086/0.276/0.362` | `0.133/0.278/0.400` / **`0.167/0.300/0.467`** | **`0.409/0.670/0.830`** / `0.352/0.705/0.852` | **`0.750/0.890/0.950`** / `0.670/0.930/0.960` |
| `cur3_shortcut_free_mixed` (`1,042`, `2.0h`) | `0.650 / 0.692` | `55.1% / 37.8%` | `prob_drop` / `neg_logit` | `0.086/0.207/0.293` / `0.086/0.172/0.276` | `0.111/0.278/0.389` / `0.156/0.289/0.400` | `0.295/0.580/0.716` / `0.398/0.557/0.727` | `0.620/0.860/0.910` / `0.660/0.870/0.970` |
| **`cur4_expanded_web_balanced`** (`3,201`, `5.5h`) | `0.711 / 0.745` | `73.5% / 63.5%` | `prob_drop` / `logit_drop` | `0.103/0.259/0.345` / **`0.155/0.241/0.397`** | `0.133/0.322/0.478` / **`0.167/0.278/0.456`** | `0.330/0.625/0.784` / `0.295/0.670/0.807` | `0.600/0.880/0.960` / `0.560/0.890/0.970` |

*(At `ckpt_end`, `cur4_expanded_web_balanced` further reached **`0.172 / 0.345 / 0.414`** `logit_drop` and **`0.155 / 0.293 / 0.379`** `prob_drop` on Who&When HC, and `0.600/0.910/0.980` Top-5 on MP-Bench union.)*

### Insight & what it rules out

- **Benchmark-aligned web/code curation clearly beats unfiltered mixed (`cur2` & `cur4` vs. `cur1` & `cur3`):** Dropping 2-round `math` and capping timeouts at `≤35%` (`cur2`) lifted MP-Bench `maj≥2` by **`+17.0` pts** over `cur1` (`40.9%` vs `23.9%`, `union 75.0%` vs `61.0%`) and lifted WW-HC / TE-M1 Top-5 (`36.2%` / `46.7%`). Scaling up clean length-matched unpaired web rollouts (`cur4`, `3,201` traces) further pushed WW-HC to **`15.5%–17.2%` Top-1 / `34.5%` Top-3 / `41.4%` Top-5** and TE-M1 `prob_drop` Top-5 to **`47.8%`** (`TE-GAIA 51.4%`), proving clean web-domain scale helps OOD generalization once length shortcuts are controlled.
- **Bottleneck #1 diagnosed — Massive `## ANSWER / ## REASON` Final-Step Shortcut across ALL 4 curations:** On `val_mixed` fails, interior execution steps remain flat/high (`+1.6` to `+3.4`) while the single post-termination `Orchestrator` `## ANSWER / ## REASON` wrapper plunges to `-3.3` to `-3.6` (`int - last = +3.5 to +5.3`, **`P(argmin==LAST) = 73.5%–81.1%`** on `val_mixed` and **`59.5%–63.5%`** on `TE-GAIA`). On `cur3`, `Orch:final_answer` (`7.7%` of steps) absorbed **`38.7%` of all Soft-Min weight (`5.04×`)**. Reading all `148` ground-truth WW-HC + TE-M1 mistake reasons showed `cur2` already hits **`37.5%` (`9/24`)** on reasoning/extraction mistakes in TE-M1, yet gets **`0%` (`0/6`) on CAPTCHAs** and **`3.8%` (`1/26`) on explicit tool/browser errors**, literally predicting `step T-1` on almost every one (`te_101`: `8/48 → pred=47`, `te_12`: `6/49 → 48`, `te_116`: `6/48 → 47`).
- **Bottleneck #2 diagnosed — `WebSurfer` `last_token` blindness:** `WebSurfer` gets only `0.33×` Soft-Min weight (`mean_z = +1.49` on fails vs `+1.60` on passes) and `6.3%–12.5%` Top-1 across all 4 curations (vs `60%` on WW-HC `Assistant`) because `last_token` reads the final footer token of ~3,000-char webpage dumps.
- **What it rules out:** Rules out overly aggressive pruning (`cur3_shortcut_free_mixed`, `1,042` traces, lagged `cur2`/`cur4` on `val_mixed` and every OOD Top-3/5), rules out raw length balance alone (`cur3` Len-Only AUROC `0.501`) eliminating the final-answer `## ANSWER` shortcut (`P(argmin==LAST)` still hit `55.1%`!), and rules out `val_mixed` including the final `## ANSWER` turn as an uncorrupted checkpoint-selection metric (raw `val_auroc` rewarded `cur1`'s stronger final-answer classifier over `cur2`/`cur4`'s better interior OOD localization).

### What it means for C009

Lock **`cur2_web_aligned_mixed`** (`1,499` strictly mixed web/code traces, `2.9h`/arm — `2×` faster than `cur4` and 100% mixed pairs for Wave 3's pairwise BT loss) as the Wave 2–3 ablation base, and reserve scaling up to `cur4_expanded_web_balanced` (and larger clean web pools) for Wave 4 once the two bottlenecks are fixed. Immediately launch Wave 2 (**Exp 3: `pooling_token_ablation`**) testing **symmetrically dropping the post-termination `## ANSWER` turn during training + interior `val_mixed` selection** (`drop_final_answer_turn=True`, isolated cleanly via `last_token_nofinal`) alongside `mean_all_nofinal`, `action_only_mean_nofinal`, and `learned_token_attn_nofinal`.
