# Worklog: gate2_actprm_scaleup (C005 Uncleaned ActPRM & Combined Scale-Up — Arm 4 Canceled on Kill Bar)

## Run card

```text
Run:      C005 Gate-2 scale-up & noise-robustness test on uncleaned ActPRM (actprm_auto_outcome_k2_v1, 24k traces) and Combined PRM800K+ActPRM (32.3k traces)
Command:  sbatch scripts/experiments/c005_discriminative_step_lora/gate2_actprm_scaleup/job.sbatch  (Slurm 1136478, PA100q node02; Arm 4 canceled after Arms 1–3 completed)
Needs:    4x A100 (PA100q), 12:30:19 wall-clock (Arms 1–3 trained & scored; Arm 4 canceled)
Writes:   assets/experiments/c005_discriminative_step_lora/gate2_actprm_scaleup/{checkpoints,scores,results.json,summary.md}
Smoke:    passed, 4x A100 (PA100q node03)
Resume:   yes, per-arm checkpoint and score marker skip
Decides:  Tests whether noisy automatic ActPRM outcomes (~30.8% y=0/fe=-1 and ~30.5% y=1/fe>=0 disagreement) scale survival MIL; Arm 4 canceled on kill bar (excluded from main report; retained for C003 comparison)
```

## What was run

Trained three of the four planned single-seed (`20261209`) 1-epoch cosine arms under identical `Qwen3.5-9B` bf16 LoRA (`r=16, alpha=32`) + `StepValueHead` architecture (`lr_lora=5e-5`, `lr_head=5e-4`, `grad_accum_traces=32`, `grad_accum_pairs=8`, `lambda_pair=0.5`, `div_gamma=1.5`, `div_match_anchor_weight=0.25`):
1. `actprm_pooled_survival` (`24,000` ActPRM traces, `750` steps, `184.6m`, best `val_bal_nll=0.5216` @ step `500`),
2. `actprm_divergence_aligned` (`24,000` ActPRM traces, `1,647` mixed pairs, `750` steps, `276.1m`, best `val_bal_nll=0.5612` @ step `500`),
3. `combined_pooled_survival` (`32,301` PRM800K+ActPRM traces, `1,009` steps, `223.3m`, best `val_bal_nll=0.4109` @ step `1009`).

All three completed arms were scored across the full locked splits (`prm800k_val` `1,637`, `prm800k_test` `2,595` / `2,013` fails, `processbench_test` `3,400` / `2,221` fails, `actprm_test` `4,000` / `1,722` fails, plus `actprm_val` `6,000`) and evaluated via `gate2_actprm_scaleup.evaluate`. Arm 4 (`combined_divergence_aligned`, Slurm `1136478` + safety-net `1136867`) was **canceled on kill bar** (confirmed by `[RESEARCHER]` on 2026-12-11) once Arms 1–3 established catastrophic terminal-step shortcut collapse from ActPRM's uncleaned outcome grader.

## Results

Artifact paths: [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/gate2_actprm_scaleup/results.json), [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/gate2_actprm_scaleup/summary.md).

| Arm (`seed=20261209`) | Best Step | Val AUROC (cal split) | PRM800K Step@1 (early) | PB OOD Loc | PB Macro F1 (Youden / raw) | ActPRM Step@1 (early) | ActPRM Offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `actprm_pooled_survival` | 500 | 0.836 (`actprm_val`) | **0.029** (0.002) | **0.041** | **0.078** / 0.084 | **0.073** (0.000) | +3.90 |
| `actprm_divergence_aligned` | 500 | 0.826 (`actprm_val`) | **0.193** (0.174) | **0.215** | **0.271** / 0.289 | **0.211** (0.160) | +2.61 |
| `combined_pooled_survival` | 1009 | 0.955 (`prm800k_val`) | **0.326** (0.311) | **0.114** | **0.138** / 0.199 | **0.080** (0.009) | +3.78 |
| `combined_divergence_aligned` | — | — | *canceled (kill bar)* | *canceled* | *canceled* | *canceled* | — |

## Insight & what it rules out

1. **Catastrophic Terminal-Step Shortcut Collapse under noisy automatic final-answer grading:** Auditing `actprm_auto_outcome_k2_v1` `train_mc` (`24,000` traces) revealed `4,609` (`30.8%` of fails) with `outcome_y=0, first_error_step=-1` (`41.0%` symbolic/LaTeX/text answers rejected by `splits.py`'s numeric-only `try_numeric` regex; `1,426` tasks where both rollouts had `fe=-1` yet both got `y=0`) and `2,748` (`30.5%` of passes) with `outcome_y=1, first_error_step>=0` (`27.4%` MCQ `A–E` lucky guesses). Because `99.5%` of ActPRM traces place `\boxed{...}` in the final step, `actprm_pooled_survival` achieved `0.836` outcome AUROC simply by collapsing to a last-step `\boxed{...}` classifier (mean step logits on PRM800K: `first=+4.57, mid=+3.80, last=-0.78`), collapsing early-error localization to `0.000` ActPRM / `0.002` PRM800K / `0.041` ProcessBench.
2. **Sibling divergence strongly resists collapse (`+14` to `+17` pts) but cannot overcome 30% grader noise:** `actprm_divergence_aligned` lifted `actprm_pooled_survival` from `0.029 → 0.193` PRM800K (`+16.4`), `0.041 → 0.215` ProcessBench (`+17.4`), and `0.073 → 0.211` ActPRM (`+13.8`, `0.000 → 0.160` early), yet remained far below PRM800K-only models (`0.491–0.500` PRM800K, `0.594–0.598` PB Loc, `0.444–0.446` ActPRM OOD).
3. **Mixing noisy ActPRM with clean PRM800K poisons `pooled_survival`:** Despite `0.955` `prm800k_val` outcome AUROC, `combined_pooled_survival` dropped `-13.7` pts on PRM800K (`0.463 → 0.326`), `-46.9` pts on ProcessBench (`0.583 → 0.114`), and collapsed to `0.080` (`0.009` early, `+3.78` offset) on ActPRM—ruling out naive scale-up with noisy regex-graded outcomes.

## What it means for C005

Retained in the campaign record for comparison against C003's frozen-embedding ActPRM results (`D004`), but **excluded from the main C005 report** per `[RESEARCHER]` direction. Extending C005 next with a **cleaned ActPRM dataset** constructed from the `198,558` eligible $K=2$ ActPRM tasks via an upgraded symbolic math verifier, `gold_answer`/`\boxed{}` filtering (dropping MCQs, Yes/No, True/False, unparseable text proofs, missing `\boxed{}`), and removal of `outcome_y` vs. `first_error_step` disagreements (emulating a strong outcome verifier).
