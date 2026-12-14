# Worklog: step_supervised_lora (C005 Matched-Architecture Step-Label Ceiling)

## Run card

```text
Run:      C005 matched-architecture step-level supervised PRM ceiling (Qwen3.5-9B LoRA + StepValueHead on PRM800K step labels)
Command:  sbatch --dependency=afterany:1136474 scripts/experiments/c005_discriminative_step_lora/step_supervised_lora/job.sbatch  (Slurm 1136475, PA100q node03)
Needs:    4x A100 (PA100q), 01:28:40 wall-clock (77.9m 2-epoch train + 9m 4-split scoring)
Writes:   assets/experiments/c005_discriminative_step_lora/step_supervised_lora/{checkpoints,scores,results.json,summary.md,.done}
Smoke:    passed, 16 train / 8 val / 16 eval traces, 4x A100 (val_step_nll 2.34 -> 1.96)
Resume:   yes, checkpoint + per-shard score resume
Decides:  Establishes exact architectural upper bound on Qwen3.5-9B LoRA + StepValueHead across PRM800K, ProcessBench OOD, and ActPRM OOD
```

## What was run

Trained the exact same architecture as Arms 1–3 (`Qwen/Qwen3.5-9B` bf16, `lm_head` deleted, 43.28M LoRA params across 248 layers + 12,289 float32 `StepValueHead` params, `init_bias=+2.2`, `lr_lora=5e-5`, `lr_head=5e-4`, 2 epochs = 518 steps) on PRM800K `train_mc` (`8,301` traces: `7,135` with human earliest error `first_error_step >= 0`, `1,166` error-free) using exact prefix-valid per-step BCE ($\sum_{t<t^\star}\mathrm{softplus}(-z_t) + \mathbb{I}[t^\star\ge 0]\mathrm{softplus}(z_{t^\star})$, post-error steps $t > t^\star$ masked). Best checkpoint selected by lowest `prm800k_val` prefix-valid step NLL (`step 215/518`, `val_step_nll=1.3822`, `val_outcome_auroc=0.926`). Verified `.done` present, `exit 0:0`, and exact coverage across all 4 evaluation splits (`11,632` traces).

## Results

Artifact paths: [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/step_supervised_lora/results.json), [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/step_supervised_lora/summary.md).

| Method (`Qwen3.5-9B` LoRA + `StepValueHead`) | Readout | Val AUROC | PRM800K Step@1 (early) | PRM800K AUROC-1st | PRM800K Offset | PRM800K `p_hat=0` / `mixed` | PB OOD Loc (AUROC-1st) | PB Macro F1 (Youden / raw-F1) | ActPRM OOD Step@1 (early) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`step_supervised_lora` (step labels)** | `first_error_post` | 0.926 | **0.608 (0.609)** | **0.899** | -0.48 | 0.578 / 0.640 | **0.688** (0.911) | **0.704** (`max`: 0.712) / 0.477 | **0.539 (0.529)** |
| `step_supervised_lora` (step labels) | `neg_logit` | 0.926 | 0.457 (0.451) | 0.830 | +2.20 | 0.406 / 0.513 | 0.421 (0.787) | — | 0.402 (0.369) |
| *Ref: `divergence_aligned` (outcome-only)* | `first_error_post` | *0.933* | *0.457 (0.453)* | *0.827* | *+0.69* | *0.429 / 0.487* | *0.606 (0.859)* | *0.643 / 0.453* | *0.440 (0.435)* |
| *Ref: `pooled_survival` (outcome-only)* | `first_error_post` | *0.955* | *0.428 (0.421)* | *0.803* | *+1.57* | *0.388 / 0.471* | *0.595 (0.860)* | *0.598 / 0.395* | *0.430 (0.424)* |

- **ProcessBench OOD subset breakdown (`step_supervised_lora`, Loc Step@1 / Youden-J Macro F1):** GSM8K `0.802` / `0.713`, MATH `0.722` / `0.746`, OlympiadBench `0.673` / `0.696`, Omni-MATH `0.642` / `0.662` (micro `acc_err=0.595`, `acc_cor=0.879`).
- **Step-validity logit diagnostics (`z_pass / z_pre / z_err / z_post`):** PRM800K `+3.66 / +3.53 / -0.46 / +1.47`, ProcessBench OOD `+3.40 / +3.56 / -0.45 / +0.73`, ActPRM OOD `+3.26 / +3.68 / +0.09 / +1.13`.

## Insight & what it rules out

1. **Establishes the exact matched-architecture ceiling on `Qwen3.5-9B` LoRA:** Full step-level supervision lifts the same 43.29M-param architecture to `0.608` PRM800K, `0.688` PB OOD Loc / `0.704` PB Macro F1, and `0.539` ActPRM OOD—confirming that our outcome-only `divergence_aligned` LoRA (zero step labels) already captures **75.2%** of the in-domain PRM800K ceiling (`0.457 / 0.608`), **88.1%** of the ProcessBench OOD localization ceiling (`0.606 / 0.688`), **91.3%** of the ProcessBench Macro F1 ceiling (`0.643 / 0.704`), and **81.6%** of the ActPRM OOD ceiling (`0.440 / 0.539`).
2. **Independently confirms both methodological choices (`first_error_post` and Youden-J calibration):** Even with full step-level supervision, `first_error_post` outperforms raw `neg_logit` by `+15.1` pts on PRM800K (`0.457 → 0.608`) and `+26.7` pts on ProcessBench (`0.421 → 0.688`), and raw-F1 calibration on 90%-failure `prm800k_val` collapses ProcessBench Macro F1 even for the supervised ceiling (`0.704 → 0.477`, `acc_cor 0.879 → 0.362`).
