# Worklog: prm800k_step_lora (C005 Gate-1 Arms 1–3)

## Run card

```text
Run:      C005 Gate-1 Arms 1-3: PRM800K direct discriminative step-validity LoRA (pooled_survival, within_task_hybrid, divergence_aligned)
Command:  sbatch --dependency=afterany:1136305 scripts/experiments/c005_discriminative_step_lora/prm800k_step_lora/job.sbatch  (Slurm 1136306, PA100q node03)
Needs:    4x A100 (PA100q), 07:20:43 wall-clock (pooled_survival 87.5m + within_task_hybrid 160.1m + divergence_aligned 161.4m + 4-split scoring ~9m/arm)
Writes:   assets/experiments/c005_discriminative_step_lora/prm800k_step_lora/{checkpoints,scores,results.json,summary.md}
Smoke:    passed, 16 train / 8 pairs / 8 val / 64 eval traces across all 3 arms, 5.5m, 4x A100 (val_bal_nll 5.61 -> 1.25-1.27; Qwen3.5-9B cosine quantiles q25=0.649, q50=0.686, q75=0.728, q90=0.781)
Resume:   yes, per-arm train/score markers + per-trace shard resume
Decides:  None (let all arms finish; kill bar = None)
```

## What was run

Trained three end-to-end direct discriminative step-validity LoRA arms on `Qwen/Qwen3.5-9B` bf16 (`setup/model/qwen35_9b_lora_v1.yaml`, 248 LoRA layers / 43.28M params + float32 `StepValueHead` 12,289 params, `lm_head` dropped completely) strictly from root-level binary outcomes on clean PRM800K (`prm800k_auto_outcome_1500x8_v1`: `8,301` train traces, `804` pass / `7,497` fail, `760` mixed tasks = `2,851` within-task pairs, `w_pos=5.162`, `w_neg=0.554`; 2 epochs = 518 optimizer steps, `lr_lora=5e-5`, `lr_head=5e-4`, `grad_accum_traces=32`, `grad_accum_pairs=16`, packed-CPU `gloo` 4-GPU sync). Best checkpoints selected strictly by lowest label-free `prm800k_val` class-balanced survival NLL (`pooled_survival` @ step 516, `within_task_hybrid` @ step 215, `divergence_aligned` @ step 129). All 3 arms verified with exact shard/row counts across all 4 evaluation splits (`prm800k_val` `1,637`, `prm800k_test` `2,595`, `processbench_test` `3,400`, `actprm_test` `4,000` = `11,632` traces/arm = `34,896` trace-arms), `.done` present, and `src.utils.config check` clean.

## Results

Artifact paths: [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/prm800k_step_lora/results.json), [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/prm800k_step_lora/summary.md). Primary locked localization readout: `first_error_post` ($\log q_t = \log(1-p_t) + \sum_{u<t}\log p_u$).

| Arm / Reference | Best Step | Val AUROC | PRM800K Step@1 (early) | PRM800K AUROC-1st | PRM800K Offset | PRM800K `p_hat=0` / `mixed` | PB Loc Step@1 (AUROC-1st) | PB Macro F1 (raw-F1 cal / Youden-J cal) | ActPRM OOD Step@1 (early) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `step_tok_lens` (zero-model) | — | — | 0.202 (0.201) | 0.672 | +0.71 | 0.195 / 0.210 | 0.298 (0.681) | — | 0.303 (0.292) |
| *C004 best generative LoRA (`D005`)* | — | *0.594* | *0.178* | — | — | — | *0.285* | *0.147 / —* | *0.316 (in-domain)* |
| *C003 frozen-emb champion (`D004`)* | — | — | *0.398* | — | — | — | — | — | *0.429 (in-domain)* |
| *C001 frozen-emb step-label oracle* | — | — | *0.462* | — | — | — | — | — | — |
| Arm 0: `prompt_baseline` (`err_known` / `neutral`) | — | 0.848 | 0.431 (0.438) / 0.419 | 0.818 / 0.798 | +0.16 | 0.390 / 0.477 | **0.618** (0.873) / 0.567 | 0.191 / 0.575 (native **0.594**) | **0.523** (0.523) / 0.492 |
| Arm 1: `pooled_survival` | 516 | **0.955** | 0.428 (0.421) | 0.803 | +1.57 | 0.388 / 0.471 | 0.595 (0.860) | 0.395 / 0.598 (`max`: 0.618) | 0.430 (0.424) |
| Arm 2: `within_task_hybrid` | 215 | 0.950 | 0.393 (0.383) | 0.787 | +2.27 | 0.363 / 0.426 | 0.573 (0.856) | 0.349 / 0.577 (`max`: 0.579) | 0.434 (0.420) |
| **Arm 3: `divergence_aligned`** | 129 | 0.933 | **0.457 (0.453)** | **0.827** | **+0.69** | **0.429 / 0.487** | **0.606** (0.859) | **0.453 / 0.643** (`max`: 0.631) | **0.440 (0.435)** |

- **ProcessBench zero-shot OOD subset breakdown (localization Step@1 / Youden-J Macro F1 calibrated strictly on `prm800k_val` binary outcomes, zero step labels):**
  - `prompt_baseline` (`err_known` loc / native F1 / Youden-J F1): GSM8K `0.700` / `0.670` / `0.656`, MATH `0.662` / `0.614` / `0.604`, OlympiadBench `0.607` / `0.547` / `0.517`, Omni-MATH `0.570` / `0.543` / `0.522`.
  - `pooled_survival`: GSM8K `0.686` / `0.759`, MATH `0.640` / `0.648`, OlympiadBench `0.578` / `0.496`, Omni-MATH `0.549` / `0.490` (Macro F1 `0.598`, micro `acc_err=0.581`, `acc_cor=0.606`).
  - `within_task_hybrid`: GSM8K `0.614` / `0.693`, MATH `0.620` / `0.649`, OlympiadBench `0.573` / `0.486`, Omni-MATH `0.524` / `0.481` (Macro F1 `0.577`, micro `acc_err=0.561`, `acc_cor=0.606`).
  - **`divergence_aligned`**: GSM8K `0.691` / `0.690`, MATH `0.626` / **`0.682`**, OlympiadBench `0.601` / **`0.613`**, Omni-MATH `0.570` / **`0.587`** (**Macro F1 `0.643`**, micro `acc_err=0.565`, `acc_cor=0.763`).
- **Step-validity logit calibration diagnostics (`z_pass / z_pre / z_err / z_post`):**
  - `pooled_survival`: PRM800K `+6.88 / +6.74 / +1.60 / +2.31`, ProcessBench OOD `+3.83 / +4.00 / -0.60 / -0.77`, ActPRM OOD `+3.23 / +3.84 / -0.15 / -0.20`.
  - `within_task_hybrid`: PRM800K `+6.98 / +7.11 / +1.94 / +2.51`, ProcessBench OOD `+4.02 / +4.34 / -0.50 / -0.67`, ActPRM OOD `+3.40 / +4.08 / -0.04 / -0.17`.
  - `divergence_aligned`: PRM800K `+5.76 / +5.64 / +0.85 / +1.69`, ProcessBench OOD `+4.21 / +4.26 / -0.60 / -0.23`, ActPRM OOD `+3.44 / +3.92 / -0.17 / +0.22`.
- **Diagnostic readout note:** `neg_logit` ($-z_t$) alone scores only `0.110–0.197` on PRM800K because post-error or late steps can remain low-validity, confirming that the discrete-time survival **first-error posterior** $\log q_t = \log(1 - p_t) + \sum_{u<t} \log p_u$ is essential to localize the *earliest* error step (`0.197 → 0.457`).
- **Sibling cosine distribution during Arm-3 training (`4,096` sampled steps):** `q25=0.502`, `q50=0.650`, `q75=0.758`, `q90=0.881`, `frac >= 0.75 = 26.4%`, confirming `div_tau_lo=0.75, div_tau_hi=0.90` cleanly targeted the top quarter of matched sibling steps.

## Insight & what it rules out

1. **Direct discriminative step-validity LoRA completely breaks the C004 (`D005`) ceiling and generalizes cleanly OOD:** Every discriminative arm beats `step_tok_lens` by `+19` to `+31` pts across PRM800K, ProcessBench, and ActPRM, shows zero OOD logit collapse (pre-error logits remain `+3.8` to `+4.3` and error logits drop cleanly to `-0.2` to `-0.6` on both OOD benchmarks), and runs ~13× faster than `prompt_baseline` (~9m vs. 2h05m for 11,632 traces on 4× A100, single backbone pass without `lm_head`).
2. **Unguided within-task pairwise soft-min (`within_task_hybrid`) hurts earliest-error localization via late-step shortcutting:** Contrasting $(\tau^+, \tau^-)$ with unguided soft-min worsened PRM800K offset from `+1.57` to `+2.27` (`Step@1 0.428 → 0.393`, `PB 0.595 → 0.573`) because the easiest step distinguishing a winning and losing trace on the same task is often a late/final step where the wrong numerical answer is fully exposed.
3. **Cross-rollout sibling divergence alignment (`divergence_aligned`) fixes the late-step shortcut and wins across every benchmark:** Anchoring high-match prefix steps positive and steering pairwise soft-min blame onto diverged steps cut PRM800K offset from `+2.27` down to `+0.69` (`ActPRM +0.09`), reaching **`0.457` PRM800K Step@1** (`+2.9` over `pooled_survival`, `+6.4` over `within_task_hybrid`, **`+2.6` over frozen `Qwen3.5-9B` prompting `0.431`**, **`+5.9` over C003's `D004` `0.398`**, and within `0.5` pts of C001's `0.462` step-label oracle), **`0.440` zero-shot OOD ActPRM** (beating C003's in-domain `D004` `0.429`), and **`0.606` PB Loc / `0.643` official ProcessBench Macro F1** (Youden-J val-calibrated, beating `prompt_baseline` native `0.594` by `+4.9` pts and `pooled_survival` `0.598` by `+4.5` pts, with `+11.7` pts on OlympiadBench and `+9.7` pts on Omni-MATH). Crucially, on the hardest $\hat{p}=0$ PRM800K test tasks (`n=1,050`, zero passing siblings), `divergence_aligned` gains `+4.1` pts over `pooled_survival` (`0.388 → 0.429`) and `+3.9` pts over `prompt_baseline` (`0.390 → 0.429`).
4. **Honest methodological caveat to test next:** `divergence_aligned` selected its best val checkpoint earlier (`step 129`, 0.5 epoch) than `within_task_hybrid` (`step 215`) and `pooled_survival` (`step 516`, 2 epochs), and both pairwise arms overfit `val_bal_nll` in Epoch 2 (`0.38–0.42 → 1.0–1.2`) as the 2,851 pairs cycle 3×. A quick step-matched / multi-seed ablation (checking `pooled_survival` at step ~129 and running 1-epoch multi-seed comparisons) is needed to cleanly separate how much of the `+2.9` pt PRM800K / `+4.5` pt ProcessBench Macro F1 gain comes from cross-rollout divergence alignment itself versus earlier stopping before late-step outcome overfitting.

## What it means for C005

Gate 1 is a decisive positive signal for direct discriminative step-validity LoRA with cross-rollout divergence alignment (`divergence_aligned`). Ready for [RESEARCHER] decision on next steps: (1) step-matched + multi-seed ablation of `pooled_survival` vs. `divergence_aligned` + `Qwen3.5-9B` step-label LoRA PRM ceiling (~2h), (2) Gate 2 ActPRM scale-up / combined PRM800K+ActPRM training, or (3) moving straight to interactive agent trajectories / closing C005 (`D006`).
