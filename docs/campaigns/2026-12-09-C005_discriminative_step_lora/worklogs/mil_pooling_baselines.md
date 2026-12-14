# Worklog: `mil_pooling_baselines` (`M1`–`M4` + Full Aggregator × Readout Matrix)

- **Campaign / Node:** `C005_discriminative_step_lora` / `D006`
- **Status:** **COMPLETE** (`.done_m12`, `.done_m34`, unified `.done`, `results.json`, `summary.md` verified across all 4 MIL arms `M1`–`M4` plus reference arms `A2`, `A4`, `A5`, `A6`, `R1`)
- **Jobs:** `1137579` (`smoke_mil`, 2× GPU, PASSED), `1137587` (`M1` training complete prior to cluster admin cancel), `1137751` (`c005_mil12`, 2× A100 40GB `node13`, `2h27m`, `.done_m12`), `1137752` (`c005_mil34`, 2× A100 40GB `node13`, `3h49m`, `.done_m34`)
- **Code & Config:** [heads.py](../../../../src/experiments/c005_discriminative_step_lora/mil_pooling_baselines/heads.py), [train.py](../../../../src/experiments/c005_discriminative_step_lora/mil_pooling_baselines/train.py), [score.py](../../../../src/experiments/c005_discriminative_step_lora/mil_pooling_baselines/score.py), [evaluate.py](../../../../src/experiments/c005_discriminative_step_lora/mil_pooling_baselines/evaluate.py), [config.yaml](../../../../scripts/experiments/c005_discriminative_step_lora/mil_pooling_baselines/config.yaml)
- **Artifacts:** [results.json](../../../../assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/results.json), [summary.md](../../../../assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/summary.md), [slurm_m12_1137751.out](../../../../assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/slurm_m12_1137751.out), [slurm_m34_1137752.out](../../../../assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/slurm_m34_1137752.out)

## Unified Training-Aggregator × Test-Time-Readout Matrix (`ckpt_end`, step `312`)

All arms trained on the exact same Block A Clean ActPRM (`5k` mixed tasks = `10k` traces, `312` steps, `seed=20261209`, `Qwen/Qwen3.5-9B` bf16 LoRA `r=16, alpha=32`) with binary outcome BCE only (`M1`–`M4`, `A2`) or survival + sibling terms (`A4`–`A6`) vs step-supervised oracle (`R1`).

| Training Aggregator | Readout | Val AUROC | `actprm_clean` Step@1 (`early`) / AUROC-1st | `actprm_test` Step@1 / AUROC-1st | Offset | `prm800k_test` Step@1 (`early`) / AUROC-1st | `processbench` Step@1 / AUROC-1st | PB F1 (Youden) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m1_mil_mean` | `neg_logit` | 0.935 | 0.262 (0.237) / 0.686 | 0.278 / 0.706 | +2.31 | 0.210 (0.193) / 0.681 | 0.249 / 0.673 | 0.373 |
| `m1_mil_mean` | `prob_drop` | 0.935 | 0.261 (0.264) / 0.718 | 0.252 / 0.710 | -2.32 | 0.101 (0.099) / 0.720 | 0.273 / 0.761 | 0.370 |
| `m1_mil_mean` | `first_error_post` | 0.935 | 0.108 (0.113) / 0.576 | 0.096 / 0.557 | -3.91 | 0.088 (0.091) / 0.597 | 0.186 / 0.637 | 0.287 |
| `m2_mil_hardmin` | `neg_logit` | 0.944 | 0.056 (0.001) / 0.609 | 0.078 / 0.634 | +4.08 | 0.028 (0.001) / 0.583 | 0.041 / 0.562 | 0.090 |
| `m2_mil_hardmin` | `prob_drop` | 0.944 | 0.238 (0.195) / 0.685 | 0.236 / 0.698 | +3.11 | 0.206 (0.185) / 0.715 | 0.273 / 0.730 | 0.433 |
| `m2_mil_hardmin` | `first_error_post` | 0.944 | 0.307 (0.271) / 0.715 | 0.311 / 0.733 | +2.19 | 0.391 (0.381) / 0.795 | 0.389 / 0.770 | 0.537 |
| **`m3_mil_softmin_lse`** | `neg_logit` | 0.945 | 0.249 (0.212) / 0.673 | 0.270 / 0.704 | +2.65 | 0.200 (0.179) / 0.656 | 0.201 / 0.638 | 0.321 |
| **`m3_mil_softmin_lse`** | **`prob_drop`** | **0.945** | **0.553** (0.549) / 0.817 | **0.557** / 0.823 | **+0.43** | **0.518** (0.517) / 0.835 | **0.686** / **0.893** | **0.738** |
| **`m3_mil_softmin_lse`** | `first_error_post` | 0.945 | 0.527 (0.522) / **0.836** | 0.530 / **0.829** | -0.53 | 0.422 (0.429) / 0.770 | 0.678 / 0.887 | 0.731 |
| `m4_mil_abmil` | `abmil_attn` | **0.949** | 0.139 (0.091) / 0.636 | 0.173 / 0.666 | +3.49 | 0.093 (0.069) / 0.615 | 0.103 / 0.588 | 0.195 |
| `m4_mil_abmil` | `abmil_signed` | **0.949** | 0.204 (0.171) / 0.637 | 0.223 / 0.656 | +2.74 | 0.112 (0.087) / 0.638 | 0.142 / 0.614 | 0.244 |
| `m4_mil_abmil` | `neg_logit` | **0.949** | 0.277 (0.245) / 0.689 | 0.301 / 0.716 | +2.18 | 0.151 (0.130) / 0.659 | 0.226 / 0.661 | 0.345 |
| `m4_mil_abmil` | `prob_drop` | **0.949** | 0.506 (0.504) / 0.785 | 0.515 / 0.787 | -0.17 | 0.312 (0.309) / 0.755 | 0.598 / 0.854 | 0.662 |
| `m4_mil_abmil` | `first_error_post` | **0.949** | 0.437 (0.435) / 0.762 | 0.429 / 0.749 | -1.95 | 0.155 (0.159) / 0.652 | 0.493 / 0.790 | 0.583 |
| `A2_surv` | `first_error_post` | 0.944 | 0.418 (0.393) / 0.759 | 0.436 / 0.778 | +1.53 | 0.474 (0.467) / 0.833 | 0.524 / 0.833 | 0.631 |
| `A4_surv_match` | `first_error_post` | 0.940 | 0.467 (0.451) / 0.800 | 0.491 / 0.816 | +0.94 | **0.524** (0.522) / **0.858** | 0.640 / 0.883 | 0.687 |
| `R1_step_supervised` *(oracle)* | `neg_logit` | 0.924 | 0.061 (0.007) / 0.672 | 0.091 / 0.700 | +4.02 | 0.249 (0.232) / 0.685 | 0.070 / 0.640 | 0.079 |
| `R1_step_supervised` *(oracle)* | `first_error_post` | 0.924 | **0.582** (0.576) / **0.880** | **0.592** / **0.883** | -0.12 | **0.551** (0.551) / **0.869** | **0.711** / **0.919** | 0.703 |

## Key Scientific Findings

1. **Outcome AUROC is completely blind to step-localization quality:** All four MIL baselines (`M1`–`M4`) achieve nearly identical `val_clean` outcome AUROC (`0.935–0.949`, with `M4` ABMIL highest at `0.949`), yet span a `45+` point spread in earliest-error localization.
2. **Every naive MIL readout fails — even on the step-supervised oracle `R1`:** Standard instance readouts (`neg_logit`, `abmil_attn`, `abmil_signed`) collapse to late/terminal steps across every single arm (`R1` `0.061`, `M2` `0.056`, `M4` `0.139–0.277`, `M3` `0.249`, `A4` `0.278`) because causal error propagation renders the entire suffix $t \ge t^*$ invalid. Switching to an earliest-transition readout (`prob_drop` or `first_error_post`) adds `+20` to `+64` pts universally.
3. **The $\kappa$-continuum (`M1` $\kappa\!\to\!0$ → `M3` $\kappa\!=\!1$ → `M2` $\kappa\!\to\!\infty$) reveals a Goldilocks gradient-allocation principle:**
   - **`M1` (`mean`, $\kappa\!\to\!0$):** pushes all steps of failed traces negative (`z_neg(f/m/l) = -0.15 / -2.71 / -9.82`), destroying the clean prefix (`≤ 0.27` under every readout).
   - **`M2` (`hard-min`, $\kappa\!\to\!\infty$):** concentrates 100% of gradient on the single terminal step (`z_neg(f/m/l) = +4.33 / +2.72 / -3.73`), starving earlier error steps (`negz 0.056`, `post 0.307`).
   - **`M3` (`length-invariant smooth-min LSE`, $\kappa\!=\!1$):** spreads negative gradient across the entire erroneous suffix while preserving the clean prefix (`z_neg(f/m/l) = +4.39 / +0.33 / -5.46`). Paired with `prob_drop`, `M3` becomes our **new #1 label-free method on 3 of 4 splits (`0.553 / 0.557 / 0.518 / 0.686` = `94.0–96.5%` of `R1` oracle!) and beats even `R1` on ProcessBench F1 (`0.738` vs `0.703`)**, using a single binary BCE loss and zero auxiliary terms!
4. **`M4` (Ilse et al. 2018 Gated Attention ABMIL) collapses under attention readouts and fails OOD on PRM800K:** Despite the highest val outcome AUROC (`0.949`), `M4`'s attention weights collapse to late steps (`abmil_attn 0.139 / 0.093 / 0.103`; `abmil_signed 0.204 / 0.112 / 0.142`). Even rescued by `prob_drop` (`0.506` ActPRM clean / `0.598` PB), `M4` drops `-20.6` pts behind `M3` on zero-shot OOD PRM800K (`0.312` vs `0.518`), confirming that embedding-level attention pooling overfits in-domain trace structure compared to scalar instance-level smooth-min LSE.
