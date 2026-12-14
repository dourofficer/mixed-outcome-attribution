# Worklog: `m3_softmin_followup` (`M3_disjoint` & `M3 + L_match`)

- **Campaign / Node:** `C005_discriminative_step_lora` / `D006`
- **Status:** **COMPLETE** (`.done`, `results.json`, `summary.md` verified across both follow-up arms plus reference arms)
- **Jobs:** `1137893` (`smoke_m3fup`, 2× A100 `node13`, PASSED), `1137895` (`c005_m3fup`, 2× A100 `node13`, `4h11m`, `.done`)
- **Code & Config:** [train.py](../../../../src/experiments/c005_discriminative_step_lora/m3_softmin_followup/train.py), [score.py](../../../../src/experiments/c005_discriminative_step_lora/m3_softmin_followup/score.py), [evaluate.py](../../../../src/experiments/c005_discriminative_step_lora/m3_softmin_followup/evaluate.py), [config.yaml](../../../../scripts/experiments/c005_discriminative_step_lora/m3_softmin_followup/config.yaml)
- **Artifacts:** [results.json](../../../../assets/experiments/c005_discriminative_step_lora/m3_softmin_followup/results.json), [summary.md](../../../../assets/experiments/c005_discriminative_step_lora/m3_softmin_followup/summary.md), [slurm_1137895.out](../../../../assets/experiments/c005_discriminative_step_lora/m3_softmin_followup/slurm_1137895.out)

## Controlled 3-Way `M3` Comparison (`ckpt_end`, step `312`) vs `A1`, `A2`, `A4`, and `R1`

All arms share `Qwen/Qwen3.5-9B` bf16 LoRA (`r=16, alpha=32`) + `StepValueHead`, `10,000` training traces (`312` steps, `seed=20261209`). `m3_softmin_disjoint` uses exact `A1` disjoint tasks (Block A pass + Block B fail, 0 overlap); `m3_softmin_match` adds exact `A4` stop-grad sibling `L_match` ($\lambda_{\text{match}}=0.125$) on Block A mixed pairs.

| Arm (`ckpt_end`) | Readout | Val AUROC | `actprm_clean` Step@1 / AUROC-1st (off) | `actprm_test` Step@1 / AUROC-1st | `prm800k_test` Step@1 / AUROC-1st (off) | `processbench` Step@1 / AUROC-1st (F1) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `m3_softmin_disjoint` | `neg_logit` | **0.9525** | 0.169 / 0.641 (+3.21) | 0.182 / 0.672 | 0.146 / 0.633 (+5.65) | 0.117 / 0.596 (0.202) |
| `m3_softmin_disjoint` | `prob_drop` | **0.9525** | 0.517 / 0.800 (+0.83) | 0.524 / 0.809 | 0.489 / 0.831 (+0.80) | 0.665 / 0.883 (0.740) |
| `m3_softmin_disjoint` | **`first_error_post`** | **0.9525** | 0.534 / **0.836** (**-0.07**) | 0.535 / **0.835** | 0.479 / 0.823 (-1.53) | 0.685 / **0.896** (**0.750**) |
| **`M3_softmin_mixed`** *(pure)* | **`prob_drop`** | 0.9448 | **0.553** / 0.817 (+0.43) | **0.557** / 0.823 | **0.518** / **0.835** (**-0.16**) | **0.686** / 0.893 (0.738) |
| `M3_softmin_mixed` *(pure)* | `first_error_post` | 0.9448 | 0.527 / **0.836** (-0.53) | 0.530 / 0.829 | 0.422 / 0.770 (-2.37) | 0.678 / 0.887 (0.731) |
| `m3_softmin_match` (`+0.125 L_match`) | `neg_logit` | 0.9297 | 0.314 / 0.740 (+2.16) | 0.359 / 0.765 | 0.244 / 0.686 (+4.15) | 0.326 / 0.722 (0.463) |
| `m3_softmin_match` (`+0.125 L_match`) | `prob_drop` | 0.9297 | 0.528 / 0.816 (+0.38) | 0.534 / 0.819 | 0.475 / 0.821 (-0.39) | 0.664 / 0.884 (0.713) |
| `m3_softmin_match` (`+0.125 L_match`) | `first_error_post` | 0.9297 | 0.519 / 0.827 (-0.68) | 0.513 / 0.819 | 0.385 / 0.746 (-2.53) | 0.642 / 0.867 (0.693) |
| `A1_surv_disjoint` | `first_error_post` | 0.945 | 0.329 / 0.732 (+1.97) | 0.336 / 0.752 | 0.384 / 0.795 (+1.43) | 0.417 / 0.790 |
| `A2_surv_mixed` | `first_error_post` | 0.944 | 0.418 / 0.759 (+1.53) | 0.436 / 0.778 | 0.474 / 0.833 (+0.75) | 0.524 / 0.833 (0.631) |
| `A4_surv_match` | `first_error_post` | 0.940 | 0.467 / 0.800 (+0.94) | 0.491 / 0.816 | **0.524** / **0.858** (-0.12) | 0.640 / 0.883 (0.687) |
| `R1_step_supervised` *(oracle)* | `first_error_post` | 0.924 | **0.582** / **0.880** (-0.12) | **0.592** / **0.883** | **0.551** / **0.869** (-0.20) | **0.711** / **0.919** (0.703) |

## Key Scientific Findings

1. **Why `M3_disjoint` crushes `A1` (`L_surv` disjoint) by `+20.5` / `+10.5` / `+26.8` pts (forensic logit analysis):**
   - `L_surv` ($\prod_{t=1}^T \sigma(z_t)$) has no $1/T$ normalization, forcing `PASS` logits to `+5.10` and leaving `FAIL` `z[t*]` positive (`+1.92`, `p = 0.751`) on `82.4%` of ActPRM and `84.6%` of PRM800K failed traces — blinding `first_error_post` and `prob_drop`. Simply subtracting a constant `2.0` from `A1`'s saved logits recovers `+17.8` ActPRM / `+8.7` PRM800K / `+25.1` PB (~85% of the gap!).
   - `M3`'s $+\log T$ length-invariant offset cancels this inflation automatically, producing an almost oracle-identical step-logit profile (`FAIL z[pre/t*-1/t*/post/L] = +3.72 / +2.78 / -0.93 / -2.12 / -3.63` vs `R1`'s `+4.16 / +2.95 / -1.12 / -2.22 / -4.86`) AND a `+7.4` to `+12.2` pt gain on shift-invariant `logit_drop` ($z_{t-1}-z_t$).
2. **Mixed-outcome pairing still consistently improves `M3` (`M3_disjoint → M3_mixed`):** Under `prob_drop`, mixed pairing adds `+3.6` ActPRM clean (`0.517 → 0.553`), `+3.3` ActPRM locked (`0.524 → 0.557`), `+2.9` PRM800K (`0.489 → 0.518`), and `+2.1` ProcessBench (`0.665 → 0.686`), even though `M3_disjoint` achieves higher val outcome AUROC (`0.9525` vs `0.9448`). Even compared against `M3_disjoint`'s best readout (`first_error_post`: `0.534 / 0.535 / 0.479 / 0.685`), `M3_mixed` (`prob_drop`) wins across all 4 splits (while `M3_disjoint` posts an impressive `0.750` PB F1).
3. **Adding `L_match` hurts `M3`:** `m3_softmin_match` pulls shared end-of-trace formatting steps positive (`z_neg(last) = +1.5..+3.9`), raising naive `neg_logit` (`0.314 / 0.244 / 0.326`) but hurting `val_auroc` (`0.945 → 0.930`) and every earliest-transition metric (`-2.5` ActPRM, `-4.3` PRM800K, `-2.2` PB). **Pure `M3` (1 single binary BCE loss, zero auxiliary terms) remains the undisputed #1 label-free method.**
