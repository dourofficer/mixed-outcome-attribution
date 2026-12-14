# Worklog: `a0_oat_baseline` (`A0`: Official OAT Success-Only Baseline)

- **Campaign / Node:** `C005_discriminative_step_lora` / `D006`
- **Status:** **COMPLETE** (`.done` verified `2026-12-11 22:40:42`, Slurm job `1137230`, 1× RTX A6000 48GB `RTXA6Kq node15`, total walltime `3h51m`)
- **Code & Config:** [run.py](../../../../src/experiments/c005_discriminative_step_lora/a0_oat_baseline/run.py), [config.yaml](../../../../scripts/experiments/c005_discriminative_step_lora/a0_oat_baseline/config.yaml)
- **Official Upstream:** `third_party/OAT/` cloned from `https://github.com/deeplearning-wisc/OAT` (Yeh et al., NeurIPS 2026); exact `OATModel` (Question-conditioned Gated Neural CDE with L2-normalized tanh control gate, `_HiddenBridgeODEFunc`, `hermite_cubic_coefficients_with_backward_differences`, Euler solver), `fit_pca`, standardization, and OOD `apply_coral_alignment` imported directly.
- **Artifacts:** [results.json](../../../../assets/experiments/c005_discriminative_step_lora/a0_oat_baseline/results.json), [summary.md](../../../../assets/experiments/c005_discriminative_step_lora/a0_oat_baseline/summary.md), [slurm_1137230.out](../../../../assets/experiments/c005_discriminative_step_lora/a0_oat_baseline/slurm_1137230.out)

## Setup

- **Data (exact mirror of `R1` step-supervised budget, success-only):**
  - Train: `10,000` clean passing traces (`Block A` passes + `Block B` passes from `actprm_clean_mixed_10k_v1.yaml`; zero failed traces).
  - Val: `1,095` clean passing traces from `actprm_clean_val` (early stopping only).
  - Test: failed traces on `actprm_clean_test` (`846`), locked `actprm_test` (`1,722`), `prm800k_test` (`2,013`, raw & `+CORAL`), and `processbench_test` (`2,221`, raw & `+CORAL`).
- **Representations & Training:** Frozen `Qwen/Qwen3.5-9B` last-layer mean-pooled per span (`h_Q, h_1, ..., h_T`; extraction `39.3m`) → PCA-64 (`68.01%` explained variance) → train-set standardization → 3 seeds (`42, 43, 44`), `lr=1e-4`, `weight_decay=1e-5`, `batch_size=32`, `30` epochs (`9,360` optimizer steps/seed, `3×–9×` more updates than official OAT's 300 epochs on ~100–300 traces). Best val MSE settled tightly across all 3 seeds (`40.74`, `40.74`, `41.06` out of `64.0` standardized total variance).

## Verified 3-Seed Results (`mean ± std`)

| Eval Split | `n_failed` | Step@1 (`all`) | Step@1 (`early`) | Step@1±1 | MRR | AUROC-1st | Offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `actprm_clean_test` | `846` | **`0.099`** ± `0.001` | `0.105` ± `0.001` | `0.359` | `0.319` | **`0.490`** ± `0.005` | `-0.12` |
| `actprm_test` | `1,722` | **`0.106`** ± `0.001` | `0.105` ± `0.001` | `0.357` | `0.320` | **`0.486`** ± `0.002` | `-0.15` |
| `prm800k_test` (raw) | `2,013` | **`0.034`** ± `0.002` | `0.025` ± `0.001` | `0.136` | `0.218` | **`0.455`** ± `0.002` | `+5.14` |
| `prm800k_test_coral` | `2,013` | **`0.067`** ± `0.002` | `0.059` ± `0.003` | `0.228` | `0.238` | **`0.442`** ± `0.003` | `+3.25` |
| `processbench_test` (raw) | `2,221` | **`0.178`** ± `0.003` | `0.176` ± `0.004` | `0.458` | `0.408` | **`0.550`** ± `0.000` | `+1.22` |
| `processbench_test_coral` | `2,221` | **`0.130`** ± `0.001` | `0.128` ± `0.001` | `0.408` | `0.356` | **`0.477`** ± `0.001` | `+1.19` |

## Diagnostic & Scientific Analysis

Offline audit of `oat_seed42.pt` on `val_pass` vs `actprm_clean_test` confirmed that near-chance localization is **not** a bug or positional collapse, and reflects a fundamental domain mismatch of one-class latent dynamics on single-model math reasoning:

- **Trajectory-level pass-vs-fail separation is near chance:** `val_pass` mean anomaly score = `43.96` vs `actprm_clean_test` fail mean = `44.58` (**AUROC = `0.526`**; max-score AUROC = `0.526`).
- **First error steps are *not* latent outliers:** `pre_err = 46.49`, **`AT_first_err = 43.45`**, `post_err = 48.61`. Subtle algebraic/sign errors are locally smooth continuations for the base LLM (high likelihood, low latent prediction error), whereas valid creative reasoning transitions can induce larger PCA-64 jumps.
- **Same result under OAT's own pooled step-AUROC metric** (`third_party/OAT/evaluate.py`): `raw = 0.459`, `MAD-norm = 0.500`.
- **Implication for C005:** Modeling only passing trajectories (`A0`: `0.099` ActPRM / `0.034` PRM800K / `0.178` PB) fails to localize math reasoning errors; **discriminative pass-vs-fail outcome contrast** (`A1`: `0.330` → `A2`: `0.418` → `A5/A6`: `0.461–0.463`) is strictly required.
