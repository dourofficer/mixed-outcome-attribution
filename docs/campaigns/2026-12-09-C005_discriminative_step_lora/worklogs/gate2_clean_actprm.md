# Worklog: `gate2_clean_actprm` (`A2`, `A5`, `A6` on Clean 5k Mixed ActPRM)

- **Campaign / Node:** `C005_discriminative_step_lora` / `D006`
- **Status:** **COMPLETE** (`.done` verified `2026-12-11 22:59:45`, Slurm job `1137119`, 2× A100 40GB `NA10040q node13`, total walltime `6h02m`)
- **Config:** [config.yaml](../../../../scripts/experiments/c005_discriminative_step_lora/gate2_clean_actprm/config.yaml)
- **Artifacts:** [results.json](../../../../assets/experiments/c005_discriminative_step_lora/gate2_clean_actprm/results.json), [summary.md](../../../../assets/experiments/c005_discriminative_step_lora/gate2_clean_actprm/summary.md), [slurm_1137119.out](../../../../assets/experiments/c005_discriminative_step_lora/gate2_clean_actprm/slurm_1137119.out)

## Setup & Controlled Design

All three arms train identical `Qwen/Qwen3.5-9B` bf16 LoRA (`r=16, alpha=32`) + linear `StepValueHead` (`LayerNorm(4096) -> Linear(4096, 1)`, 12.3k params) strictly from binary trace outcomes ($\mathbf{L1}_{\mathrm{MC}}$, zero step labels) on the exact same **Block A clean mixed ActPRM** split (`actprm_clean_mixed_5k_v1.yaml`: `5,000` mixed tasks = `5,000` passing + `5,000` failing traces = `10,000` unique traces, `0%` outcome-vs-step disagreement, 50/50 balanced, unweighted $\mathcal{L}_{\mathrm{surv}}$, 1.0 epoch = `312` optimizer steps at `32` traces/step = `16` sibling pairs/step, cosine LR `5e-5` LoRA / `5e-4` head, `seed=20261209`, 50/50 unified batching, inline validation/test evaluation every `52` steps):

- **`A2`** (`clean_actprm_pooled_survival`): $\mathcal{L}_{\mathrm{surv}}$ only ($\lambda_{\mathrm{pair}}=0, \gamma_{\mathrm{div}}=0, \lambda_{\mathrm{match}}=0$).
- **`A5`** (`clean_actprm_match_anchor_only`, i.e. **`L_surv + L_pair + L_match`**): unweighted PURE soft-min pairwise contrast ($\lambda_{\mathrm{pair}}=0.5, \gamma_{\mathrm{div}}=0$) + frozen-matcher anchor ($\lambda_{\mathrm{match}}=0.125$), **no divergence steering**.
- **`A6`** (`clean_actprm_divergence_aligned`, i.e. **`L_surv + L_divpair + L_match`**): full divergence-steered PURE pairwise contrast ($\lambda_{\mathrm{pair}}=0.5, \gamma_{\mathrm{div}}=1.5$) + frozen-matcher anchor ($\lambda_{\mathrm{match}}=0.125$).

## Verified Final Results (`ckpt_end`, step `312/312`)

Primary evaluation is failed-trace earliest-error localization via the ordered first-error posterior $\log q_t$ across `actprm_clean_test` (`n=846`), locked `actprm_test` (`n=1,722`), zero-shot OOD `prm800k_test` (`n=2,013`), and zero-shot OOD `processbench_test` (`n=2,221`):

| Arm | `val` Outcome AUROC | `actprm_clean_test` Step@1 (`early` / `pm1` / `AUROC-1st` / `off`) | `actprm_test` Step@1 (`early` / `AUROC-1st` / `off`) | `prm800k_test` Step@1 (`early` / `AUROC-1st` / `off`) | `processbench_test` Loc Step@1 (`pm1` / `AUROC-1st` / `off` / `F1`) |
| --- | ---: | --- | --- | --- | --- |
| **`A2`** `L_surv` (mixed) | `0.944` | `0.418` (`0.393` / `0.600` / `0.759` / `+1.53`) | `0.436` (`0.402` / `0.778` / `+1.42`) | `0.474` (`0.467` / `0.833` / `+0.75`) | `0.524` (`0.699` / `0.833` / `+1.09` / `0.631`) |
| **`A5`** `+L_pair+L_match` ($\gamma_{\mathrm{div}}=0$) | **`0.947`** | **`0.463`** (`0.444` / `0.663` / `0.782` / `+1.11`) | **`0.481`** (`0.458` / `0.799` / `+0.99`) | **`0.513`** (`0.509` / **`0.846`** / `+0.37`) | `0.575` (`0.751` / `0.852` / `+0.79` / `0.688`) |
| **`A6`** `+L_divpair+L_match` ($\gamma_{\mathrm{div}}=1.5$) | `0.937` | `0.461` (`0.444` / **`0.676`** / **`0.798`** / **`+1.05`**) | **`0.481`** (**`0.461`** / **`0.813`** / **`+0.96`**) | `0.499` (`0.496` / `0.845` / **`+0.22`**) | **`0.590`** (**`0.769`** / **`0.864`** / **`+0.66`** / **`0.689`**) |

Raw negative-logit (`-z_t`) Step@1 on `actprm_clean_test`: `A2 = 0.112`, `A5 = 0.233`, `A6 = 0.272` — showing both that the ordered first-error posterior $\log q_t$ delivers a massive `+18.9` to `+30.6` pt lift over raw `-z_t`, AND that `A6`'s divergence steering sharpens the raw step logits themselves (`+16.0` pts over `A2`, `+3.9` pts over `A5`).

## Inline Learning-Curve Trajectory (`actprm_clean_test` Step@1 / Offset)

| Opt Step | `A2` (`L_surv`) | `A5` (`+L_pair+L_match`, $\gamma_{\mathrm{div}}=0$) | `A6` (`+L_divpair+L_match`, $\gamma_{\mathrm{div}}=1.5$) |
| ---: | ---: | ---: | ---: |
| `52` | `0.349` (`+1.26`) | `0.317` (`+1.82`) | `0.342` (`+1.51`) |
| `104` | `0.264` (`+2.68`) | `0.137` (`+3.35`) *(deep trough)* | **`0.382`** (`+1.67`) *(no trough)* |
| `156` | `0.208` (`+2.92`) *(deep trough)* | `0.290` (`+2.25`) | **`0.370`** (`+1.83`) |
| `208` | `0.253` (`+2.74`) *(`best_auroc`)* | `0.352` (`+1.95`) | **`0.421`** (`+1.40`) |
| `260` | `0.359` (`+2.01`) | `0.437` (`+1.34`) | **`0.452`** (`+1.18`) |
| `312` | `0.418` (`+1.53`) | **`0.463`** (`+1.11`) | `0.461` (`+1.05`) |

## Key Findings & Decisions

1. **Sibling contrast + matched-step anchor (`A5` & `A6`) deliver a large, uniform jump over `A2` (`L_surv` alone):** **`+4.3` to `+4.5` pts** on `actprm_clean_test` & locked `actprm_test`, **`+2.5` to `+3.9` pts** zero-shot on `prm800k_test` (breaking `0.513` Step@1 / `0.846` AUROC-1st with zero step labels, beating `R0` direct prompting by `+8.2` pts!), and **`+5.1` to `+6.6` pts** zero-shot on `processbench_test`.
2. **Role of divergence steering ($\gamma_{\mathrm{div}}=1.5$, `A6` vs `A5`):** At `step 312`, `A5` and `A6` tie on ActPRM Step@1 (`0.463` vs `0.461`), with `A5` ahead on PRM800K Step@1 (`0.513` vs `0.499`) and `A6` ahead on ProcessBench Step@1 (`0.590` vs `0.575`) and **all ranking / calibration metrics** (`AUROC-1st`: `+1.6` ActPRM clean, `+1.4` ActPRM locked, `+1.2` ProcessBench; lower offset on every split; `negz` `0.272` vs `0.233`). Most strikingly, $\gamma_{\mathrm{div}}=1.5$ **completely eliminates the mid-epoch late-step collapse trough** (`step 104`: `0.382` vs `0.137`).
3. **Checkpoint-selection warning:** Selecting checkpoints strictly by `val` outcome AUROC (`best_auroc`) is hazardous for `A2` — `step 208` had `val_auroc=0.946` vs `0.944` at `step 312`, yet sat inside the mid-epoch late-step trough (`0.253` vs `0.418`, a `-16.5` pt trap!). Always evaluate the full 1-epoch cosine-decayed `end` checkpoint (and check `val` outcome NLL / stability).
4. **Next dependency:** `A3` (`L_surv + L_pair`) and `A4` (`L_surv + L_match`) in `clean_actprm_ablation` (`1137198`) will decompose whether `L_pair` or `L_match` carries more of the `+4.5` pt gain from `A2 → A5/A6`.
