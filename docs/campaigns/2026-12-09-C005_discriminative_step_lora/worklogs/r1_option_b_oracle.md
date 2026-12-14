# C005 Worklog — Option B Step-Supervised Oracles (`r1_bce_nonfirst` & `r1_softmax_1oft`)

- **Date:** 2026-12-13
- **Campaign / Decision:** `C005` / `D006`
- **Code:** `src/experiments/c005_discriminative_step_lora/r1_option_b_oracle/{train.py,score.py,evaluate.py}`
- **Scripts:** `scripts/experiments/c005_discriminative_step_lora/r1_option_b_oracle/{config.yaml,script.sh,job.sbatch,script_softmax_1gpu.sh,job_softmax_1gpu.sbatch}`
- **Outputs:**
  - `r1_bce_nonfirst`: `assets/experiments/c005_discriminative_step_lora/r1_option_b_oracle/{results.json,summary.md,.done}` (Slurm `1139199`, `2× PA100q`, `2h 03m`, exit `0:0`)
  - `r1_softmax_1oft`: `assets/experiments/c005_discriminative_step_lora/r1_option_b_oracle_softmax/{results.json,summary.md,.done}` (Slurm `1139200`, `1× RTXA6Kq node08`, `5h 22m 42s`, exit `0:0`)

## Motivation
The earlier Step-Supervised Oracle (`r1_masked_bce_prev`) trained on 10,000 failed ActPRM traces with labels $y_t=1$ for $t < t^\star$, $y_{t^\star}=0$, and **masked out** $t > t^\star$. Because 0 passing traces were included, every final step `\boxed{...}` that was unmasked had a 100% negative label, causing naive `-z_t` scoring to collapse (`0.091 / 0.249 / 0.070` Step@1, `argmin==last = 0.966`) and requiring the survival posterior readout (`first_error_post`) to recover `0.592 / 0.551 / 0.711`.

**Option B** eliminates this artifact while keeping the exact same 10,000 failed traces (Block A+B fails), matched `Qwen/Qwen3.5-9B` bf16 LoRA ($r=16,\alpha=32$) + float32 `StepValueHead` (`init_bias=0.0`), and 1-epoch schedule (312 steps, `batch_traces=32`, `lr_lora=5e-5`, `lr_head=5e-4`):
1. **`r1_bce_nonfirst`**: Per-step binary cross-entropy treating $t^\star$ as $0$ and **all non-first-error steps** ($t \neq t^\star$, including $t > t^\star$) as $1$.
2. **`r1_softmax_1oft`**: 1-of-$T$ softmax cross-entropy over $-z_1, \dots, -z_T$ targeting $t^\star$ directly.

## Final Results (`ckpt_end`, Step 312)

| Arm | Readout | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC | ActPRM Clean (`846`) Step@1 / AUROC | `argmin==last` (ActPRM) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`r1_softmax_1oft`** | **`neg_logit` (`-z_t`)** | **0.637 / 0.900** | **0.565 / 0.872** | **0.723 / 0.928** | **0.619 / 0.893** | **0.061** |
| `r1_softmax_1oft` | `prob_drop` | 0.459 / 0.795 | 0.458 / 0.808 | 0.568 / 0.842 | 0.459 / 0.794 | 0.061 |
| **`r1_bce_nonfirst`** | **`neg_logit` (`-z_t`)** | **0.618 / 0.891** | **0.577 / 0.875** | **0.714 / 0.922** | **0.599 / 0.882** | **0.077** |
| `r1_bce_nonfirst` | `prob_drop` | 0.607 / 0.835 | 0.557 / 0.834 | 0.723 / 0.889 | 0.602 / 0.830 | 0.077 |
| `r1_masked_bce_prev` *(old)* | `neg_logit` (`-z_t`) | 0.091 / 0.700 | 0.249 / 0.685 | 0.070 / 0.640 | 0.061 / 0.672 | 0.966 |
| `r1_masked_bce_prev` *(old)* | `first_error_post` | 0.592 / 0.883 | 0.551 / 0.869 | 0.711 / 0.919 | 0.582 / 0.880 | 0.966 |
| `m3_softmin_mixed` *(outcome-only)* | `prob_drop` | **0.557 / 0.823** | **0.518 / 0.835** | **0.686 / 0.893** | **0.553 / 0.817** | 0.480 |

## Key Findings
1. **Both Option B formulations completely eliminate the late-step collapse (`argmin==last`: `0.061` and `0.077` vs. true `0.074` and old `0.966`)** and establish a cleaner, stronger supervised upper bound directly under standard `-z_t` readout without needing a survival posterior.
2. **Comparison (`r1_softmax_1oft` vs. `r1_bce_nonfirst`):**
   - `r1_softmax_1oft` (`-z_t`) leads on ActPRM (`0.637` vs `0.618`, `+1.9` pts) and ProcessBench (`0.723` vs `0.714`, `+0.9` pts), while `r1_bce_nonfirst` (`-z_t`) edges ahead on OOD PRM800K (`0.577` vs `0.565`, `+1.2` pts).
   - `prob_drop` remains strong on `r1_bce_nonfirst` (`0.607 / 0.557 / 0.723`) because per-step BCE anchors `z_t` around `+3.5..+4.8` on non-error steps ($p_t \approx 0.98$), whereas softmax CE is shift-invariant (`z_other ≈ +0.8`), making `prob_drop` naturally weaker on `r1_softmax_1oft` (`0.459 / 0.458 / 0.568`).
3. **Outcome-only Soft-Min MIL recovery:**
   - Against `r1_bce_nonfirst` (`-z_t`): **90.1%** ActPRM, **89.8%** PRM800K, **96.1%** ProcessBench.
   - Against `r1_softmax_1oft` (`-z_t`): **87.4%** ActPRM, **91.7%** PRM800K, **94.9%** ProcessBench.

## Operational Notes
- Initial attempt (`1139188`) hit a `save_mil_ckpt` missing-argument bug and Triton backward OOM at `max_train_tokens=6144` on 40GB A100 (100% failed traces are longer than mixed traces). Fixed with `max_train_tokens=4096, max_train_bs=4, max_eval_tokens=6144, max_eval_bs=12`, `torch.cuda.empty_cache()`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; both `1139199` and `1139200` then ran to `0:0` without incident.
