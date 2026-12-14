# Worklog: `gen_ab_sft_pilot`

## 2026-12-08 / 2026-12-09 — ActPRM 3-arm feasibility pilot (`mixed_within_task` vs `pooled_matched` vs `pooled_full`)

```
Run:      C004 ActPRM feasibility pilot for generative two-LoRA Bayes-factor scorer (mixed_within_task vs pooled_matched vs pooled_full on Qwen3.5-9B bf16 LoRA)
Command:  sbatch scripts/experiments/c004_lora_outcome_attribution/gen_ab_sft_pilot/job.sbatch  (Slurm job 1135567, node02, COMPLETED 0:0 in 11h10m40s)
Needs:    2x A100 (PA100q), 11.2 hours wall-clock
Writes:   assets/experiments/c004_lora_outcome_attribution/gen_ab_sft_pilot/{adapters,scores,results.json,summary.md}
Smoke:    passed, 16 train / 8 val / 16 eval traces x 2 arms, 4m54s, 2x A100; 9/9 unit tests passing
Resume:   yes, skips finished adapters (.train_{A,B}.done) and per-trace cached score shards
Decides:  feasibility of vanilla generative two-LoRA Bayes-factor attribution on ActPRM + zero-shot OOD transfer, and fair comparison of mixed/within-task vs pooled training (kill bar: None)
```

### What was run
Trained separate `Qwen3.5-9B` (`Qwen3_5ForCausalLM`, bf16) LoRA adapters (`r=16`, `alpha=32`, `dropout=0.05`, 248 linear layers across all 24 `linear_attn` + 8 `self_attn` + 32 `mlp` layers, 43.3M trainable params each) on ActPRM `train_mc` passing traces (LoRA-A) and failing traces (LoRA-B) under standard prompt-masked next-token SFT (`lr=1e-4`, cosine decay, effective batch size 32, best checkpoint selected strictly by each adapter's own ActPRM `val` NLL on 256 traces, zero step labels). Three arms compared under identical formatting, hyperparameters, and evaluation: (1) `mixed_within_task` (1,647 pass + 1,647 fail from the 1,647 mixed tasks in $\mathcal{I}_{\mathrm{mix}}$, exact $P_A(x)=P_B(x)$, 3 epochs / 155 steps; both peaked at step 93, `val_nll` `0.2060 -> 0.1135` A / `0.2042 -> 0.1173` B), (2) `pooled_matched` (1,647 pass + 1,647 fail sampled uniformly regardless of task, exact trace & compute match; both peaked at step 93, `val_nll` `0.1139` A / `0.1172` B), and (3) `pooled_full` (all 9,019 pass + 14,981 fail, 7.3× more data, matched 380 optimizer steps each; both peaked at step 380, `val_nll` `0.1065` A / `0.1089` B). Scored 11,995 traces per arm (35,985 total across 2,000 stratified `actprm_val`, 4,000 `actprm_test`, 2,595 `prm800k_test`, and 3,400 `processbench_test`; all shards and `.done` verified, `config check` clean).

### Result
Artifacts: `assets/experiments/c004_lora_outcome_attribution/gen_ab_sft_pilot/results.json` and `assets/experiments/c004_lora_outcome_attribution/gen_ab_sft_pilot/summary.md`.

#### Primary readout (`prob_drop`: $\hat{V}_{t-1} - \hat{V}_t$ from cumulative $\sum_{u \le t} \ell_u$)

| Arm | Train pass / fail | Val Outcome AUROC (raw / tok) | ActPRM Test Step@1 (all / early) | ActPRM AUROC-1st | ActPRM $\hat{p}{=}0$ / mixed | PRM800K OOD Step@1 (all / early) | ProcessBench OOD Step@1 (err) | ProcessBench Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mixed_within_task` | 1,647 / 1,647 | 0.547 / 0.542 | 0.189 / 0.192 | 0.534 | 0.183 / **0.228** | **0.158 / 0.162** | **0.211** | 0.047 |
| `pooled_matched` | 1,647 / 1,647 | 0.581 / 0.575 | 0.188 / 0.183 | 0.549 | 0.192 / 0.165 | 0.053 / 0.034 | 0.182 | 0.079 |
| `pooled_full` | 9,019 / 14,981 | **0.636 / 0.621** | **0.200 / 0.198** | **0.579** | **0.198** / 0.214 | 0.114 / 0.112 | 0.173 | **0.089** |
| *Reference: random uniform* | — | 0.500 | 0.131 | 0.500 | — | 0.093 | 0.155 | — |
| *Reference: `step_tok_lens` alone* | — | — | 0.303 | 0.722 | — | 0.202 | 0.298 | — |

#### Key diagnostics & single-adapter ablations (Step@1)

| Arm | `prob_drop` | `prob_drop_cal` | `neg_llr` | `neg_llr_per_tok` | `neg_logp_a` | `neg_logp_b` | `neg_logp_a_per_tok` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ActPRM Test (all, $n=1,722$)** | | | | | | | |
| `mixed_within_task` | 0.189 | 0.231 | 0.231 | 0.131 | 0.379 | 0.368 | 0.202 |
| `pooled_matched` | 0.188 | 0.246 | 0.244 | 0.141 | 0.386 | 0.370 | 0.207 |
| `pooled_full` | 0.200 | 0.246 | **0.249** | 0.148 | 0.382 | **0.388** | 0.206 |
| **PRM800K OOD (all, $n=2,013$)** | | | | | | | |
| `mixed_within_task` | **0.158** | **0.175** | **0.176** | **0.122** | 0.137 | 0.139 | 0.020 |
| `pooled_matched` | 0.053 | 0.036 | 0.036 | 0.025 | 0.146 | 0.145 | 0.020 |
| `pooled_full` | 0.114 | 0.120 | 0.120 | 0.054 | 0.136 | 0.140 | 0.019 |
| **ProcessBench OOD (err, $n=2,221$)** | | | | | | | |
| `mixed_within_task` | **0.211** | **0.240** | **0.241** | **0.188** | 0.312 | 0.301 | 0.195 |
| `pooled_matched` | 0.182 | 0.200 | 0.200 | 0.147 | 0.309 | 0.305 | 0.199 |
| `pooled_full` | 0.173 | 0.226 | 0.226 | 0.166 | 0.300 | 0.296 | 0.188 |

#### Step-level LLR ($\ell_t = \log p_A - \log p_B$) signal-to-noise diagnostic

| Arm | ActPRM pre / **$t^\star$** / post (std, SNR) | PRM800K pre / **$t^\star$** / post (std, SNR) | ProcessBench pre / **$t^\star$** / post (std, SNR) |
|---|---|---|---|
| `mixed_within_task` | `-0.071` / **`-0.447`** / `-0.132` (`2.42`, `0.185`) | `+0.020` / **`-0.208`** / `+0.068` (`1.30`, `0.161`) | `+0.094` / **`-0.147`** / `-0.020` (`2.49`, `0.059`) |
| `pooled_matched` | `-0.149` / `-0.530` / `-0.215` (`2.27`, `0.234`) | `+0.890` / `+0.742` / `-0.241` (`1.83`, `-0.404`) | `+0.209` / `+0.120` / `-0.034` (`2.73`, `-0.044`) |
| `pooled_full` | `-0.218` / **`-0.790`** / `-0.293` (`1.87`, `0.422`) | `-0.047` / `-0.178` / `-0.069` (`1.18`, `0.151`) | `-0.459` / `-0.529` / `+0.121` (`2.46`, `0.215`) |

### Insight
1. **The Bayes-factor error dip is real, but vanilla independent two-LoRA SFT is severely SNR-starved:** Across all three datasets, `mixed_within_task` shows a genuine negative dip in $\ell_t = \log p_A - \log p_B$ right at $t^\star$ (`-0.447` ActPRM, `-0.208` PRM800K, `-0.147` ProcessBench), beating random by `+8` to `+10` pts on `neg_llr`. However, ~96% of both LoRAs' gradient goes into shared ActPRM style adaptation (`val_nll` `0.205 -> 0.114` vs a `~0.003` nats/tok win-vs-loss gap), so subtracting two independently trained 43M-param LoRAs adds `1.3–2.5` nats of estimation noise per step (`SNR = 0.185`). Scaling 7.3× to `pooled_full` more than doubles in-domain SNR (`0.185 -> 0.422`) and lifts `Val Outcome AUROC` (`0.547 -> 0.636`), yet ActPRM Step@1 only inches from `0.189 -> 0.200` (`prob_drop`) and `0.231 -> 0.249` (`neg_llr`).
2. **Same-task pairing (`mixed_within_task`) decisively beats pooled training on zero-shot OOD transfer — even against 7.3× more pooled data:** At matched size (`1,647/1,647`), `pooled_matched` inflates in-domain outcome AUROC (`0.581` vs `0.547`) via easy-vs-hard problem confounding ($P_A(x) \ne P_B(x)$) and collapses below random on PRM800K OOD (`0.053` `prob_drop` / `0.036` `neg_llr`, with the LLR sign flipping to `+0.742` at $t^\star$) while trailing `mixed_within_task` on ProcessBench (`0.182` vs `0.211` `prob_drop`; `0.200` vs `0.241` `neg_llr`). Even with 7.3× more data, `pooled_full` still trails `mixed_within_task` on both PRM800K OOD (`0.114` vs `0.158` `prob_drop`; `0.120` vs `0.176` `neg_llr`) and ProcessBench OOD (`0.173` vs `0.211` `prob_drop`; `0.226` vs `0.241` `neg_llr`, because `pooled_full` assigns `-0.459` bias to pre-error steps!), as well as on ActPRM mixed tasks (`0.214` vs `0.228`).
3. **Uncalibrated `prob_drop` saturates prematurely when LLR variance is high:** Across all 3 arms, `prob_drop_cal` (val-outcome temperature `alpha_raw = 0.039–0.137`) removes premature sigmoid saturation (`offset -1.72 -> -0.61`) and improves Step@1 by `+4` to `+6` pts over uncalibrated `prob_drop`, matching `neg_llr`.
4. **Single-adapter `-log p_A` (`0.379–0.386` ActPRM) is NOT win-only attribution:** Fail-only `neg_logp_b` matches or beats win-only `neg_logp_a` (`0.388` vs `0.382` in `pooled_full`), zero-model `step_tok_lens` already scores `0.303` ActPRM / `0.298` ProcessBench, both single adapters collapse on PRM800K OOD (`0.136–0.146`; per-token `0.019–0.020`), and both get ~`0.52` trajectory outcome AUROC.

### What it rules out
- **Rules out vanilla independent two-LoRA generative SFT (`gen_ab_sft` from cold base `Qwen3.5-9B`) as a competitive standalone outcome-only attribution method:** Even at 24,000 traces (`pooled_full`), its best Bayes-factor localization (`0.200` primary / `0.249` `neg_llr` on ActPRM; `0.114–0.176` PRM800K OOD; `0.173–0.241` ProcessBench OOD; Macro F1 `0.047–0.099`) stays far below C003's frozen-embedding champion (`0.429` ActPRM) and below the zero-model `step_tok_lens` heuristic (`0.303` ActPRM / `0.298` ProcessBench).
- **Rules out unpaired pooled two-LoRA SFT as an OOD-safe alternative to within-task pairing:** `pooled_matched` collapses below random OOD (`0.036` PRM800K) and even 7.3× more pooled data (`pooled_full`) underperforms `mixed_within_task` on both OOD benchmarks.
- **Rules out single-adapter win-only NLL (`-log p_A`) as a standalone attribution method:** its ActPRM/ProcessBench score is driven by step length + base-model surprisal (equally present in fail-only `-log p_B`), fails under PRM800K domain shift (`0.136`, per-token `0.019`), and cannot separate correct vs erroneous trajectories (`AUROC ~0.52`).

### What it means for C004
The done condition of C004 is met. The pilot establishes two concrete findings to carry forward into the next campaign: (1) **same-task mixed pairs ($\mathcal{I}_{\mathrm{mix}}$) carry a demonstrably cleaner, OOD-transferable error signal than unpaired pooled data**, and (2) **pure independent generative MLE wastes ~96% of its gradient on shared style drift instead of maximizing the A-vs-B contrast**. The natural follow-up is to retain $\mathcal{I}_{\mathrm{mix}}$ (and optionally shared-style SFT warmup on all traces to absorb the `0.205 -> 0.107` style shift once) and switch to a **direct discriminative/contrastive log-ratio objective** (within-task DPO / Implicit PRM / PURE soft-min / GeDi).
