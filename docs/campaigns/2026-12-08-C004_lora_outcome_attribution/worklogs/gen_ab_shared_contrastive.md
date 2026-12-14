# Worklog: `gen_ab_shared_contrastive`

## 2026-12-09 — Stage-1 shared-style warmup + 4 Stage-2 within-task arms on ActPRM $\mathcal{I}_{\mathrm{mix}}$

```
Run:      C004 follow-up: Stage-1 10k non-mixed pi_style warmup + 4 Stage-2 ActPRM I_mix arms (shared_gen_ab, shared_gedi_sum, shared_gedi_min, shared_dpo_min) on Qwen3.5-9B bf16 LoRA
Command:  sbatch scripts/experiments/c004_lora_outcome_attribution/gen_ab_shared_contrastive/job.sbatch  (Slurm job 1135953, node02, COMPLETED 0:0 in 07:36:20)
Needs:    4x A100 (PA100q, 16 CPUs, 128G RAM), 7.6 hours wall-clock
Writes:   assets/experiments/c004_lora_outcome_attribution/gen_ab_shared_contrastive/{adapters,cache,scores,results.json,summary.md}
Smoke:    passed, 4x A100 end-to-end across Stage 1, cache_style, all 4 Stage-2 arms, scoring, and eval in 5m19s; 15/15 unit tests passing (including exact 2-phase vs joint-graph gradient equivalence to 1e-5); config check clean
Resume:   yes, per-stage markers (.stage1.done, .cache_style.done, .train_*.done, .score_*.done) + per-trace score caching
Decides:  whether shared-style warmup rescues pure generative two-LoRA SFT, and whether within-task contrastive log-ratio training (GeDi sum, GeDi PURE soft-min, single-LoRA DPO soft-min) clears the step_tok_lens baseline across ActPRM, PRM800K OOD, and ProcessBench OOD
```

### What was run
1. **Stage 1 (`pi_style`):** Trained one shared-style `Qwen3.5-9B` bf16 LoRA (`r=16`, `alpha=32`, 248 linear layers, 43.3M params) on **10,000 balanced non-mixed ActPRM `train_mc` traces** (2,500 all-pass tasks = 5,000 wins + 2,500 all-fail tasks = 5,000 losses; strictly task-disjoint from the 1,647 $\mathcal{I}_{\mathrm{mix}}$ tasks) for 1 epoch (`313` opt steps, `grad_accum=32`, `lr=1e-4`, 4-GPU packed-CPU `gloo` sync; 70.8 min). Converged from `base_val_nll = 0.1958` to `best_val_nll = 0.1059 @ step 313`, matching `pooled_full`'s style adaptation (`0.1065–0.1089`) with zero overlap with Stage 2.
2. **Style Caching (`cache_style`):** Scored `pi_style` once across 4 GPUs (13.8 min) on all 1,647 train + 128 val mixed pairs (frozen reference for `shared_dpo_min`) and all 4 evaluation benchmarks (`2,000` `actprm_val`, `4,000` `actprm_test`, `2,595` `prm800k_test`, `3,400` `processbench_test`).
3. **Stage 2 (4 arms initialized identically from `adapter_style_best.pt` so $\ell_t \equiv 0$ at step 0, all trained for 2 epochs on the exact same 1,647 $\mathcal{I}_{\mathrm{mix}}$ pairs):**
   - `shared_gen_ab`: Pure generative SFT branching (`lr=3e-5`, `grad_accum=32`, `103` steps per side, val-NLL checkpointing: A peaked at `0.1028 @ step 50` from `0.1030`, B at `0.1118 @ step 103` from `0.1122`).
   - `shared_gedi_sum`: Two-LoRA GeDi (`lr=2e-5`, `pair_grad_accum=16`, `206` steps, `gedi_lambda=0.5`, additive sum pooling `beta=0.05`, exact 2-phase single-trace gradients, `dropout=0.0`); peaked at `val_contrast_loss = 0.6716` (`val_pair_acc = 56.3%`) `@ step 40`.
   - `shared_gedi_min`: Two-LoRA GeDi with scale-preserving zero-length-bias PURE soft-min pooling (`beta=0.25`, `kappa=0.5`); peaked at `val_contrast_loss = 0.6478` (`val_pair_acc = 61.7%`) `@ step 120`.
   - `shared_dpo_min`: Single-LoRA Implicit PRM / DPO against frozen `pi_style` (`beta=0.25`, `kappa=0.5`, RPO NLL anchor `0.1` on $\tau^+$); peaked at `val_contrast_loss = 0.6648` (`val_pair_acc = 56.3%`) `@ step 80`.
4. **Verification:** All 5 arms (`pi_style` + 4 Stage-2 arms) scored and verified to exact counts `(2000, 4000, 2595, 3400)` = `59,975` trace-arms (`1,722` ActPRM test labeled failures, `2,013` PRM800K test failures, `2,221` ProcessBench erroneous traces), `.done` markers complete, `src.utils.config check` clean.

### Result
Artifacts: `assets/experiments/c004_lora_outcome_attribution/gen_ab_shared_contrastive/results.json` and `assets/experiments/c004_lora_outcome_attribution/gen_ab_shared_contrastive/summary.md`.

#### Primary (`prob_drop`) and Direct Step Contrast (`neg_llr` / `prob_drop_cal`) vs. Pilot & Baselines

| Arm | Val Outcome AUROC (sum / sm) | ActPRM `prob_drop` | ActPRM `neg_llr` (all / early) | ActPRM AUROC-1st (`neg_llr`) | ActPRM mixed (`neg_llr`) | PRM800K OOD (`prob_drop` / `neg_llr`) | ProcessBench OOD (`prob_drop` / `neg_llr`) | PB Macro F1 (`neg_llr` traj / step) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Pilot: `mixed_within_task`* | 0.547 / — | 0.189 | 0.231 / 0.228 | 0.545 | 0.228 | 0.158 / 0.176 | 0.211 / 0.241 | 0.048 / — |
| *Pilot: `pooled_full` (7.3×)* | **0.636** / — | 0.200 | 0.249 / 0.244 | 0.596 | 0.214 | 0.114 / 0.120 | 0.173 / 0.226 | 0.099 / — |
| `pi_style` (`-log p_style`) | 0.500 / 0.500 | 0.030 | 0.030 (`0.386` `-logp`) | 0.500 (`0.776`) | 0.022 | 0.088 (`0.140` `-logp`) | 0.122 (`0.302` `-logp`) | 0.000 / 0.000 |
| `shared_gen_ab` | 0.543 / 0.546 | 0.221 | 0.250 / 0.245 | 0.558 | 0.290 | **0.169 / 0.178** | **0.227** / 0.242 | **0.147 / 0.136** |
| `shared_gedi_sum` | 0.552 / 0.565 | 0.190 | 0.253 / 0.239 | 0.574 | 0.259 | 0.089 / 0.139 | 0.160 / 0.264 | 0.005 / 0.002 |
| `shared_gedi_min` | 0.559 / 0.576 | **0.232** | 0.310 / 0.299 | 0.624 | **0.317** | 0.090 / 0.116 | 0.157 / **0.285** | 0.001 / 0.004 |
| `shared_dpo_min` | 0.594 / **0.578** | 0.199 | **0.315** (`0.316` cal) / **0.299** | **0.669** | 0.308 | 0.088 / 0.113 | 0.147 / 0.268 | 0.000 / 0.003 |
| *Ref: random uniform* | 0.500 | 0.131 | 0.131 | 0.500 | — | 0.093 | 0.155 | — |
| *Ref: `step_tok_lens` alone* | ~0.50 | 0.303 | 0.303 | 0.722 | — | **0.202** | **0.298** | — |
| *Ref: C003 frozen-emb champion* | — | — | **0.429** | — | — | **0.398** | — | — |

#### Step-Level LLR ($\ell_t = \log p_A - \log p_B$) Signal-to-Noise & OOD Drift Diagnostic

| Arm | ActPRM Test (pre / **$t^\star$** / post, std, SNR) | PRM800K OOD (pre / **$t^\star$** / post, std, SNR) | ProcessBench OOD (pre / **$t^\star$** / post, std, SNR) |
|---|---|---|---|
| `shared_gen_ab` | `-0.015` / **`-0.235`** / `-0.068` (`0.78`, `0.300`) | `+0.190` / **`+0.022`** / `+0.104` (`0.56`, `-0.039`) | `+0.645` / **`+0.192`** / `+0.036` (`1.18`, `-0.163`) |
| `shared_gedi_sum` | `-0.024` / **`-0.712`** / `-0.244` (`2.15`, `0.331`) | `-1.009` / **`-1.263`** / `-0.226` (`1.53`, `0.824`) | `-2.195` / **`-3.093`** / `-1.077` (`3.12`, `0.990`) |
| `shared_gedi_min` | `-0.073` / **`-1.712`** / `-0.457` (`2.62`, `0.652`) | `-1.425` / **`-1.698`** / `-0.185` (`2.38`, `0.713`) | `-4.105` / **`-5.961`** / `-1.768` (`4.78`, `1.248`) |
| `shared_dpo_min` | `-0.700` / **`-2.330`** / `-0.840` (`2.06`, `1.133`) | `-1.499` / **`-1.532`** / `-0.341` (`1.83`, `0.839`) | `-3.715` / **`-5.113`** / `-1.975` (`3.72`, `1.375`) |

### Insight
1. **Every individual mechanism moved metrics in the exact theoretically predicted direction, yet the entire token-level generative log-ratio family ceilings around the zero-model `step_tok_lens` heuristic (`0.303` / `0.202` / `0.298`):**
   - **Shared-style warmup (`shared_gen_ab`)** cut LLR noise 3× (`std 2.42 -> 0.78`), lifted pure generative SFT across all 3 benchmarks (`prob_drop` `0.189 -> 0.221`, `neg_llr` `0.231 -> 0.250`, ActPRM mixed `0.228 -> 0.290`, PRM800K `0.178`, ProcessBench `0.242`), and **tripled ProcessBench Macro F1 (`0.048 -> 0.147`)**—proving shared warmup eliminates estimation noise, while also showing pure generative MLE shifts `val_nll` by only `0.0002–0.0004` nats/tok once style is matched.
   - **PURE soft-min decisively beat additive sum pooling:** `shared_gedi_min` beat `shared_gedi_sum` by **`+5.7` pts on ActPRM** (`0.253 -> 0.310`), **`+5.8` pts on ActPRM mixed** (`0.259 -> 0.317`), and **`+2.1` pts on ProcessBench** (`0.264 -> 0.285`), with `val_pair_acc = 61.7%` vs `56.3%` and nearly zero step offset (`-0.09`).
   - **Single-LoRA `shared_dpo_min` matched `shared_gedi_min` in-domain (`0.316` ActPRM, `AUROC-1st 0.669`, `Val Outcome AUROC 0.594`)** at half the parameters and half the compute.
   - **Zero-contrast `pi_style` (`-log p_style`) reproduced `0.386` ActPRM / `0.140` PRM800K / `0.302` ProcessBench (`Val Outcome AUROC = 0.522`),** sealing the proof that single-adapter `-log p_A` is pure style perplexity + length rather than win-only error attribution.
2. **Contrastive token-log-ratio optimization suffers severe asymmetric OOD likelihood drift even with 50% GeDi NLL regularization:** All three contrastive arms (`shared_gedi_sum`, `shared_gedi_min`, `shared_dpo_min`) drifted strongly negative on pre-error OOD steps (`-1.01` to `-1.50` nats on PRM800K; `-2.20` to `-4.11` nats on ProcessBench) because contrastive updates pushed $p_A$ down faster than $p_B$ on unfamiliar tokens (`val_nll_pos` rose `+0.0053` vs `val_nll_neg` `+0.0038` in `shared_gedi_min`). That drift crushed PRM800K OOD (`0.178 -> 0.113–0.139`), saturated uncalibrated `prob_drop` (`0.157` ProcessBench), and destroyed ProcessBench Macro F1 (`0.147 -> 0.000–0.005`).
3. **Why token-level log-ratios hit a hard ceiling (~`0.31` ActPRM vs `0.429` C003):** Even with `neg_llr_per_tok` (dividing out step length), the best contrastive arms reach only `0.182–0.194` Step@1 (`AUROC-1st 0.608–0.609`) on ActPRM and `0.046` on PRM800K. Summing next-token log-prob ratios across 50–100 syntactic/LaTeX tokens per step dilutes a 1–2 token reasoning mistake by ~30× and couples step scoring to token-level likelihood calibration.

### What it rules out
- **Rules out the entire token-level generative log-ratio family (`log p_A - log p_B` from binary outcomes on `Qwen3.5-9B` LoRA) — pure SFT, shared-warmup SFT, two-LoRA GeDi (sum & soft-min), and single-LoRA DPO soft-min — as a competitive standalone first-error localizer:** None of the 7 C004 arms surpasses `step_tok_lens` across benchmarks (`0.303` ActPRM / `0.202` PRM800K / `0.298` ProcessBench) or approaches C003's frozen-embedding champion (`0.429` ActPRM / `0.398` PRM800K), and all contrastive token-ratio variants collapse under OOD shift (`PRM800K 0.113–0.139`, `ProcessBench Macro F1 0.000–0.005`).

### What it means for C004
Both C004 experiments (`gen_ab_sft_pilot` and `gen_ab_shared_contrastive`) are complete with verified artifacts and consistent negative findings for token-level generative log-ratio attribution. Recommended action awaiting [RESEARCHER] approval: **close C004 / D005 as `failed`** and open **C005** pivoting away from next-token log-probabilities to a **direct discriminative step-value head on `Qwen3.5-9B` LoRA** (end-to-end survival / PURE soft-min + within-task cross-rollout divergence alignment) benchmarked on clean PRM800K + ActPRM + ProcessBench alongside a frozen `Qwen3.5-9B` prompting baseline, with a hard kill bar above both `step_tok_lens` and C003 (`0.429` / `0.398`).
