---
id: D005
title: Token-level generative log-ratio LoRA attribution (Qwen3.5-9B) fails to surpass the step_tok_lens baseline across benchmarks (best 0.316 ActPRM, 0.178 PRM800K OOD, 0.285 ProcessBench OOD vs 0.303/0.202/0.298 length), and contrastive variants collapse OOD via asymmetric likelihood drift
parents: [D001, D003, D004]
status: failed
campaign: docs/campaigns/2026-12-08-C004_lora_outcome_attribution
---

## Question

Using strictly root-level binary pass/fail outcomes (zero step labels, zero teacher pseudo-labels), can token-level generative log-ratio LoRA models on `Qwen3.5-9B` ($\ell_t = \log(p_A(s_t \mid h_{t-1}) / p_B(s_t \mid h_{t-1}))$ via independent two-LoRA SFT, shared-style warmup branching, two-LoRA GeDi with sum/soft-min pooling, or single-LoRA DPO soft-min) deliver competitive first-error localization on ActPRM and zero-shot OOD on PRM800K and ProcessBench, and how does within-task $\mathcal{I}_{\mathrm{mix}}$ pairing compare against unpaired pooled training?

## Ruling

Closed as **`failed`** on 2026-12-09 with [RESEARCHER] approval. Stop investing in token-level generative log-ratio attribution (`log p_A - log p_B` over next-token likelihoods) as a standalone step-error localizer. Across 7 arms on `Qwen3.5-9B` bf16 LoRA (`gen_ab_sft_pilot`: `mixed_within_task`, `pooled_matched`, `pooled_full`; `gen_ab_shared_contrastive`: `shared_gen_ab`, `shared_gedi_sum`, `shared_gedi_min`, `shared_dpo_min`), the strongest variants peak at **0.316** ActPRM (`shared_dpo_min`, `AUROC-1st 0.669`; `shared_gedi_min` `0.310`, `0.317` mixed), **0.178** PRM800K OOD (`shared_gen_ab`), and **0.285** ProcessBench OOD (`shared_gedi_min`, Macro F1 `0.004`; `shared_gen_ab` `0.242`, Macro F1 `0.147`), failing to decisively beat the zero-model `step_tok_lens` heuristic (`0.303` ActPRM / `0.202` PRM800K / `0.298` ProcessBench) and remaining far below D004's frozen-embedding champion (`0.429` ActPRM / `0.398` PRM800K). Two genuine structural insights carry forward: (1) within-task $\mathcal{I}_{\mathrm{mix}}$ pairing decisively beats unpaired pooled OOD transfer (`mixed_within_task` `0.176` vs `pooled_matched` `0.036` and 7.3×-larger `pooled_full` `0.120` on PRM800K; `0.241` vs `0.200`/`0.226` on ProcessBench), and (2) PURE soft-min step pooling beats additive trajectory sum by `+5.7` pts ActPRM (`0.253 → 0.310`) and `+2.1` pts ProcessBench (`0.264 → 0.285`). However, next-token log-ratios suffer a fundamental SNR bottleneck (1–2 error tokens diluted by 50–100 syntactic tokens; best length-normalized `neg_llr_per_tok` is only `0.194` ActPRM / `0.046` PRM800K) and all three contrastive token-ratio arms develop severe asymmetric OOD negative likelihood drift (`-1.0` to `-4.1` nats on pre-error OOD steps), collapsing PRM800K to `0.113–0.139` and ProcessBench Macro F1 to `0.000–0.005`.

Evidence: `assets/experiments/c004_lora_outcome_attribution/gen_ab_sft_pilot/{results.json,summary.md}`, `assets/experiments/c004_lora_outcome_attribution/gen_ab_shared_contrastive/{results.json,summary.md}`, and worklogs `docs/campaigns/2026-12-08-C004_lora_outcome_attribution/worklogs/{prep_processbench,gen_ab_sft_pilot,gen_ab_shared_contrastive}.md`.

## Rules out

- Independent two-LoRA generative SFT from cold base (`mixed_within_task` `0.189`/`0.231`, `pooled_matched` `0.188`/`0.244` and `0.036` PRM800K collapse, 24k `pooled_full` `0.200`/`0.249` ActPRM): ~96% of LoRA updates absorb shared domain style (`val_nll 0.205 → 0.107`), leaving estimation noise `std 1.3–2.5` nats.
- Shared-style warmup + pure generative SFT branching (`shared_gen_ab`): cuts noise 3× (`std 2.42 → 0.78`) and triples ProcessBench F1 (`0.048 → 0.147`), but once style is removed pure generative MLE shifts `val_nll` by only `0.0002–0.0004` nats/tok and ceilings at `0.250` ActPRM / `0.178` PRM800K / `0.242` ProcessBench.
- Contrastive token-level log-ratio training (`shared_gedi_sum`, `shared_gedi_min`, `shared_dpo_min` on ActPRM $\mathcal{I}_{\mathrm{mix}}$): ceilings around `step_tok_lens` (`0.310–0.316` ActPRM, `0.264–0.285` ProcessBench) and collapses OOD (`0.113–0.139` PRM800K, `0.000–0.005` ProcessBench Macro F1) due to asymmetric token-likelihood drift even with 50% GeDi NLL regularization.
- Single-adapter win-only perplexity (`-log p_A`): `pi_style` (50/50 pass/fail, zero outcome contrast) gets identical `0.386` ActPRM / `0.140` PRM800K / `0.302` ProcessBench (`Val Outcome AUROC = 0.522`), proving `-log p_A` is pure style perplexity + step length.

## Left open

- Direct discriminative step-value heads on `Qwen3.5-9B` LoRA (scoring end-of-step hidden representations instead of summing next-token log-probabilities), trained end-to-end from binary outcomes with survival / PURE soft-min losses and within-task cross-rollout divergence alignment, benchmarked on clean PRM800K + ActPRM + ProcessBench alongside a frozen `Qwen3.5-9B` prompting baseline.
- Interactive tool-use / coding agent trajectories with $K>1$ mixed-outcome rollouts, where step labels are absent and length heuristics are weak.
