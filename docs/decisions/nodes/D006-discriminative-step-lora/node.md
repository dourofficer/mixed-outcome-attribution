---
id: D006
title: Discriminative Soft-Min MIL LoRA on Qwen3.5-9B with probability-drop readout recovers 87-96% of step-supervised oracles from binary outcomes alone (0.557 ActPRM, 0.518 PRM800K, 0.686 ProcessBench)
parents: [D001, D003, D004, D005]
status: worked
campaign: docs/campaigns/2026-12-09-C005_discriminative_step_lora
---

## Question

Replacing token-level generative log-ratios (`D005`) with a direct discriminative step-validity head $z_t = w^\top \mathrm{LN}(h_{t,\text{end}}) + b$ on `Qwen3.5-9B` bf16 LoRA trained strictly from root-level binary pass/fail outcomes, can end-to-end outcome-only fine-tuning surpass zero-shot prompting, prior outcome-only/pass-only baselines (OAT, Implicit PRM), and C003's frozen-embedding champion (`D004`), while generalizing zero-shot OOD across mathematical reasoning benchmarks? Which MIL bag aggregator, test-time readout, and task-curation regime (mixed vs. disjoint) drive performance?

## Ruling

Written at closing on 2026-12-14.

Adopt **Length-Invariant Soft-Min MIL** ($S_{\min}(z; \kappa=1) = -\log\!\left(\frac{1}{T}\sum_{t=1}^T e^{-z_t}\right)$, single binary cross-entropy loss on trajectory outcomes, `Qwen/Qwen3.5-9B` bf16 LoRA `r=16, alpha=32` without `lm_head`, float32 `StepValueHead` initialized at `b=0`) paired with parameter-free **probability-drop inference** ($r_t^{\mathrm{drop}} = p_{t-1} - p_t$, $p_0 = 1$) as the project's primary label-free single-trace failure attributor on mathematical reasoning. Trained strictly on 10,000 clean ActPRM trajectories (zero step labels, 1.0 epoch / 312 steps), Soft-Min MIL (Mixed) reaches **0.557 / 0.823** Step@1 / AUROC on locked ActPRM (`n=1,722`), **0.518 / 0.835** zero-shot OOD on PRM800K (`n=2,013`), and **0.686 / 0.893** zero-shot OOD on ProcessBench (`n=2,221`; official Macro F1 **0.738**), recovering **90.1% / 89.8% / 96.1%** of the matched per-step BCE Step-Supervised Oracle (`0.618 / 0.577 / 0.714`) and **87.4% / 91.7% / 94.9%** of the 1-of-$T$ Softmax CE Oracle (`0.637 / 0.565 / 0.723`). It beats OAT 3-seed (`0.106 / 0.034 / 0.178`) by `+45–51` pts, token-level Implicit PRM CE (`0.412 / 0.294 / 0.394`) and DPO (`0.427 / 0.312 / 0.368`) by `+13–32` pts, zero-shot Direct Prompting (`0.523 / 0.431 / 0.618`) by `+3.4–8.7` pts, and 4,096-token Reasoning Prompting (`0.593 / 0.608 / 0.607`) by `+7.9` pts on ProcessBench at $\approx 400\times$ lower inference compute. In the full 4 × 2 MIL aggregator × curation ablation (`Mean`, `Hard-Min`, `ABMIL`, `Soft-Min` × Disjoint vs. Mixed), Soft-Min MIL dominates under *both* Disjoint (`0.524 / 0.489 / 0.665`) and Mixed (`0.557 / 0.518 / 0.686`) regimes, while mixed-outcome curation is aggregator-dependent (`+2.1–3.3` pts for Soft-Min, split for ABMIL, negative for Mean and Hard-Min). Scope boundary: automatic outcome verification must be clean (~0% grader-vs-step disagreement); ~30% noisy outcomes in uncleaned ActPRM trigger terminal-step shortcut collapse.

Evidence: `assets/experiments/c005_discriminative_step_lora/{mil_pooling_baselines,m3_softmin_followup,mil_ablations_followup,implicit_prm_baseline,a0_oat_baseline,r2_prompt_reasoning,r1_option_b_oracle,r1_option_b_oracle_softmax,gate2_clean_actprm,clean_actprm_ablation,gate2_actprm_scaleup,prm800k_step_lora,prompt_baseline}`; all 16 campaign C005 worklogs; compiled report `notes/reports/2026-12-10-discriminative-step-lora/mil_controlled_report.pdf`.

## Rules out

- Naive negative-logit readout ($-z_t$) on outcome-only MIL models for mathematical reasoning: downstream contamination and absence of a training rebound incentive after $t^\star$ collapse $-z_t$ to `0.028–0.301` Step@1 across all four MIL aggregators under both Disjoint and Mixed training, whereas parameter-free `prob_drop` lifts Soft-Min MIL by `+28.7 / +31.8 / +48.5` pts without retraining.
- Mean MIL ($\kappa\to 0$), Hard-Min MIL ($\kappa\to\infty$), and Gated Attention ABMIL (including native attention weight $a_t$ readout at `0.093–0.173`) as replacements for Soft-Min MIL ($\kappa=1$): Soft-Min MIL beats all three under both Disjoint and Mixed curation across all benchmarks.
- One-class latent trajectory modeling on passing traces only (OAT: `0.106 / 0.034 / 0.178`) and token-level Implicit PRM CE/DPO (`0.294–0.427` Step@1) under matched 10k-trace budget on `Qwen3.5-9B`.
- Auxiliary stop-gradient sibling prefix-matching loss (`L_match`) on top of Soft-Min MIL (`m3_softmin_match` `0.534 / 0.475 / 0.664` regresses vs. plain single-loss `M3` `0.557 / 0.518 / 0.686`).
- Claiming that mixed-outcome sibling curation universally beats disjoint tasks across all MIL aggregators: the 4 × 2 ablation shows mixed curation helps Soft-Min (`+2.1–3.3` pts) and Survival MIL (`+9.0–10.7` pts) but splits ABMIL (`+3.3 / -4.4 / +1.5`) and degrades Mean (`-17.3 / -2.7 / -20.1`) and Hard-Min (`-22.8 / -23.8 / -27.3`) on a single seed.
- Training outcome-only discriminative step scorers on uncleaned ~30%-noise automatic-grader labels (`gate2_actprm_scaleup` collapses to `0.029–0.073` Step@1 via terminal-step shortcuts).
- Masked-post-error step-BCE (`t > t*` masked, 0 passing traces) as an oracle training objective: unmasked final steps become 100% negative, collapsing `-z_t` (`0.091 / 0.249 / 0.070`, `argmin==last 0.966`); Option B non-first-error BCE (`r1_bce_nonfirst`) and 1-of-$T$ Softmax CE (`r1_softmax_1oft`) completely fix this (`argmin==last 0.061–0.077`).

## Left open

- Multi-backbone and multi-seed validation for publication readiness: replicating Soft-Min MIL + `prob_drop` on a second model family (e.g., `Llama-3.1-8B` or `Qwen2.5-7B`), 3 seeds (mean ± std), and a temperature $\kappa \in \{0.25, 0.5, 1, 2, 4\}$ sweep.
- Downstream verifier evaluation (0-GPU Best-of-$N$ reranking on PRM800K / MATH using saved bag scores).
- Multi-agent and long-horizon agentic failure attribution (`C006` / `D007`), including explaining why zero-shot math Soft-Min MIL prefers $-z_t$ over `prob_drop` on multi-agent benchmarks (`TE-M1`, `MP-Bench`) and mitigating late-step drift under agentic fine-tuning.
