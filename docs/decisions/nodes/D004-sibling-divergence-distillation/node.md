---
id: D004
title: Training-time sibling divergence distilled into a single-trace attributor beats fixed-budget K=1 distillation and D003 outcome-only scorers on math CoT (0.398 PRM800K, 0.429 ActPRM), conditional on a Stage-1 comparator gain
parents: [D001, D003]
status: worked
campaign: docs/campaigns/2026-12-05-C003_sibling_divergence_distillation
---

## Question

When $K$ independent root-level rollouts are sampled per task with binary pass/fail outcomes only (no step labels, no gold-answer text), does contrasting each failed rollout against same-task passing siblings at training time produce substantially cleaner step pseudo-labels than a matched $K=1$ single-trace judge, and does distilling those pseudo-labels into a single-trace student beat both $K=1$ distillation and the outcome-only representation scorers of D003 (`0.287` VersaPRM early, `0.332` PRM800K) on locked ten-seed test evaluation?

## Ruling

Written at closing on 2026-12-07.

Adopt training-time sibling-divergence distillation (`sibling1_direct` on mixed-outcome tasks $\to$ `StepBiTransformer__T1_soft_cw`, zero step labels, zero gold-answer text, zero test-time siblings) as the project's primary mixed-outcome failure-attribution method on math CoT, subject to verifying a positive Stage-1 comparator lift before deployment. On locked ten-seed test evaluation under strict equal rollout budgets ($N \cdot K$), `sibling1_mixed` reaches **0.398 ± 0.007** Step@1 (AUROC `0.812`, hard $\hat{p}=0$ `0.375`) on PRM800K (`n=2,013`) and **0.429 ± 0.007** Step@1 (AUROC `0.816`, hard $\hat{p}=0$ `0.425`) on ActPRM (`n=1,716`), beating full-budget $K=1$ distillation (`0.339 ± 0.010` PRM800K all, +5.9 pts; `0.388 ± 0.007`–`0.393 ± 0.011` ActPRM `24k×1`, +3.6–4.1 pts), D003 outcome-only representation scorers (`0.332` / `0.178`), and zero-shot direct judges (`0.320` / `0.379`) while using 2.7×–9.1× less teacher pseudo-labeling compute; at a strict 1,500-rollout PRM800K sub-budget, `budget1500_hybrid_w1` (`0.363 ± 0.009`) likewise beats `budget1500_k1_1500x1` (`0.336`–`0.345`). Mixed-outcome rollouts deliver a double benefit: filtering out noisy always-fail ($\hat{p}_i=0$) tasks where single-trace direct teacher accuracy degrades (`0.376 → 0.300` PRM800K; `0.413 → 0.394` ActPRM) and lifting pseudo-label accuracy via same-task passing siblings. Scope boundary: when the Stage-1 direct comparator fails to gain meaningful accuracy while sharpening overconfidently—as on VersaPRM (+0.8 pts `0.224 → 0.232`, `max_p = 0.767`)—sibling distillation underperforms $K=1$ (`0.289` vs `0.339` early, `0.206` vs `0.241` all; D003 `0.287` / `0.347`).

Evidence: `assets/experiments/c003_sibling_divergence_distillation/{emb_sibling_div/emb_sibling_div_val.json,comparator_audit/comparator_audit_val.json,distill_student/distill_test.json,actprm_comparator/actprm_comparator.json,actprm_distill/actprm_distill.json,sibling_reasoning_fix/sibling_reasoning_fix.json,fixed_budget_distill/fixed_budget_distill.json}`; campaign C003 worklogs.

## Rules out

- Unsupervised cosine sibling divergence on frozen Layer-27 embeddings as a Stage-1 math-CoT pseudo-labeler (`0.194` VersaPRM, `0.146` PRM800K, `0.150` ActPRM).
- Multi-sibling ensembling (up to 3 siblings) in direct mode over the single closest passing sibling (`0.437` vs `0.439` PRM800K; `0.226` vs `0.232` VersaPRM).
- Blindly distilling from a sibling comparator without Stage-1 gain and calibration checks (VersaPRM direct regresses `0.339 → 0.289` early).
- Naively prepending a numbered passing sibling into thinking-mode prompts (`-12.5` pts PRM800K, `-11.7` pts ActPRM via premature anchoring) or placing the sibling after the failed trace in direct mode (causal-attention ordering inversion erases direct gains: `0.439 → 0.358` PRM800K, `0.449 → 0.372` ActPRM).
- Expecting sibling-conditioned reasoning to substantially beat budget-matched $K=1$ reasoning on self-contained math CoT (`fix3_two_stage_check` `0.692`/`0.708` vs `single_reasoning` `0.717`/`0.700`).
- The objection that $K>1$ distillation wins only by starving $K=1$ of $\hat{p}_i=0$ traces or extra distinct tasks at equal rollout budget $N \cdot K$: adding $\hat{p}_i=0$ traces degrades `k1_single` (`0.353 → 0.339` PRM800K; `0.389 → 0.381/0.388` ActPRM), and $K>1$ wins under strict fixed budgets on both PRM800K and ActPRM.
- Relying on pure outcome-only representation scorers (D003) under realistic automatic answer-verification noise (ActPRM collapses to `0.178` vs sibling distillation `0.428`–`0.429`).

## Left open

- Interactive tool-use and multi-agent failure attribution with $K>1$ root-level rollouts, where single-trace `<think>` cannot reconstruct hidden environment state.
- Upgrading the single-trace student from frozen Layer-27 embeddings (ceiling ~0.46–0.49) to LoRA fine-tuning, plus zero-shot transfer (e.g., ProcessBench).
- Label-free Stage-1 teacher calibration/sharpness gating to catch VersaPRM-style overconfident sibling distillation without validation step labels.
- Re-checking ActPRM outcome-only representation baselines under a stricter symbolic math equivalence grader (`math_verify`).
