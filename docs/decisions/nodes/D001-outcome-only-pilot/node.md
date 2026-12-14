---
id: D001
title: Pass/fail outcomes alone localise the first error step on frozen step embeddings (0.362 Step@1 on PRM800K against 0.462 with step labels); a gain from several rollouts per task is not shown
parents: []
status: worked
campaign: docs/campaigns/2026-12-03-C001_outcome_only_pilot
---

## Question

Root of the project. Step labels are the bottleneck of failure attribution: human-labelled benchmarks are small, and labelling by counterfactual replay needs an environment that can be restarted from intermediate steps. Several graded rollouts per task come for free with any pass-at-K evaluation. If outcomes alone identify the error step, the attributor can be trained without labels; and tasks with both passing and failing rollouts should separate what a step did from how hard the task is.

The campaign tests this on two datasets of reasoning traces with frozen step embeddings and small heads, against position and length heuristics, a success-only baseline, single-rollout training and a step-label upper bound.

Kill bar, from the proposal of 2 December 2026 (to be confirmed by [RESEARCHER]): if the outcome-only methods fail to beat both the position heuristics and single-rollout training once length shortcuts are controlled for, root-level outcomes do not identify steps, and the line is not rescued with more outcome-only variants.

## Ruling

Written by `/close` on 2026-12-03.

Training on pass/fail outcomes alone, on frozen Qwen3-8B step embeddings, localises the first error step well above position and length heuristics on both datasets. Two scorers are carried forward: the per-step value probe read out as a relative drop, and the terminal survival model read out as a first-error posterior. The project no longer claims that the within-task contrast of mixed outcomes is what makes this work.

| Setting | Outcome-only, best | Best heuristic | Trained on step labels |
| ------- | ------------------ | -------------- | ---------------------- |
| PRM800K, human labels, Step@1 | 0.362 (bidirectional survival, posterior readout) | 0.188 (longest step) | 0.462 |
| VersaPRM, all failed traces, Step@1 | 0.342 (per-step value probe, relative drop) | 0.289 (always the last step) | 0.519 |
| VersaPRM, early errors, Step@1 | 0.293 (same probe) | 0.236 (longest step) | 0.462 |

At 4,000 training traces on VersaPRM, 1,000 tasks × 4 rollouts against 4,000 tasks × 1 rollout gives +0.8 points Step@1 on all failed traces and +3.4 on early errors, under the proposal's 5-point bar.

Evidence: `assets/experiments/c001_outcome_only_pilot/prm800k_human_labels/exp3_prm800k_L27.json`, `assets/experiments/c001_outcome_only_pilot/last_step_collapse/diag_m3_sink.json`, `assets/experiments/c001_outcome_only_pilot/versaprm_head_to_head/versaprm_L27.json`, `assets/experiments/c001_outcome_only_pilot/rollouts_vs_breadth/exp2_stepmlp_L27.json`, `assets/experiments/c001_outcome_only_pilot/prefix_supervised_survival/ps_survival_both.json`; worklogs in the campaign folder; report `notes/reports/2026-12-03-mixed-outcome-attribution/report.pdf`.

## Rules out

- The bidirectional or causal Transformer survival model on VersaPRM at layer 27 (0.065 Step@1 on early errors), and sparsity or margin weights as its fix.
- Bidirectional attention as the cause of that last-step collapse.
- Prefix supervision of the survival curve without a prompt-level prior: it collapses to the first step on both datasets.
- Weighting tasks by outcome variance, and training on mixed-outcome tasks only.
- Position or length shortcuts as the explanation of the PRM800K result.

## Left open

- No scorer is best on both datasets, and choosing between them took step labels.
- Whether several rollouts per task help at a fixed number of traces: the per-step probe says yes by 3.4 points on early errors, the Transformer value model ordered the regimes the other way.
- Every comparison was made on the test split, with three seeds.
- No LLM-judge baseline, no agent trajectories, frozen embeddings at two layers only.
- Small prefix weights and masking the last step were not tried.
