---
id: D003
title: A label-free boundary-excess rule gated by terminal outcome AUROC (gated_min_edge_excess) selects the winning representation-based scorer per dataset without step labels (0.287 VersaPRM early, 0.332 PRM800K on locked ten-seed test)
parents: [D001]
status: worked
campaign: docs/campaigns/2026-12-03-C002_single_survival_scorer
---

## Question

When complementary outcome-only representation scorers win on different datasets (per-step value probe with relative drop on VersaPRM; survival model with first-error posterior on PRM800K), can a fixed selection rule that uses validation outcomes alone—and zero step labels or test labels—automatically pick the winning scorer for each dataset?

## Ruling

Written at closing on 2026-12-05.

Carry forward the two complementary representation-based scorers (`c001_value_reldrop` and `factv2_g0.2_bal`) paired with the label-free selection rule `gated_min_edge_excess`: retain only candidates whose validation terminal outcome AUROC is within 0.02 of the pool best, then choose the candidate with the smallest excess share of failed validation traces blamed on step 1 or step $T$ above the uniform rate. On the 16-candidate `all_methods` validation pool, `gated_min_edge_excess` selects `c001_value_reldrop` on VersaPRM (0.245 early Step@1, rank 1/16) and `factv2_g0.2_bal` on PRM800K (0.311 Step@1, rank 3/16; Spearman +0.87 with Step@1 and +0.89 with AUROC). Locked once on the test splits over ten seeds, those zero-step-label picks reach 0.347 ± 0.011 All / 0.287 ± 0.016 Early Step@1 (offset -0.14) on VersaPRM and 0.332 ± 0.014 Step@1 (AUROC 0.767, offset -0.40) on PRM800K, matching the ten-seed C001 per-dataset winners (0.287 and 0.341) within one standard deviation using zero step labels.

Evidence: `assets/experiments/c002_single_survival_scorer/factorised_v2/factorised_v2_val.json`, `assets/experiments/c002_single_survival_scorer/label_free_selection/label_free_selection.json`, `assets/experiments/c002_single_survival_scorer/locked_test/locked_test.json`; worklogs `label_free_selection.md` and `locked_test.md`.

## Rules out

- Selecting step-attribution scorers by common terminal outcome NLL (`min_terminal_nll`), terminal outcome AUROC (`max_terminal_auroc`), or mean prefix outcome AUROC (`max_mean_prefix_auroc`) alone: none ranks both datasets well (`label_free_selection`).
- Using `min_edge_excess` without an outcome-quality gate: a random or degenerate scorer achieves zero edge excess and would win without the terminal AUROC gate (`label_free_selection`).
- Comparing training validation outcome loss across different prefix weights $\gamma$ (apples-to-oranges because prefix NLL has strictly higher Bayes entropy than terminal NLL).

## Left open

- Validating `gated_min_edge_excess` (fixed margin 0.02, zero retuning) untouched on an unseen third benchmark (e.g., ProcessBench) and a second LLM backbone so selection-rule meta-choice is tested out of sample.
- Whether adding more representation-based candidate families (e.g., earlier layers or bidirectional survival) keeps `gated_min_edge_excess` accurate.
