---
id: D002
title: No single outcome-only survival scorer on frozen Layer-27 embeddings matches both per-dataset C001 winners (factv2_g0.2_bal reaches 0.332 on PRM800K but 0.138 on VersaPRM early errors)
parents: [D001]
status: failed
campaign: docs/campaigns/2026-12-03-C002_single_survival_scorer
---

## Question

D001 left open that no scorer is best on both datasets and that choosing between them took step labels on the test split: the per-step value probe read out as a relative drop wins VersaPRM early errors (0.293 Step@1) and is weakest on PRM800K (0.227); the terminal survival model read out as a first-error posterior does the reverse (0.156 and 0.342 as a per-step MLP). The prefix-supervised survival model meant to join them sits between (0.254 and 0.249).

The campaign tests one cause and one fix: that model fits a curve that can only fall to a prefix pass probability that rises along clean steps; writing the probability as "no error so far" times "no error in the rest" should remove the leaked early hazard. All development is on validation splits, the setting is picked by a label-free rule, and one locked recipe is run once on both test splits with ten seeds, beside a zero-shot judge. Bars: at least 0.29 Step@1 on VersaPRM early errors and 0.34 on PRM800K.

Kill bar: none ([RESEARCHER], 2026-12-03); every experiment runs to the end.

## Ruling

Written at closing on 2026-12-05.

Stop pursuing a single universal prefix-supervised or factorised survival loss on frozen Layer-27 embeddings. Even after fixing prompt anchoring (`t = 0`), class-balancing outcomes, restoring `lam_sparse = 0.05`, and sweeping $\gamma$ up to 1.0, the single locked survival model (`factv2_g0.2_bal`, posterior) reaches 0.332 ± 0.014 Step@1 (AUROC 0.767, offset -0.40, improving early-leak bias over C001's -1.36) on PRM800K test, but stays at 0.138 ± 0.077 Step@1 on VersaPRM early errors (well below the 0.29 bar and `c001_value_reldrop`'s 0.287 ± 0.016). Synthetic controls confirm why: `factorised_v2_g1` breaks the last-step shortcut when intermediate error cues are clean (`pass50_reveal`: 0.448 vs `factorised_old` 0.155), but on noisy real VersaPRM Layer-27 embeddings the asymmetry between reversible `R_t` (`R_T = 1`) and irreversible hazard `S_t` still routes noisy prefix signal into `R_t` and leaves hazard on step $T$. The project carries two complementary scorers forward and relies on zero-step-label selection (node D003).

Evidence: `assets/experiments/c002_single_survival_scorer/ps_fixes/ps_fixes_val.json`, `assets/experiments/c002_single_survival_scorer/factorised_survival/factorised_survival_val.json`, `assets/experiments/c002_single_survival_scorer/factorised_v2/factorised_v2_val.json`, `assets/experiments/c002_single_survival_scorer/synthetic_identification/synthetic_identification.json`, `assets/experiments/c002_single_survival_scorer/locked_test/locked_test.json`; worklogs in the campaign folder.

## Rules out

- Plain prefix-supervised survival at small prefix weights or with terminal pair loss as a single cross-dataset scorer (`ps_fixes`).
- Factorised survival-progress `V_t = S_t * R_t` (unanchored or prompt-anchored, class-balanced, sparse, up to $\gamma = 1.0$) as a single scorer matching the value probe on VersaPRM early errors at Layer 27 (`factorised_survival`, `factorised_v2`).
- Keeping a 50% explicit terminal loss term ($\gamma = 0.5$) under a strong last-step reveal signal (`synthetic_identification`).

## Left open

- Earlier or multi-layer frozen representations (where the terminal answer shortcut on VersaPRM may be weaker).
- Multi-rollout contrastive distillation, the fixed-budget rollouts-per-task question, and tool-use agent trajectories.
- Matched cost–accuracy comparison against the `judge_baseline` reference row (`assets/experiments/c002_single_survival_scorer/judge_baseline/judge_baseline.json`, recorded without conclusions in C002).
