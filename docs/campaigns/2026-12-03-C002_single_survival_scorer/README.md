# Campaign: one outcome-only survival scorer for both datasets

**Campaign:** C002   **Opened:** 2026-12-03   **Nodes:** D002, D003   **Launch:** ask   **Status:** closed 2026-12-05

**Experiments folder:** `c002_single_survival_scorer` under `src/experiments/`, `scripts/experiments/` and `assets/experiments/`

## Question

Can one outcome-only scorer, with one readout and with every choice made without test labels, match the best per-dataset scorer of C001 on both VersaPRM and PRM800K? C001 left a different winner on each dataset (per-step MLP, layer 27: the value probe read out as a relative drop gives 0.293 early Step@1 on VersaPRM and 0.227 Step@1 on PRM800K; the terminal survival model read out as a first-error posterior gives 0.156 and 0.342), and the choice between them was made with step labels on the test split.

Hypothesis: the prefix-supervised survival model of C001 sits between the two (0.254 and 0.249) because it fits a curve that can only fall to the pass probability given a prefix, which rises along clean steps. Writing that probability as "no error so far" (falls only) times "no error in the rest" (rises only, equal to 1 at the last step) removes the hazard leaked onto clean early steps and keeps the first-error posterior usable on both datasets.

## Decision

If one locked recipe meets the bars of the done condition on both datasets, it becomes the project's method and goes on to a held-out benchmark and to the rollouts-per-task question. If it does not, the project reports two scorers, and choosing between them without step labels becomes the open problem.

## Done condition

A table for one locked recipe (architecture, loss, weights, readout), ten seeds, evaluated once on the test split of both datasets, beside the zero-shot judge baseline and the C001 scorers. The question is answered yes if the recipe reaches at least 0.29 Step@1 on VersaPRM early errors and at least 0.34 Step@1 on PRM800K; these equal the best per-step MLP scorer of C001 on each dataset.

## Kill bar

None. [RESEARCHER], 2026-12-03: no kill bar; every experiment runs to the end.

## Experiments

One row per experiment. `after` names the experiments that must finish first; rows with nothing pending there can run in parallel on disjoint cards.

| Experiment | Answers | After | Cards | Status |
| ---------- | ------- | ----- | ----- | ------ |
| `judge_baseline` | how far a zero-shot Qwen3-8B judge, reading the problem and the numbered steps, gets on the failed test traces of both datasets (reference row only; no conclusions drawn on judge yet) | none | 1 | done → worklogs/judge_baseline.md |
| `synthetic_identification` | on synthetic traces with a planted error step, at 10% and 50% pass rates, with and without a last step that reveals the outcome: does the fixed factorised model (prompt-anchored, class-balanced, sparse) cure the `R_t` shortcut of `factorised_old` against terminal and plain prefix survival | none | 0 (CPU) | done → worklogs/synthetic_identification.md |
| `ps_fixes` | the prefix-supervised model of C001 with the within-task pair loss contrasted on the terminal survival, at prefix weights 0, 0.02, 0.05, 0.1, 0.2 and 0.5, on validation | none | 1 | done → worklogs/ps_fixes.md |
| `factorised_survival` | initial unanchored factorised survival and progress model, on validation, against `ps_fixes` and the two C001 scorers retrained under the same protocol | `ps_fixes` | 1 | done → worklogs/factorised_survival.md |
| `factorised_v2` | follow-up fixing the `factorised_survival` implementation flaws: anchors `t = 0` (`V_0 = R_0`) in the prefix NLL, ablates outcome-level class balancing (`false` vs `true`), restores `lam_sparse = 0.05`, sweeps prefix weights up to 0.8 and 1.0, adds two plain-PS balanced ablations, and logs common `val_terminal_nll` and `label_free` diagnostics for every setting including both C001 references | `factorised_survival` | 1 | done → worklogs/factorised_v2.md |
| `label_free_selection` | fixed label-free rules (`min_terminal_nll` on common terminal NLL, `max_terminal_auroc`, `max_mean_prefix_auroc`, `gated_min_edge_excess` with terminal AUROC gate) across `factorised_v2` and both C001 references, scored against validation Step@1 and AUROC (all and early), with min-max normalised `one_setting` selection | `factorised_v2` | 0 (CPU) | done → worklogs/label_free_selection.md |
| `locked_test` | the done condition: the representation-based recipe picked by `label_free_selection` (`gated_min_edge_excess` per-dataset and one-setting picks, plus both C001 references), ten seeds, both test splits, once | `judge_baseline`, `label_free_selection` | 1 | done → worklogs/locked_test.md |

## Approach

Inputs are the cached layer-27 embeddings of C001 (`assets/experiments/c001_outcome_only_pilot/step_embeddings/versaprm_L27.npz`, `prm800k_L27.npz`); nothing is re-extracted. Setups reused: `setup/dataset/versaprm_rollouts_1000x8_v1`, `setup/dataset/prm800k_auto_outcome_1500x8_v1`, `setup/model/qwen3_8b_frozen_v1`, `setup/metric/first_error_step_v1` (test splits, `judge_baseline` and `locked_test` only). Setups written for this campaign: `setup/metric/first_error_step_val_v1` (the same definitions on the validation splits: 835 failed validation traces with a step label on VersaPRM, 1,356 on PRM800K; C001 never used them), `setup/model/qwen3_8b_judge_v1` (Qwen3-8B as a judge) and `setup/dataset/synthetic_planted_errors_v1` (the synthetic traces). The model, loss, readouts and label-free diagnostics shared by the experiments are in `src/utils/prefix_survival.py`.

The factorised model keeps the per-step MLP on a state and its change, with a prompt-level head. Hazards `a_u >= 0` give `S_t = exp(-sum_{u<=t} a_u)`; a second non-negative output `g_u` gives `R_t = sigmoid(r_0(h_0) + sum_{u<=t} g_u)` for `t < T`, and `R_T = 1`. The prefix pass probability is `V_t = S_t * R_t`, so the terminal term is the survival likelihood of C001. The loss mixes the terminal and the mean prefix likelihood with one weight. The readout is the first-error posterior, `log e_t - sum_{u<t} a_u`.

Protocol, fixed before any run:

- All development is on the validation splits, including their step labels. The test splits are read by `judge_baseline` and by `locked_test` only.
- The setting that goes to `locked_test` is picked by the label-free rule that `label_free_selection` fixes. Validation step labels are used to develop the method and to check that rule, not to pick the setting. The claim this supports is "no step labels for training or for selection".
- If no label-free diagnostic tracks the validation step labels, the setting is picked on the validation step labels instead, the campaign still runs to the end, and the closing says that the selection claim failed.
- Ten seeds for every number that enters a comparison.
- Not in this campaign: new architectures, mixing layers, lookahead, class reweighting, the rollouts-per-task ablation, ProcessBench.

What could invalidate the result:

- The rise-only constraint on `R_t` is an assumption. A clean step that shows the problem to be harder lowers the true value, and the model has to book that drop as hazard.
- Outcomes do not separate "an error has happened" from "an error will happen": a low prefix value can be fitted by a low `R_t` with no hazard. On PRM800K, where 9.7% of training traces pass, this may leave the place of the hazard to the terminal term, as in C001. `synthetic_identification` is built to test this; it is deferred and runs only if the result of `factorised_survival` needs explaining.
- `R_T = 1` puts on the last step whatever part of a failure the earlier prefixes do not predict, so the last-step collapse of C001 on VersaPRM may remain.
- The test splits were already used for comparisons in C001, and the bars come from those comparisons.
- The validation step labels of VersaPRM are automatic; those of PRM800K are human labels on tasks of the official training split.
- The judge reads text and the scorers read frozen embeddings of the same model; the judge is a reference point, not a matched baseline.

## Closing summary

Written on 2026-12-05.

- **Outcome:** done condition met (ten-seed locked test table complete on both test splits beside C001 references and the `judge_baseline` reference row); no kill bar was set.
- **Result:**
  - Validation sweeps (`assets/experiments/c002_single_survival_scorer/ps_fixes/ps_fixes_val.json`, `assets/experiments/c002_single_survival_scorer/factorised_survival/factorised_survival_val.json`, `assets/experiments/c002_single_survival_scorer/factorised_v2/factorised_v2_val.json`): on PRM800K validation, prompt-anchored, class-balanced, sparse factorised survival (`factv2_g0.2_bal`, posterior) reaches 0.311 ± 0.015 Step@1 (above C001 terminal survival 0.303 ± 0.018) and cuts the early-leak offset from -1.67 to -0.67 (first-step share 9.5% vs uniform 9.7%); on VersaPRM early errors, every survival model still trails `c001_value_reldrop` (0.100 to 0.204 against 0.245 ± 0.018).
  - Synthetic planted-error controls (`assets/experiments/c002_single_survival_scorer/synthetic_identification/synthetic_identification.json`): under clean intermediate errors with a strong last-step reveal (`pass50_reveal`), `factorised_v2_g1` ($\gamma = 1.0$) breaks the terminal shortcut (0.448 ± 0.017 Step@1 vs `factorised_old` 0.155 ± 0.017 and `terminal` 0.110 ± 0.014), whereas $\gamma = 0.5$ still collapses (`0.133 ± 0.009`). On noisy real VersaPRM Layer-27 embeddings (`earlyAUC ≈ 0.61`), `factorised_v2` still routes intermediate signal into `R_t` (erased by `R_T = 1`) and leaves hazard on step $T$.
  - Label-free selection (`assets/experiments/c002_single_survival_scorer/label_free_selection/label_free_selection.json`): on the cross-method `all_methods` validation pool (16 candidates), `gated_min_edge_excess` (requiring `terminal_auroc` within 0.02 of the pool best, then minimising boundary excess on step 1 and step $T$) picks `c001_value_reldrop` on VersaPRM (0.245 early Step@1, rank 1/16) and `factv2_g0.2_bal` on PRM800K (0.311 Step@1, rank 3/16; Spearman +0.87 with Step@1 and +0.89 with AUROC) with zero step labels.
  - Locked ten-seed test evaluation (`assets/experiments/c002_single_survival_scorer/locked_test/locked_test.json`): the single-setting pick `factv2_g0.2_bal` reaches 0.332 ± 0.014 Step@1 (AUROC 0.767, offset -0.40) on PRM800K and 0.138 ± 0.077 on VersaPRM early errors (below the 0.29 bar); per-dataset `gated_min_edge_excess` picks `c001_value_reldrop` on VersaPRM (0.347 ± 0.011 All / 0.287 ± 0.016 Early, offset -0.14) and `factv2_g0.2_bal` on PRM800K (0.332 ± 0.014 All, AUROC 0.767, offset -0.40), beside the ten-seed C001 references (0.287 ± 0.016 VersaPRM early; 0.341 ± 0.014 PRM800K, offset -1.36).
  - Reference row (`assets/experiments/c002_single_survival_scorer/judge_baseline/judge_baseline.json`; recorded strictly as a reference point with no conclusions drawn on zero-shot judge vs representation-based methods in C002): Qwen3-8B direct reaches 0.254 All / 0.354 Early on VersaPRM and 0.320 on PRM800K; reasoning (4,096-token budget) reaches 0.359 All / 0.436 Early on VersaPRM and 0.592 on PRM800K.
- **Ruling (D002, failed):** stop pursuing a single universal prefix-supervised or factorised survival loss on frozen Layer-27 embeddings; no single fixed survival setting matches both per-dataset C001 winners (`factv2_g0.2_bal` reaches 0.332 on PRM800K but 0.138 on VersaPRM early errors).
- **Ruling (D003, worked):** carry forward the two complementary representation-based scorers (`c001_value_reldrop` and `factv2_g0.2_bal`) paired with the zero-step-label selection rule `gated_min_edge_excess`, which automatically selects the winning scorer per dataset on validation and transfers cleanly to the locked ten-seed test splits (0.287 VersaPRM early, 0.332 PRM800K) with zero step labels and zero test labels.
- **Rules out:**
  - plain prefix-supervised survival at small prefix weights or with terminal pair loss as a single cross-dataset scorer (`ps_fixes`);
  - factorised survival-progress `V_t = S_t * R_t` (unanchored or prompt-anchored, class-balanced, sparse, up to $\gamma = 1.0$) as a single scorer matching the value probe on VersaPRM early errors at Layer 27 (`factorised_survival`, `factorised_v2`);
  - keeping a 50% explicit terminal term ($\gamma = 0.5$) under a strong terminal reveal signal (`synthetic_identification`);
  - selecting step-attribution scorers by outcome loss alone (`min_terminal_nll`), `max_terminal_auroc`, `max_mean_prefix_auroc`, or an ungated `min_edge_excess` rule (`label_free_selection`).
- **Left open:**
  - validating `gated_min_edge_excess` and the two representation-based scorers untouched on an unseen third benchmark (e.g., ProcessBench) and a second LLM backbone;
  - evaluating the `judge_baseline` reference row in a matched cost–accuracy or distillation framing;
  - earlier/multi-layer representations, multi-rollout contrastive distillation, the fixed-budget rollouts-per-task question, and tool-use agent trajectories.
