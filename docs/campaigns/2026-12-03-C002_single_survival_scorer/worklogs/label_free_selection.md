# Worklog: `label_free_selection`

## 2026-12-04, run 1

```
Run:      fixed label-free selection rules (min_terminal_nll, max_terminal_auroc, max_mean_prefix_auroc, gated_min_edge_excess) over factorised_v2 + C001 references
Command:  bash scripts/experiments/c002_single_survival_scorer/label_free_selection/script.sh
Needs:    0 GPUs, seconds
Writes:   assets/experiments/c002_single_survival_scorer/label_free_selection/label_free_selection.json
Smoke:    passed, 19 candidates across 3 pools, under 5 seconds, CPU
Resume:   yes, skips stage when .select.done exists
Decides:  fixes the label-free selection rule and picks the representation-based recipe for locked_test
```

Launched on [RESEARCHER]'s "go" immediately after `factorised_v2` finished.

**Ended** 2026-12-04 in under 5 seconds. `.select.done` and `.done` are present, and `label_free_selection.json` holds all 92 candidates (16 in `all_methods`, 15 in `posterior`, 15 in `hazard` × 2 datasets).

**What was run.** Four fixed label-free rules (`min_terminal_nll` on common population-calibrated terminal NLL, `max_terminal_auroc`, `max_mean_prefix_auroc`, and `gated_min_edge_excess` requiring `terminal_auroc` within `0.02` of the pool best) evaluated on `factorised_v2_val.json` (including both C001 references) across three pools (`all_methods`, `posterior`, `hazard`), reporting Spearman correlations against `target` Step@1, `all_step1`, `early_auroc`, and `all_auroc`, plus `per_dataset` and min-max normalised `one_setting` picks.

**Result** (`assets/experiments/c002_single_survival_scorer/label_free_selection/label_free_selection.json`):

Spearman correlations on the cross-method `all_methods` pool (16 candidates per dataset: 15 survival settings with `posterior` readout + `c001_value_reldrop` with `reldrop` readout):

| Dataset | Metric | `min_terminal_nll` | `max_terminal_auroc` | `max_mean_prefix_auroc` | `gated_min_edge_excess` |
| --- | --- | --- | --- | --- | --- |
| PRM800K | `target` (`all` Step@1) | +0.37 | +0.53 | -0.51 | **+0.87** |
| PRM800K | `all_auroc` | +0.42 | +0.55 | -0.49 | **+0.89** |
| PRM800K | `early_auroc` | +0.48 | +0.60 | -0.48 | **+0.83** |
| VersaPRM | `target` (`early` Step@1) | -0.02 | +0.35 | -0.50 | +0.03 |
| VersaPRM | `early_auroc` | -0.05 | +0.33 | -0.59 | -0.09 |
| VersaPRM | `all_auroc` | +0.41 | +0.14 | -0.89 | -0.58 |

Picks on `all_methods` (per dataset vs one shared setting):

| Rule | Mode | PRM800K pick (Val Step@1, rank) | VersaPRM pick (Val Early Step@1, rank) |
| --- | --- | --- | --- |
| `min_terminal_nll` | per-dataset | `factv2_g0.8_unbal` (`0.227`, 14/16) | `factv2_g0.1_unbal` (`0.116`, 8/16) |
| `max_terminal_auroc` | per-dataset | `factv2_g0.5_unbal` (`0.262`, 9/16) | `c001_terminal_survival` (`0.135`, 4/16) |
| `max_mean_prefix_auroc` | per-dataset | `factv2_g0.8_unbal` (`0.227`, 14/16) | `c001_value_reldrop` (`0.245`, 1/16) |
| **`gated_min_edge_excess`** | **per-dataset** | **`factv2_g0.2_bal` (`0.311`, 3/16)** | **`c001_value_reldrop` (`0.245`, 1/16)** |
| `gated_min_edge_excess` | one-setting | `factv2_g0.2_bal` (`0.311`, 3/16) | `factv2_g0.2_bal` (`0.115`, 9/16) |
| `oracle_step_labels` | per-dataset | `factv2_g0_unbal` (`0.313`, 1/16) | `c001_value_reldrop` (`0.245`, 1/16) |
| `oracle_step_labels` | one-setting | `c001_terminal_survival` (`0.303`, 6/16) | `c001_terminal_survival` (`0.135`, 4/16) |

**Insight.**

- **Per-dataset label-free selection across the representation-based family succeeds cleanly with `gated_min_edge_excess`:** on `all_methods`, `gated_min_edge_excess` picks **`c001_value_reldrop` (`0.245`, rank 1/16 — exact oracle)** on VersaPRM and **`factv2_g0.2_bal` (`0.311`, rank 3/16, beating `c001_terminal_survival` `0.303` and within 0.002 of oracle `0.313`)** on PRM800K, using zero step labels.
- **Why the outcome gate is essential:** on VersaPRM, `c001_value_reldrop` passes the gate (`tAUC = 0.818` vs best `0.819`) with by far the lowest boundary excess (`first = 0.118, last = 0.250` vs `last > 0.50` for every survival model). On PRM800K, `c001_value_reldrop` fails the outcome gate (`tAUC = 0.868 < 0.901 - 0.02 = 0.881`), leaving the survival models where `gated_min_edge_excess` correlates `+0.87` with Step@1 and `+0.89` with `all_auroc` and picks the near-zero-bias `factv2_g0.2_bal` (`first = 0.095, last = 0.097` vs uniform `0.097`).
- **Why VersaPRM Spearman looks near zero (`+0.03`) even though top-1 pick is rank 1/16:** 12 of the 16 candidates on VersaPRM are nearly identical collapsed `factv2` models (`early` Step@1 `0.100–0.118`), and the two `plainv2` models (`0.147`, `0.186`) fail the `0.02` `tAUC` gate (`0.785`, `0.754` vs `0.819`), so `gated_min_edge_excess` correctly separates the one non-collapsed high-`tAUC` winner (`c001_value_reldrop`) at rank 1 while ranking collapsed models noisily below it.
- **Outcome-loss and AUROC rules alone fail:** even after fixing `min_terminal_nll` to a common population-calibrated loss, neither `min_terminal_nll` nor `max_terminal_auroc` nor `max_mean_prefix_auroc` identifies a good scorer on both datasets (`min_terminal_nll` picks rank 14/16 on PRM800K and 8/16 on VersaPRM).

**What it rules out.** That outcome loss or outcome AUROC alone can select step-attribution scorers across datasets, and that one single fixed survival setting (`one_setting`) can match both datasets (even `oracle_step_labels` `one_setting` gets `0.303 / 0.135`).

**For the campaign's question.** This splits C002's question into a sharp, actionable result: (1) **one single model architecture/setting** does not beat both per-dataset C001 winners (`one_setting` oracle is `0.303 / 0.135`), **but** (2) **one single label-free meta-procedure** (`gated_min_edge_excess` selecting per dataset from the representation-based pool using validation outcomes alone, zero step labels) recovers the exact winner on VersaPRM (`c001_value_reldrop`, `0.245`) and beats C001 on PRM800K (`factv2_g0.2_bal`, `0.311`). Next step: lock this exact zero-step-label selection procedure (and report both its per-dataset picks and the single-setting pick) in `locked_test` on both test splits with ten seeds.
