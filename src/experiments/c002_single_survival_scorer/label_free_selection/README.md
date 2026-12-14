# label_free_selection

**Campaign:** `docs/campaigns/2026-12-03-C002_single_survival_scorer/` (node D002)

## What it does

Takes every trained setting of `factorised_v2` (14 survival settings plus both retrained C001 references, all with common population-calibrated `val_terminal_nll` and `label_free` diagnostics) and evaluates three pools (`posterior`, `hazard`, and `all_methods` pairing each scorer with its native primary readout). Four label-free rules are tested: lowest common terminal NLL (`min_terminal_nll`), highest terminal outcome AUROC (`max_terminal_auroc`), highest mean prefix outcome AUROC (`max_mean_prefix_auroc`), and least excess boundary blame among candidates within `auroc_margin` of the pool's best terminal AUROC (`gated_min_edge_excess`). For each rule it reports Spearman correlations against `target` Step@1, `all_step1`, `early_auroc`, and `all_auroc`, plus its pick per dataset and its one shared pick across datasets (highest mean min-max normalised score).

## Setup

Named in `scripts/experiments/c002_single_survival_scorer/label_free_selection/config.yaml`: datasets `versaprm_rollouts_1000x8_v1` and `prm800k_auto_outcome_1500x8_v1`, model `qwen3_8b_frozen_v1`, metric `first_error_step_val_v1`. The input is the validation summary `factorised_v2_val.json`, read in place.

## Stages

1. **select** (CPU, seconds): `run.py` reads the two summaries and writes `label_free_selection.json`.

```bash
SMOKE=1 bash scripts/experiments/c002_single_survival_scorer/label_free_selection/script.sh   # rehearsal on the smoke summaries
bash scripts/experiments/c002_single_survival_scorer/label_free_selection/script.sh           # real run
```

Outputs go to `assets/experiments/c002_single_survival_scorer/label_free_selection/`. Results and their meaning go to the campaign worklog `worklogs/label_free_selection.md`.

## Tests

```bash
uv run pytest src/experiments/c002_single_survival_scorer/label_free_selection/tests -q
```

They check that no rule reads the step-label target, the edge-excess score on a hand case, the picks and ranks on a hand case, and that a rule ordering settings as the target has correlation 1.
