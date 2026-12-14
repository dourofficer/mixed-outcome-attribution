# synthetic_identification

**Campaign:** `docs/campaigns/2026-12-03-C002_single_survival_scorer/` (node D002)

## What it does

Generates traces in which one step is planted as the first error and a trace passes if and only if no step errs, then asks which survival model puts its blame on the planted step when trained on outcomes alone. Four conditions: pass rate 10% or 50%, with or without a signal on the last step that reveals the outcome. Models: the terminal survival likelihood (`lam_sparse = 0.05`), the prefix-supervised model with a prompt prior, the unanchored `factorised_old` model, the fixed `factorised_v2` model (prompt-anchored, class-balanced, sparse) at prefix weights 0.5 and 1.0, the same MLP trained on the planted steps (upper bound), and the two position baselines.

## Setup

Named in `scripts/experiments/c002_single_survival_scorer/synthetic_identification/config.yaml`:

- dataset `synthetic_planted_errors_v1`: the generator's dimensions, signals and conditions
- metric `first_error_step_v1`, on the synthetic test split against the planted step

## Stages

1. **train** (CPU, `params.n_jobs` processes of one thread): `run.py` runs every (condition, seed), each with its own data, and writes one file per pair, then the summary.

```bash
SMOKE=1 bash scripts/experiments/c002_single_survival_scorer/synthetic_identification/script.sh   # rehearsal into smoke/
bash scripts/experiments/c002_single_survival_scorer/synthetic_identification/script.sh           # real run
```

Outputs go to `assets/experiments/c002_single_survival_scorer/synthetic_identification/`: `runs/<condition>/seed<k>.json` and `synthetic_identification.json`. The data are regenerated from the setup file and the seed, and are not stored. Results and their meaning go to the campaign worklog `worklogs/synthetic_identification.md`.

## Tests

```bash
uv run pytest src/experiments/c002_single_survival_scorer/synthetic_identification/tests/ -q
```

`tests/test_generate.py` checks the pass rate of each condition, that a trace passes exactly when it has no planted error, that the error signal sits on the planted step and the reveal signal on the last step, and that no task is in two splits. The models and losses are tested in `src/utils/tests/test_prefix_survival.py`.
