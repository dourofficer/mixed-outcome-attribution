# rollout_splits

**Campaign:** `docs/campaigns/2026-12-03-C001_outcome_only_pilot/` (node D001)

## What it does

Builds the two split files every other experiment reads: for each dataset, tasks are assigned to one split, and each task keeps several rollouts with their pass/fail outcome.

## Setup

Named in `scripts/experiments/c001_outcome_only_pilot/rollout_splits/config.yaml`:

- dataset `versaprm_rollouts_1000x8_v1`: 1,000 training tasks × 8 rollouts, 250 validation and 250 test tasks
- dataset `prm800k_auto_outcome_1500x8_v1`: 1,500 training tasks with up to 8 solutions and automatic outcomes; human first-error labels on the test split

## Stages

1. **versaprm** (CPU): `versaprm.py` filters traces by length, shuffles tasks with the setup's seed, draws 8 rollouts per task.
2. **prm800k** (CPU): `prm800k.py` computes the automatic outcome by matching the final answer to the gold answer (LaTeX normalisation, then sympy), draws training and validation tasks from the official train split, and keeps the official test split whole.

```bash
SMOKE=1 bash scripts/experiments/c001_outcome_only_pilot/rollout_splits/script.sh   # rehearsal into smoke/
bash scripts/experiments/c001_outcome_only_pilot/rollout_splits/script.sh           # real run
```

Outputs go to `assets/experiments/c001_outcome_only_pilot/rollout_splits/`: `*_splits.jsonl` (one trace per line) and `*_summary.json` (counts). Results and their meaning are in the campaign worklog `worklogs/rollout_splits.md`.

The result files in the output folder are those of the pilot run of 2026-12-03 and carry `.done` markers, so the script skips them. A real rerun means removing the markers, which needs [RESEARCHER]'s word.

## Tests

```bash
uv run pytest src/experiments/c001_outcome_only_pilot/rollout_splits/tests/ -q
```

`tests/test_versaprm_split.py` builds a small source file and checks that no task is in two splits, that every task has the requested number of rollouts, that the task pass rate is the mean outcome of the drawn rollouts, and that a seed fixes the split.
