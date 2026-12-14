# prefix_supervised_survival

**Campaign:** `docs/campaigns/2026-12-03-C001_outcome_only_pilot/` (node D001)

## What it does

Supervises the survival curve of a hazard model at every prefix, not only at the end, for three scorers, with and without a pass probability read from the prompt, on both datasets.

## Setup

Named in `scripts/experiments/c001_outcome_only_pilot/prefix_supervised_survival/config.yaml`:

- dataset `versaprm_rollouts_1000x8_v1`: 1,000 training tasks × 8 rollouts, 250 validation and 250 test tasks
- dataset `prm800k_auto_outcome_1500x8_v1`: 1,500 training tasks with up to 8 solutions and automatic outcomes; human first-error labels on the test split
- model `qwen3_8b_frozen_v1`: frozen Qwen3-8B, mean-pooled step embeddings
- metric `first_error_step_v1`: Step@1, within one step, per-trace AUROC, signed offset; all and early failed traces

## Stages

1. **train** (GPU, or CPU for the smoke run): `run.py` trains every setting on three seeds and writes one result file. Run it inside a Slurm allocation with one GPU.

```bash
SMOKE=1 bash scripts/experiments/c001_outcome_only_pilot/prefix_supervised_survival/script.sh   # rehearsal into smoke/
bash scripts/experiments/c001_outcome_only_pilot/prefix_supervised_survival/script.sh           # real run
```

Outputs go to `assets/experiments/c001_outcome_only_pilot/prefix_supervised_survival/`: `ps_survival_both.json`. Results and their meaning are in the campaign worklog `worklogs/prefix_supervised_survival.md`.

The result files in the output folder are those of the pilot run of 2026-12-03 and carry `.done` markers, so the script skips them. A real rerun means removing the markers, which needs [RESEARCHER]'s word.

## Tests

```bash
uv run pytest src/experiments/c001_outcome_only_pilot/prefix_supervised_survival/tests/ -q
```

`tests/test_loss.py` checks that the loss with prefix weight 0 and no prior is the terminal survival likelihood, and that with a prior it matches the per-prefix formula computed step by step. The shared code is tested in `src/utils/tests/test_outcome_core.py` (metrics against slow definitions, the survival likelihood against the product formula, task batches, training regimes, standardisation on training steps only).
