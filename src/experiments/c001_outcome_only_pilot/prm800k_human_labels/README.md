# prm800k_human_labels

**Campaign:** `docs/campaigns/2026-12-03-C001_outcome_only_pilot/` (node D001)

## What it does

Trains the baselines, the value-drop models and the survival models on PRM800K with automatic outcomes, and scores them against the human first-error labels of the official test split.

## Setup

Named in `scripts/experiments/c001_outcome_only_pilot/prm800k_human_labels/config.yaml`:

- dataset `prm800k_auto_outcome_1500x8_v1`: 1,500 training tasks with up to 8 solutions and automatic outcomes; human first-error labels on the test split
- model `qwen3_8b_frozen_v1`: frozen Qwen3-8B, mean-pooled step embeddings
- metric `first_error_step_v1`: Step@1, within one step, per-trace AUROC, signed offset; all and early failed traces

## Stages

1. **train** (GPU, or CPU for the smoke run): `run.py` trains every setting on three seeds and writes one result file. Run it inside a Slurm allocation with one GPU.

```bash
SMOKE=1 bash scripts/experiments/c001_outcome_only_pilot/prm800k_human_labels/script.sh   # rehearsal into smoke/
bash scripts/experiments/c001_outcome_only_pilot/prm800k_human_labels/script.sh           # real run
```

Outputs go to `assets/experiments/c001_outcome_only_pilot/prm800k_human_labels/`: `exp3_prm800k_L27.json`. Results and their meaning are in the campaign worklog `worklogs/prm800k_human_labels.md`.

The result files in the output folder are those of the pilot run of 2026-12-03 and carry `.done` markers, so the script skips them. A real rerun means removing the markers, which needs [RESEARCHER]'s word.

## Tests

The shared code is tested in `src/utils/tests/test_outcome_core.py` (metrics against slow definitions, the survival likelihood against the product formula, task batches, training regimes, standardisation on training steps only).
