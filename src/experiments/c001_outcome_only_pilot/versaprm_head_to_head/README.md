# versaprm_head_to_head

**Campaign:** `docs/campaigns/2026-12-03-C001_outcome_only_pilot/` (node D001)

## What it does

Compares, on VersaPRM, the heuristics, a success-only anomaly baseline, a prefix value Transformer read out as value drops, a bidirectional survival model, and an upper bound trained on step labels; then repeats the two outcome-only models over four (tasks, rollouts) regimes.

## Setup

Named in `scripts/experiments/c001_outcome_only_pilot/versaprm_head_to_head/config.yaml`:

- dataset `versaprm_rollouts_1000x8_v1`: 1,000 training tasks × 8 rollouts, 250 validation and 250 test tasks
- model `qwen3_8b_frozen_v1`: frozen Qwen3-8B, mean-pooled step embeddings
- metric `first_error_step_v1`: Step@1, within one step, per-trace AUROC, signed offset; all and early failed traces

## Stages

1. **train** (GPU, or CPU for the smoke run): `run.py` trains every setting on three seeds and writes one result file. Run it inside a Slurm allocation with one GPU.

```bash
SMOKE=1 bash scripts/experiments/c001_outcome_only_pilot/versaprm_head_to_head/script.sh   # rehearsal into smoke/
bash scripts/experiments/c001_outcome_only_pilot/versaprm_head_to_head/script.sh           # real run
```

Outputs go to `assets/experiments/c001_outcome_only_pilot/versaprm_head_to_head/`: `versaprm_L27.json` and `versaprm_L18.json`. Results and their meaning are in the campaign worklog `worklogs/versaprm_head_to_head.md`.

The result files in the output folder are those of the pilot run of 2026-12-03 and carry `.done` markers, so the script skips them. A real rerun means removing the markers, which needs [RESEARCHER]'s word.

## Tests

The shared code is tested in `src/utils/tests/test_outcome_core.py` (metrics against slow definitions, the survival likelihood against the product formula, task batches, training regimes, standardisation on training steps only).
