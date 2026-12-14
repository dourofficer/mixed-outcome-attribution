# `locked_test`

**Campaign:** `docs/campaigns/2026-12-03-C002_single_survival_scorer/` (node D002)

## What it does

Evaluates the locked representation-based recipe selected by `label_free_selection` (`all_methods` pool, `gated_min_edge_excess` rule, zero step labels) once on the test splits of both VersaPRM (942 failed traces) and PRM800K (2,013 failed traces) over ten seeds. Three models are trained on `train_mc` and early-stopped on `val` outcomes only, then scored once on `test`: `factv2_g0.2_bal` (the PRM800K label-free pick and the single-setting pick), `c001_value_reldrop` (the VersaPRM label-free pick and C001 value-probe reference), and `c001_terminal_survival` (the C001 terminal-survival reference).

## Setup

Named in `scripts/experiments/c002_single_survival_scorer/locked_test/config.yaml`: datasets `versaprm_rollouts_1000x8_v1` and `prm800k_auto_outcome_1500x8_v1`, model `qwen3_8b_frozen_v1`, metric `first_error_step_v1` (test splits). Reads `assets/experiments/c002_single_survival_scorer/label_free_selection/label_free_selection.json` to resolve the locked picks mechanically.

## Stages

1. **test** (1 A6000, ~5 min for 60 runs): `run.py` trains each `(dataset, model, seed)` on `train_mc` + `val` outcomes, scores once on `test`, and writes `locked_test.json`.

```bash
SMOKE=1 bash scripts/experiments/c002_single_survival_scorer/locked_test/script.sh   # rehearsal into smoke/
bash scripts/experiments/c002_single_survival_scorer/locked_test/script.sh           # real run (1 GPU)
```

Outputs go to `assets/experiments/c002_single_survival_scorer/locked_test/`. Results and their meaning go to the campaign worklog `worklogs/locked_test.md`.

## Tests

```bash
uv run pytest src/experiments/c002_single_survival_scorer/locked_test/tests -q
```

They check that training and early stopping never read test outcomes or test step labels, that `resolve_locked_picks` matches `label_free_selection.json` and rejects unknown settings, and that `summarise` aggregates seeds accurately.
