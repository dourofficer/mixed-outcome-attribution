# ps_fixes

**Campaign:** `docs/campaigns/2026-12-03-C002_single_survival_scorer/` (node D002)

## What it does

Retrains the prefix-supervised survival model of C001 (per-step MLP, prompt prior) at six prefix weights (0, 0.02, 0.05, 0.1, 0.2, 0.5) and three forms of the within-task pair loss (off; on the mean prefix survival, as in C001; on the terminal survival), ten seeds each, on both datasets. Every model is scored on the validation split only: step-label metrics of both readouts, and diagnostics that need outcomes alone.

## Setup

Named in `scripts/experiments/c002_single_survival_scorer/ps_fixes/config.yaml`:

- dataset `versaprm_rollouts_1000x8_v1` and `prm800k_auto_outcome_1500x8_v1`, through the layer-27 embeddings of C001 (`assets/experiments/c001_outcome_only_pilot/step_embeddings/`)
- model `qwen3_8b_frozen_v1`
- metric `first_error_step_val_v1`: the definitions of `first_error_step_v1` on failed validation traces

## Stages

1. **train** (one GPU; the smoke run also works on CPU): `run.py` trains 2 × 6 × 3 × 10 = 360 models and writes one file per model, then the summary.

```bash
SMOKE=1 bash scripts/experiments/c002_single_survival_scorer/ps_fixes/script.sh   # rehearsal into smoke/
bash scripts/experiments/c002_single_survival_scorer/ps_fixes/script.sh           # real run
```

Outputs go to `assets/experiments/c002_single_survival_scorer/ps_fixes/`: `runs/<dataset>/<setting>/seed<k>.json` and `ps_fixes_val.json`. A setting is named `g<prefix weight>_pair-<none|mean_prefix|terminal>`; `g0.5_pair-mean_prefix` is the C001 model. Results and their meaning go to the campaign worklog `worklogs/ps_fixes.md`.

## Tests

```bash
uv run pytest src/utils/tests/test_prefix_survival.py -q
```

The model, loss, pair statistic, readouts and diagnostics live in `src/utils/prefix_survival.py`, because later experiments of the campaign use them too. Its tests check both losses against a step-by-step formula, the terminal term against the survival likelihood of C001, independence from padding, the step weights of the two pair statistics, that the first-error posterior is a distribution, causality of the model, and the diagnostics on a hand case.
