# factorised_survival

**Campaign:** `docs/campaigns/2026-12-03-C002_single_survival_scorer/` (node D002)

## What it does

Trains the factorised survival and progress model: the value of a prefix is `V_t = S_t * R_t`, where `S_t` is the probability that no error has happened up to step `t` and `R_t` is the probability that the rest of the solution succeeds, which can only rise along the trace and is 1 at the last step. It runs at the six prefix weights of `ps_fixes` (0, 0.02, 0.05, 0.1, 0.2, 0.5), with the within-task pair loss off or on the terminal survival, ten seeds each, on both datasets. The two scorers carried forward from C001 (per-step value probe with the relative-drop readout; per-step terminal survival with the first-error posterior) are retrained beside it with the same seeds. Every model is scored on the validation split only.

## Setup

Named in `scripts/experiments/c002_single_survival_scorer/factorised_survival/config.yaml`:

- dataset `versaprm_rollouts_1000x8_v1` and `prm800k_auto_outcome_1500x8_v1`, through the layer-27 embeddings of C001 (`assets/experiments/c001_outcome_only_pilot/step_embeddings/`)
- model `qwen3_8b_frozen_v1`
- metric `first_error_step_val_v1`: the definitions of `first_error_step_v1` on failed validation traces

## Stages

1. **train** (one GPU; the smoke run also works on CPU): `run.py` trains 2 × (6 × 2 + 2) × 10 = 280 models and writes one file per model, then the summary.

```bash
SMOKE=1 bash scripts/experiments/c002_single_survival_scorer/factorised_survival/script.sh   # rehearsal into smoke/
bash scripts/experiments/c002_single_survival_scorer/factorised_survival/script.sh           # real run
```

Outputs go to `assets/experiments/c002_single_survival_scorer/factorised_survival/`: `runs/<dataset>/<setting>/seed<k>.json` and `factorised_survival_val.json`. A factorised setting is named `fact_g<prefix weight>_pair-<none|terminal>`; the references are `c001_value_reldrop` and `c001_terminal_survival`. Results and their meaning go to the campaign worklog `worklogs/factorised_survival.md`.

## Tests

```bash
uv run pytest src/utils/tests/test_prefix_survival.py -q
```

The model and loss live in `src/utils/prefix_survival.py`; its tests check the factorised loss against a step-by-step formula, that the terminal term ignores the progress and prompt heads, and that the value is a falling factor times a rising factor ending at 1. The C001 trainers are those of `src/utils/step_mlp_scorers.py`, given the labelled failed validation traces as their scoring set.
