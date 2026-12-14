# judge_baseline

**Campaign:** `docs/campaigns/2026-12-03-C002_single_survival_scorer/` (node D002)

## What it does

Asks Qwen3-8B, zero-shot, for the first incorrect step of each failed test trace, given the problem and the numbered steps as text and told only that the solution contains an error. Two modes: `direct` scores every step number as the continuation of an answer that starts with "Step", with thinking off, which gives a score per step; `reasoning` lets the model think up to a token budget, closes its thinking, and scores the step numbers in the same way, so both modes give a score per step for every trace.

## Setup

Named in `scripts/experiments/c002_single_survival_scorer/judge_baseline/config.yaml`:

- dataset `versaprm_rollouts_1000x8_v1` and `prm800k_auto_outcome_1500x8_v1`: the text comes from their splits files; the traces judged are the failed test traces with a step label in the layer-27 embedding files of C001 (942 and 2,013), the same traces the scorers are evaluated on
- model `qwen3_8b_judge_v1`: the prompt, the two modes, the sampling settings and the parsing rule
- metric `first_error_step_v1`

## Stages

1. **judge** (one GPU): one row per trace in `<dataset>/<mode>.jsonl`; a trace with a row is skipped on rerun.
2. **score** (CPU): `judge_baseline.json`.

```bash
SMOKE=1 bash scripts/experiments/c002_single_survival_scorer/judge_baseline/script.sh   # rehearsal into smoke/, 6 traces per dataset, needs the GPU
bash scripts/experiments/c002_single_survival_scorer/judge_baseline/script.sh           # real run
```

Outputs go to `assets/experiments/c002_single_survival_scorer/judge_baseline/`. In `reasoning` mode the share of traces whose thinking closed inside the budget is reported. Results and their meaning go to the campaign worklog `worklogs/judge_baseline.md`.

This experiment reads the test splits. It is a baseline with nothing to select, so it does not break the campaign's rule that the scorers see the test splits once.

## Tests

```bash
uv run pytest src/experiments/c002_single_survival_scorer/judge_baseline/tests/ -q
```

`tests/test_judge.py` checks the candidate log-probabilities against a model with known next-token probabilities (chain rule, padding, chunking, the end of a number), the cut of generated thinking, and that the trace text equals the format of the embedding runs.
