# Worklog: versaprm_head_to_head

## 2026-12-03: baselines, value drop and survival on VersaPRM, layers 27 and 18

**Status:** done

### Run card

```
Run:      baselines, the prefix value model and the full-trajectory survival model on VersaPRM, plus a first rollouts-per-task ablation
Command:  bash scripts/experiments/c001_outcome_only_pilot/versaprm_head_to_head/script.sh
Needs:    1 card, about 10 min (279 s and 282 s per layer in the pilot)
Writes:   assets/experiments/c001_outcome_only_pilot/versaprm_head_to_head/{versaprm_L27,versaprm_L18}.json
Smoke:    passed, 64 traces, 4 s, CPU
Resume:   no, because the whole run takes minutes
Decides:  None
```

Not approved through a run card: the run happened on 2026-12-03 in `~/scratch/mixed_outcomes_tmp/`, before this repo and this campaign existed. The card describes the run as it would be launched from here.

### What was run

```bash
bash ~/scratch/mixed_outcomes_tmp/run_full.sh    # run_experiments.py on versaprm_L27.npz, then on versaprm_L18.npz; seeds 0 1 2, at most 35 epochs
```

Setup: `versaprm_rollouts_1000x8_v1`, `qwen3_8b_frozen_v1`, `first_error_step_v1`. Trained on 1,000 tasks with 8 rollouts each; evaluated on 942 failed test traces, 670 of them with the first error before the last step.

### Result

Layer 27, mean of three seeds. "Early" is the 670 traces whose first error is before the last step.

| Method | Step@1, all | Step@1, early | AUROC, all | Offset |
| ------ | ----------- | ------------- | ---------- | ------ |
| random | 0.181 | 0.165 | 0.500 | −0.91 |
| always the last step | 0.289 | 0.000 | 0.667 | +2.37 |
| position prior | 0.224 | 0.118 | 0.579 | +2.07 |
| longest step | 0.168 | 0.236 | 0.449 | −1.56 |
| success-only anomaly (cosine) | 0.244 | 0.196 | 0.540 | +0.33 |
| prefix value Transformer, largest drop | 0.297 | 0.255 | 0.640 | −0.67 |
| same, tasks weighted by outcome variance | 0.278 | 0.256 | 0.612 | −0.93 |
| survival, bidirectional Transformer, hazard readout | 0.291 | 0.017 | 0.697 | +2.27 |
| same, first-error posterior readout | 0.305 | 0.065 | 0.687 | +1.77 |
| trained on step labels (upper bound) | 0.519 | 0.462 | 0.830 | +0.28 |

Sparsity and margin weights on the survival model change little (early Step@1 between 0.010 and 0.077 over the five settings). At layer 18 the value Transformer is weaker (0.220 all, 0.229 early) and the survival model's hazard readout is 0.345 all, 0.125 early.

This run also holds a rollouts-per-task ablation with the Transformer models (layer 27, value model, largest drop): 4,000 tasks × 1 rollout 0.289 all / 0.262 early; 1,000 × 4 0.246 / 0.234; 500 × 8 0.237 / 0.223; 1,000 × 1 0.311 / 0.208.

Files: `assets/experiments/c001_outcome_only_pilot/versaprm_head_to_head/versaprm_L27.json`, `versaprm_L18.json` (`exp1` and `exp2`).

### Insight

- The embeddings hold the signal: training on step labels reaches 0.462 on early errors against 0.165 for random.
- The value Transformer beats every heuristic on early errors (0.255 against 0.236 for the longest step), but on all failed traces it is 0.8 points above "always the last step".
- The survival model matches the value model at predicting the outcome (validation AUROC 0.820 against 0.816) and still puts its blame on the last step: its offset equals that of "always the last step" and its early Step@1 is near zero.
- In this run's ablation, more tasks beat more rollouts at 4,000 traces (0.289 against 0.246 on all traces), the opposite of what `rollouts_vs_breadth` later finds with the per-step value probe. The comparison here is not clean: the regimes with several rollouts were also trained with variance weighting and the margin loss, the single-rollout regimes without. The report quotes only the later experiment.

### Rules out

- The bidirectional survival model as it stands, on VersaPRM at layer 27, for early errors.
- Sparsity and within-task margin weights as a fix for its last-step blame.
- Weighting tasks by outcome variance as an improvement of the value Transformer.

It does **not** rule out the survival likelihood itself: `last_step_collapse` and `prm800k_human_labels` test it with other scorers and another dataset.

### For the campaign's question

Outcome-only training gives real localisation on early errors, about halfway between random and the step-label upper bound (0.255 against 0.165 and 0.462). On all failed traces the margin over the last-step heuristic is too small to count. Whether several rollouts per task help is not answered here.

### Port to this repo

`run.py` is the main routine of the pilot's `run_experiments.py`; the methods moved to `src/utils/outcome_core.py`. On the 64-trace smoke embedding (CPU, seed 0, 4 epochs) the port and the pilot script give equal result files for all 18 methods.
