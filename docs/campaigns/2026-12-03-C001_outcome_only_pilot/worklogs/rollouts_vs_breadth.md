# Worklog: rollouts_vs_breadth

## 2026-12-03: rollouts per task against task breadth, per-step value probe, VersaPRM layer 27

**Status:** done

### Run card

```
Run:      several rollouts per task against more tasks at 4,000 training traces, and two loss variants at 8,000
Command:  bash scripts/experiments/c001_outcome_only_pilot/rollouts_vs_breadth/script.sh
Needs:    1 card, a few minutes
Writes:   assets/experiments/c001_outcome_only_pilot/rollouts_vs_breadth/exp2_stepmlp_L27.json
Smoke:    passed, 64 traces, 3 s, CPU
Resume:   no, because the whole run takes minutes
Decides:  Step@1 of 1,000 tasks x 4 rollouts minus 4,000 tasks x 1 rollout, against the proposal's 5 points
```

Not approved through a run card: the run happened on 2026-12-03 in `~/scratch/mixed_outcomes_tmp/`, before this repo and this campaign existed. The card describes the run as it would be launched from here.

### What was run

```bash
python ~/scratch/mixed_outcomes_tmp/exp2_stepmlp.py    # versaprm_L27.npz, seeds 0 1 2, at most 35 epochs
```

Setup as in `versaprm_head_to_head`. The scorer is the per-step value probe read out as the relative drop. The subset of each regime is drawn with seed 100 + the run's seed.

### Result

Mean ± standard deviation over three seeds.

| Tasks × rollouts | Traces | Loss | Step@1, all | Step@1, early | AUROC, early |
| ---------------- | ------ | ---- | ----------- | ------------- | ------------ |
| 1,000 × 1 | 1,000 | plain | 0.308 ± 0.027 | 0.227 ± 0.026 | 0.601 |
| 4,000 × 1 | 4,000 | plain | 0.327 ± 0.009 | 0.261 ± 0.013 | 0.629 |
| 1,000 × 4 | 4,000 | plain | 0.335 ± 0.008 | 0.295 ± 0.021 | 0.651 |
| 500 × 8 | 4,000 | plain | 0.297 ± 0.024 | 0.272 ± 0.008 | 0.632 |
| 1,000 × 8 | 8,000 | plain | 0.342 ± 0.009 | 0.293 ± 0.022 | 0.653 |
| 1,000 × 8 | 8,000 | tasks weighted by outcome variance | 0.291 ± 0.012 | 0.251 ± 0.006 | 0.629 |
| 1,000 × 8 | 8,000 | plus within-task pair loss | 0.337 ± 0.011 | 0.267 ± 0.019 | 0.645 |
| 1,000 × 8 | 8,000 | both | 0.308 ± 0.009 | 0.265 ± 0.046 | 0.631 |

File: `assets/experiments/c001_outcome_only_pilot/rollouts_vs_breadth/exp2_stepmlp_L27.json`.

### Insight

- At 4,000 traces, 4 rollouts on 1,000 tasks against 1 rollout on 4,000 tasks: +0.8 points Step@1 on all failed traces (inside one standard deviation), +3.4 points on early errors, +0.022 early AUROC.
- Going to 8 rollouts on 500 tasks loses on all traces (0.297), so the gain is not monotone in rollouts.
- On the same 1,000 tasks, 1 to 8 rollouts gives +3.4 points on all traces and +6.6 on early errors, with eight times the traces.
- Weighting tasks by outcome variance, which removes the 452 tasks that always pass or always fail, costs 5 points. The within-task pair loss does not help here.

### Rules out

- Training on mixed-outcome tasks only, for this probe on VersaPRM.
- Variance weighting as a way to use the task pass rate.

It does **not** rule out a benefit of several rollouts per task. It also does not establish one: the comparison is one scorer, one dataset, three seeds, and the Transformer value model in `versaprm_head_to_head` ordered the same regimes the other way round.

### For the campaign's question

The proposal asks for at least 5 points Step@1 (or 0.05 AUROC) over single-rollout training. At a fixed number of traces the gain is 0.8 points on all failed traces and 3.4 on early errors: under the bar. What the data support is that outcome supervision works; that the within-task contrast is what makes it work is not shown.

### Port to this repo

`train_m1_stepmlp` moved to `src/utils/step_mlp_scorers.py`. On the smoke embedding it gives results equal to the pilot's function for all five regimes, with and without the two loss variants (CPU, seed 0, 3 epochs).
