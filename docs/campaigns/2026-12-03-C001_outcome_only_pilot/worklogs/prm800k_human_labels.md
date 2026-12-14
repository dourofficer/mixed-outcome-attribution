# Worklog: prm800k_human_labels

## 2026-12-03: outcome-only methods against human first-error labels, PRM800K layer 27

**Status:** done

### Run card

```
Run:      baselines, value-drop and survival models trained on automatic outcomes, scored against human first-error labels
Command:  bash scripts/experiments/c001_outcome_only_pilot/prm800k_human_labels/script.sh
Needs:    1 card, a few minutes
Writes:   assets/experiments/c001_outcome_only_pilot/prm800k_human_labels/exp3_prm800k_L27.json
Smoke:    passed, 64 VersaPRM traces (same code path), 4 s, CPU
Resume:   no, because the whole run takes minutes
Decides:  Step@1 of the best outcome-only method against the position prior (proposal: at least 5 points)
```

Not approved through a run card: the run happened on 2026-12-03 in `~/scratch/mixed_outcomes_tmp/`, before this repo and this campaign existed. The card describes the run as it would be launched from here.

### What was run

```bash
bash ~/scratch/mixed_outcomes_tmp/run_followup.sh    # extraction of prm800k_L27.npz, then run_exp3_prm800k.py; seeds 0 1 2, at most 35 epochs
```

Setup: `prm800k_auto_outcome_1500x8_v1`, `qwen3_8b_frozen_v1`, `first_error_step_v1`. Trained on 8,301 traces (804 pass); evaluated on 2,013 failed test traces with a human first-error label, 1,957 of them before the last step.

### Result

Mean ± standard deviation over three seeds, all 2,013 traces.

| Method | Step@1 | Within one step | AUROC | Offset |
| ------ | ------ | --------------- | ----- | ------ |
| random | 0.093 | 0.266 | 0.501 | +1.27 |
| position prior | 0.088 | 0.210 | 0.584 | −4.71 |
| longest step | 0.188 | 0.351 | 0.635 | −0.63 |
| success-only anomaly (cosine) | 0.106 ± 0.003 | 0.290 | 0.565 | +2.87 |
| per-step value probe, relative drop | 0.227 ± 0.016 | 0.403 | 0.665 | +0.95 |
| same, with within-task pair loss | 0.277 ± 0.009 | 0.449 | 0.705 | +1.10 |
| value Transformer, largest drop | 0.254 ± 0.005 | 0.437 | 0.690 | −2.31 |
| survival, per-step MLP, hazard readout | 0.238 ± 0.014 | 0.391 | 0.704 | +3.45 |
| survival, per-step MLP, first-error posterior | 0.342 ± 0.012 | 0.529 | 0.772 | −1.13 |
| survival, bidirectional Transformer, hazard readout | 0.248 ± 0.015 | 0.402 | 0.718 | +3.50 |
| survival, bidirectional Transformer, first-error posterior | 0.362 ± 0.009 | 0.548 | 0.787 | −1.41 |
| trained on human step labels (upper bound) | 0.462 ± 0.005 | 0.617 | 0.858 | +0.07 |

File: `assets/experiments/c001_outcome_only_pilot/prm800k_human_labels/exp3_prm800k_L27.json`.

### Insight

- The best outcome-only scorer reaches 0.362 Step@1 against 0.462 for training on the human labels, 0.188 for the longest step and 0.088 for the position prior.
- The readout matters as much as the model: on one and the same trained model, the first-error posterior adds 11.4 points over the raw hazard and moves the offset from +3.50 to −1.41.
- The per-step MLP cannot see the length of the trace or any other step, and still reaches 0.342. The result is not a length or position shortcut.
- The within-task pair loss adds 5 points to the value probe here, where only one training trace in ten passes; it did nothing on VersaPRM.
- The last-step collapse of VersaPRM does not show, but it could hardly: 2.8% of these failures are at the last step. The posterior readout leans early (offset −1.41) on a dataset whose errors are early (median relative position 0.27).

### Rules out

- That what outcome-only training learns is only where errors usually sit, or how long steps are.

It does **not** rule out that a prompted LLM judge does better, that the early lean of the posterior readout is part of the gain, or that the result depends on how PRM800K's failing solutions were collected.

### For the campaign's question

The strongest evidence for the line: human labels, a large margin over the position baselines (27 points against the 5 the proposal asks for), and 78% of the Step@1 that training on the human labels reaches (0.362 of 0.462). The scorer that wins here is the one that collapses on VersaPRM, and it was picked on this test split.

### Port to this repo

`run.py` is the main routine of the pilot's `run_exp3_prm800k.py`; every training function it calls gives results equal to the pilot's on the smoke embedding. The smoke run of this experiment uses the VersaPRM smoke embedding, since no PRM800K smoke file exists; the code path is the same.
