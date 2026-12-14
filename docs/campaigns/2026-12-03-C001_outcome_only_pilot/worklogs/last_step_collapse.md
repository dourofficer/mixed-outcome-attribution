# Worklog: last_step_collapse

## 2026-12-03: the survival likelihood with less context per step, VersaPRM layers 27 and 18

**Status:** done

### Run card

```
Run:      the same survival likelihood with a causal Transformer and two per-step MLPs, and a per-step value probe with three readouts
Command:  bash scripts/experiments/c001_outcome_only_pilot/last_step_collapse/script.sh
Needs:    1 card, a few minutes
Writes:   assets/experiments/c001_outcome_only_pilot/last_step_collapse/diag_m3_sink.json
Smoke:    passed, 64 traces, 3 s, CPU
Resume:   no, because the whole run takes minutes
Decides:  None
```

Not approved through a run card: the run happened on 2026-12-03 in `~/scratch/mixed_outcomes_tmp/`, before this repo and this campaign existed. The card describes the run as it would be launched from here.

### What was run

```bash
python ~/scratch/mixed_outcomes_tmp/diag_m3_sink.py    # versaprm_L27.npz and versaprm_L18.npz, seeds 0 1 2, at most 35 epochs
```

Setup as in `versaprm_head_to_head`. Trained on 1,000 tasks × 8 rollouts.

### Result

Mean of three seeds; survival readout unless noted.

| Hazard scorer | Layer | Step@1, all | Step@1, early | AUROC, early | Offset |
| ------------- | ----- | ----------- | ------------- | ------------ | ------ |
| bidirectional Transformer (from `versaprm_head_to_head`) | 27 | 0.305 | 0.065 | 0.584 | +1.77 |
| causal Transformer | 27 | 0.301 | 0.065 | 0.580 | +1.68 |
| per-step MLP on the state and its change | 27 | 0.333 | 0.156 | 0.606 | +0.84 |
| per-step MLP on the change alone | 27 | 0.304 | 0.185 | 0.567 | +0.07 |
| per-step MLP, hazard readout | 18 | 0.286 | 0.274 | 0.633 | −0.64 |

Per-step value probe (an MLP on each causal state), layer 27:

| Readout | Step@1, all | Step@1, early | AUROC, early | Offset |
| ------- | ----------- | ------------- | ------------ | ------ |
| largest drop | 0.321 | 0.273 | 0.649 | −0.62 |
| drop in log-odds | 0.332 | 0.288 | 0.652 | −0.46 |
| drop relative to the value before | 0.342 | 0.293 | 0.653 | −0.20 |

File: `assets/experiments/c001_outcome_only_pilot/last_step_collapse/diag_m3_sink.json`.

### Insight

- A causal Transformer collapses onto the last step exactly as the bidirectional one does (0.065 early Step@1 in both). Seeing later steps is therefore not what causes it.
- Taking attention away helps (0.156), taking the state away and keeping only its change helps more on offset (+0.07) but lowers the ranking quality, and reading a shallower layer helps most (0.274 at layer 18). This fits the reading that at layer 27 the state of the last step carries the final answer, and the likelihood is cheapest to satisfy by putting the hazard there.
- The per-step value probe is better than the value Transformer of `versaprm_head_to_head` (0.342 against 0.297 on all traces) and is the best outcome-only scorer on VersaPRM early errors (0.293).
- The seeds disagree a good deal: the early Step@1 of the per-step MLP hazard has a standard deviation of 0.091 at layer 27.

### Rules out

- Bidirectional attention as the cause of the last-step blame.

It does **not** rule out the final-answer reading; nothing here tests it directly (for instance by masking the last step).

### For the campaign's question

On VersaPRM the value-drop readout of a per-step probe is the scorer to beat, and the survival model needs a change of input or layer before it is usable on short traces that often fail at the last step.

### Port to this repo

`train_m3_variant` moved to `src/utils/step_mlp_scorers.py`; the value probe of this experiment stays in its `run.py`. Both give results equal to the pilot's functions on the smoke embedding (CPU, seed 0, 3 epochs).
