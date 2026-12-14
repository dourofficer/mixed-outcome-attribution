# Worklog: prefix_supervised_survival

## 2026-12-03: survival supervised at every prefix, VersaPRM and PRM800K, layer 27

**Status:** done

### Run card

```
Run:      hazard models whose survival curve is supervised at every prefix, with and without a prompt-level prior, on both datasets
Command:  bash scripts/experiments/c001_outcome_only_pilot/prefix_supervised_survival/script.sh
Needs:    1 card, several minutes
Writes:   assets/experiments/c001_outcome_only_pilot/prefix_supervised_survival/ps_survival_both.json
Smoke:    passed, 64 traces, 4 s, CPU
Resume:   no, because the whole run takes minutes
Decides:  None
```

Not approved through a run card: the run happened on 2026-12-03 in `~/scratch/mixed_outcomes_tmp/`, before this repo and this campaign existed. The card describes the run as it would be launched from here.

### What was run

```bash
python ~/scratch/mixed_outcomes_tmp/test_ps_survival.py    # versaprm_L27.npz and prm800k_L27.npz, ten settings, seeds 0 1 2, at most 35 epochs
```

Setup: both dataset setups, `qwen3_8b_frozen_v1`, `first_error_step_v1`. The loss mixes the terminal survival likelihood with its mean over all prefixes, with weight 0.5 or 1.0 on the prefixes.

### Result

Mean of three seeds; prefix weight 0.5.

| Scorer | Readout | VersaPRM Step@1, all | VersaPRM Step@1, early | VersaPRM offset | PRM800K Step@1 | PRM800K AUROC | PRM800K offset |
| ------ | ------- | -------------------- | ---------------------- | --------------- | -------------- | ------------- | -------------- |
| bidirectional Transformer, no prior | posterior | 0.085 | 0.116 | −4.22 | 0.088 | 0.582 | −4.86 |
| causal Transformer, no prior | posterior | 0.138 | 0.142 | −3.67 | 0.099 | 0.693 | −4.78 |
| per-step MLP, no prior | posterior | 0.108 | 0.113 | −3.88 | 0.112 | 0.697 | −4.64 |
| causal Transformer, prompt prior | hazard | 0.245 | 0.167 | −1.48 | 0.274 | 0.727 | +0.53 |
| per-step MLP, prompt prior | hazard | 0.332 | 0.211 | +0.35 | 0.271 | 0.716 | +0.99 |
| per-step MLP, prompt prior, pair loss | hazard | 0.346 | 0.244 | +0.23 | 0.278 | 0.728 | +0.81 |
| per-step MLP, prompt prior, pair loss | posterior | 0.344 | 0.254 | −0.29 | 0.249 | 0.735 | −2.85 |
| for reference: per-step value probe, relative drop | | 0.342 | 0.293 | −0.20 | 0.227 | 0.665 | +0.95 |
| for reference: terminal survival, bidirectional | posterior | 0.305 | 0.065 | +1.77 | 0.362 | 0.787 | −1.41 |

File: `assets/experiments/c001_outcome_only_pilot/prefix_supervised_survival/ps_survival_both.json` (all ten settings, both readouts).

### Insight

- With prefix supervision and no prior, every scorer puts its blame on the first step, on both datasets: the offsets equal those of "always the first step" (−4.23 on VersaPRM, −4.86 on PRM800K). The first step has to carry the drop from certainty to the task's base pass rate.
- A pass probability read from the prompt takes that drop away, and both collapses with it: the per-step MLP with the prior sits near zero offset on VersaPRM.
- With prior and pair loss it has the best VersaPRM Step@1 on all traces (0.346) and the best AUROC, but on early errors (0.244 to 0.254) it stays under the plain value probe (0.293).
- On PRM800K it equals the value probe with pair loss on Step@1 (0.278 against 0.277), beats it on AUROC (0.735 against 0.705), and stays 8 points under the terminal bidirectional survival model (0.362).

### Rules out

- Prefix supervision of a survival curve without a prompt-level prior, with any of the three scorers.
- Prefix supervision with a bidirectional scorer at weights 0.5 and 1.0.

It does **not** rule out small prefix weights: only 0.5 and 1.0 were run.

### For the campaign's question

No scorer is best on both datasets. The one that is safe on both (per-step MLP, prompt prior) gives up 8 points on PRM800K; the one that wins PRM800K is unusable on VersaPRM's early errors. Choosing between them takes step labels, which is the open problem this campaign leaves.

### Port to this repo

The model, the loss and `run_ps_survival` stay in this experiment's `run.py`; they give results equal to the pilot's on the smoke embedding for four settings covering the three scorers, the prior and the pair loss. `tests/test_loss.py` checks the loss against the terminal survival likelihood and against the per-prefix formula.
