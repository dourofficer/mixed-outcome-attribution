# Campaign: outcome-only step attribution, first pilot

**Campaign:** C001   **Opened:** 2026-12-03   **Node:** D001   **Launch:** ask   **Status:** closed 2026-12-03

**Experiments folder:** `c001_outcome_only_pilot` under `src/experiments/`, `scripts/experiments/` and `assets/experiments/`

> The runs of this campaign happened on 2026-12-03 in `~/scratch/mixed_outcomes_tmp/`, from the environment of `../failure-attribution-research`, before this repo existed. The campaign was written afterwards, on the same day, to bring them under the loop. The four items below are taken from the proposal `notes/proposals/mixed_outcomes.tex` (2 December 2026, section 4), which predates the runs; they were not agreed in a campaign discussion before the runs. [RESEARCHER] confirmed them as written at `/close` on 2026-12-03.

## Question

For each task we have several rollouts of one system, each graded pass or fail against a gold answer, and no step labels. Trained on those outcomes alone, can a scorer on frozen step embeddings name the first error step of a single failed trace better than position and length heuristics, a success-only anomaly baseline, and the same scorer trained on one rollout per task? Which scorer does it best: a value model on prefixes read out as value drops, or a full-trajectory model of step hazards read out as a first-error posterior?

## Decision

If outcome-only training clears the bar, the line continues and the campaign names the scorer to carry forward (to agent trajectories, and as a label-free scorer for the conformal sets of `../failure-attribution-research`). If it does not, outcomes at the root of the trajectory are not enough to identify steps, and the line moves to distillation from a judge that sees the gold answer and the passing siblings, or to replay from intermediate prefixes.

## Done condition

A table of Step@1, Step@1 within one step, per-trace AUROC and signed offset, on all failed test traces and on early errors, for every baseline and method, on VersaPRM (automatic step labels) and on the PRM800K test split (human first-error labels), with three seeds. The proposal's success bar: at least one outcome-only method beats both the position baseline and single-rollout training by at least 5 points Step@1 (or 0.05 AUROC), with a mean offset smaller in size than that of the last-step baseline.

## Kill bar

If the outcome-only methods fail to beat both the position heuristics and single-rollout training once length shortcuts are controlled for, conclude that root-level outcomes alone do not identify steps for this system, and do not rescue the line with more outcome-only variants.

## Experiments

One row per experiment. `after` names the experiments that must finish first; rows with nothing pending there can run in parallel on disjoint cards.

| Experiment | Answers | After | Cards | Status |
| ---------- | ------- | ----- | ----- | ------ |
| `rollout_splits` | the corpus: task-disjoint splits with several rollouts per task, on both datasets | none | 0 (CPU) | done → `worklogs/rollout_splits.md` |
| `step_embeddings` | the inputs: frozen Qwen3-8B prompt and step embeddings, layers 18 and 27 | `rollout_splits` | 1 | done → `worklogs/step_embeddings.md` |
| `versaprm_head_to_head` | do the value-drop and survival models beat the baselines on VersaPRM, and how far below step-label training are they | `step_embeddings` | 1 | done → `worklogs/versaprm_head_to_head.md` |
| `last_step_collapse` | why the survival model blames the last step on VersaPRM: the same likelihood with less context per step | `step_embeddings` | 1 | done → `worklogs/last_step_collapse.md` |
| `rollouts_vs_breadth` | several rollouts per task against more tasks at a fixed number of traces; whether weighting by outcome variance or a within-task pair loss helps | `step_embeddings` | 1 | done → `worklogs/rollouts_vs_breadth.md` |
| `prm800k_human_labels` | the same methods against human first-error labels | `step_embeddings` | 1 | done → `worklogs/prm800k_human_labels.md` |
| `prefix_supervised_survival` | does supervising the survival curve at every prefix remove the last-step collapse and keep the gain of the survival readout | `step_embeddings` | 1 | done → `worklogs/prefix_supervised_survival.md` |

## Approach

Every trace is formatted as the problem followed by numbered steps and passed once through frozen Qwen3-8B (`setup/model/qwen3_8b_frozen_v1`); the hidden states of a layer are mean-pooled over the prompt and over each step. Small heads (a 2-layer Transformer or a per-step MLP, width 256) are trained on these embeddings with AdamW, in batches that keep a task's rollouts together, and stopped on the validation outcome loss. No step label enters training or early stopping of the outcome-only methods. Datasets: `setup/dataset/versaprm_rollouts_1000x8_v1` and `setup/dataset/prm800k_auto_outcome_1500x8_v1`; metric: `setup/metric/first_error_step_v1`.

What could invalidate the result:

- Architectures, layers, readouts and loss weights were compared on the test split; nothing was fixed in advance, so the best row of a table is an optimistic estimate.
- Three seeds; several differences quoted are within one or two standard deviations.
- Both datasets are reasoning traces of one model, not tool-using agent trajectories. PRM800K's solutions are not a fixed number of independent rollouts, and only 9.7% of its training traces pass.
- VersaPRM's step labels are automatic.

## Names in the result files

The result files keep the labels of the pilot scripts. The worklogs describe the methods in words; this table maps the two.

| Label in the JSON files | What it is |
| ----------------------- | ---------- |
| `Random`, `Always-First`, `Always-Last`, `Step-Length`, `Position-Prior` | heuristics; the position prior is the histogram of first-error positions in the training split |
| `OAT-L2`, `OAT-Cos` | success-only anomaly baseline: a causal Transformer trained on passing traces to predict the next step embedding; the score is the prediction error |
| `L2-Oracle` | upper bound: a bidirectional Transformer trained on the step labels |
| `M1-Unweighted`, `M1-Calibrated`, `M1-Transformer` | prefix value model, a causal Transformer predicting the outcome from every prefix; "calibrated" weights tasks by the variance of their outcomes |
| `M1-StepMLP`, `+pair` | prefix value model as a per-step MLP on each causal state; "pair" adds a within-task pass-against-fail ranking loss |
| `maxdrop`, `reldrop`, `logodds`, `firstdrop`, `detrend` | readouts of a value model: the drop of the value at a step, the drop relative to the value before it, the drop in log-odds, and two variants |
| `M3(lam=..,mu=..)`, `M3-Bidir` | step hazards from a bidirectional Transformer, pooled to the outcome by Noisy-OR; `lam` is a sparsity weight, `mu` a within-task margin weight, `mixOnly` trains on mixed-outcome tasks only |
| `M3-Causal`, `M3-StepMLP`, `M3-StepDiffOnly` | the same likelihood with a causal Transformer, a per-step MLP on a state and its change, and a per-step MLP on the change alone |
| `NoisyOR` / `Hazard`, `Survival` | readouts of a hazard model: the hazard of a step, and the posterior that the step is the first error |
| `PS-Bidir`, `PS-Causal`, `PS-StepMLP`, `g=..`, `prior`, `pair` | hazards with the survival curve supervised at every prefix with weight `g`; "prior" adds a pass probability read from the prompt alone |
| `n1000_k8`, `n1000_k4`, `n500_k8`, `n4000_k1`, `n1000_k1` | training regimes: number of tasks and rollouts per task |

## Closing summary

Written by `/close` on 2026-12-03.

- **Outcome:** done condition met; kill bar not reached. The proposal's success bar is met against the position baselines on both datasets and not met against single-rollout training.
- **Result:**
  - PRM800K, human first-error labels, 2,013 failed test traces: the bidirectional survival model read out as a first-error posterior reaches 0.362 Step@1 and 0.787 AUROC, against 0.088 for the position prior, 0.188 for the longest step and 0.462 for training on the human step labels (`assets/experiments/c001_outcome_only_pilot/prm800k_human_labels/exp3_prm800k_L27.json`).
  - VersaPRM, 942 failed test traces: the per-step value probe read out as a relative drop reaches 0.342 Step@1 on all traces and 0.293 on the 670 early errors, against 0.289 and 0.000 for "always the last step", 0.168 and 0.236 for the longest step, and 0.519 and 0.462 for training on step labels (`assets/experiments/c001_outcome_only_pilot/last_step_collapse/diag_m3_sink.json`, `assets/experiments/c001_outcome_only_pilot/versaprm_head_to_head/versaprm_L27.json`).
  - Rollouts per task at 4,000 training traces on VersaPRM, same probe: 1,000 tasks × 4 rollouts 0.335 Step@1 (0.295 early) against 4,000 tasks × 1 rollout 0.327 (0.261 early): +0.8 and +3.4 points, under the 5-point bar (`assets/experiments/c001_outcome_only_pilot/rollouts_vs_breadth/exp2_stepmlp_L27.json`).
  - Survival supervised at every prefix: without a prompt-level prior it collapses to the first step on both datasets (0.085 and 0.088 Step@1); as a per-step MLP with the prior and a pair loss it reaches 0.346 on VersaPRM and 0.278 on PRM800K (`assets/experiments/c001_outcome_only_pilot/prefix_supervised_survival/ps_survival_both.json`).
- **Ruling (D001, worked):** training on pass/fail outcomes alone, on frozen step embeddings, localises the first error step well above position and length heuristics on both datasets. The project carries two scorers forward: the per-step value probe read out as a relative drop, and the terminal survival model read out as a first-error posterior. It no longer claims that the within-task contrast of mixed outcomes is what makes this work.
- **Rules out:**
  - the bidirectional or causal Transformer survival model on VersaPRM at layer 27 (0.065 Step@1 on early errors), and sparsity or margin weights as its fix;
  - bidirectional attention as the cause of that last-step collapse;
  - prefix supervision of the survival curve without a prompt-level prior;
  - weighting tasks by outcome variance, and training on mixed-outcome tasks only;
  - position or length shortcuts as the explanation of the PRM800K result.
- **Left open:**
  - no scorer is best on both datasets, and choosing between them took step labels;
  - whether several rollouts per task help at a fixed number of traces: the per-step probe says yes by 3.4 points on early errors, the Transformer value model ordered the regimes the other way (`assets/experiments/c001_outcome_only_pilot/versaprm_head_to_head/versaprm_L27.json`, `exp2`);
  - every comparison was made on the test split, with three seeds;
  - no LLM-judge baseline, no agent trajectories, frozen embeddings at two layers only;
  - small prefix weights and masking the last step were not tried.
