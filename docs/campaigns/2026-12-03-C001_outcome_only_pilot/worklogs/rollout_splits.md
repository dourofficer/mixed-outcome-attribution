# Worklog: rollout_splits

## 2026-12-03: splits of VersaPRM and PRM800K

**Status:** done

### Run card

```
Run:      task-disjoint splits with several rollouts per task, for both datasets
Command:  bash scripts/experiments/c001_outcome_only_pilot/rollout_splits/script.sh
Needs:    no GPU, about 1 min CPU
Writes:   assets/experiments/c001_outcome_only_pilot/rollout_splits/{versaprm,prm800k}_splits.jsonl, {versaprm,prm800k}_summary.json
Smoke:    passed, 16 training tasks per dataset, 36 s, CPU
Resume:   yes, per dataset (a stage with its marker is skipped)
Decides:  None
```

Not approved through a run card: the run happened on 2026-12-03 in `~/scratch/mixed_outcomes_tmp/`, before this repo and this campaign existed. The card describes the run as it would be launched from here.

### What was run

```bash
python ~/scratch/mixed_outcomes_tmp/prepare_splits.py --src data/lrm_traces/normalized/versaprm/data.jsonl --out ~/scratch/mixed_outcomes_tmp/splits
python ~/scratch/mixed_outcomes_tmp/prepare_prm800k.py --src data/lrm_traces/normalized/prm800k/data.jsonl --out ~/scratch/mixed_outcomes_tmp/splits
```

The exact command lines of the pilot were not kept; these are the scripts' defaults, and they reproduce the pilot's files (see the port section). Setup: `versaprm_rollouts_1000x8_v1`, `prm800k_auto_outcome_1500x8_v1`. Seed 20261203.

### Result

VersaPRM (84,098 traces read, 79,175 kept by the length filters):

| Split | Tasks | Rollouts per task | Traces | Pass / fail | Mixed / all-pass / all-fail tasks | Failed with a step label (early) |
| ----- | ----- | ----------------- | ------ | ----------- | --------------------------------- | -------------------------------- |
| `train_mc` | 1,000 | 8 | 8,000 | 4,188 / 3,812 | 548 / 254 / 198 | not used |
| `train_k1_extra` | 3,000 | 1 | 3,000 | 1,505 / 1,495 | none | not used |
| `val` | 250 | 8 | 2,000 | 1,117 / 883 | 136 / 70 / 44 | not used |
| `test` | 250 | 8 | 2,000 | 1,006 / 994 | 139 / 58 / 53 | 942 (670) |

PRM800K: 1,500 training tasks with up to 8 solutions (8,301 traces, 804 pass, 760 mixed tasks), 300 validation tasks (1,637 traces, 182 pass, 161 mixed), and the official test split (2,595 traces, 2,013 failed with a human first-error label, 1,957 of them before the last step).

Files: `assets/experiments/c001_outcome_only_pilot/rollout_splits/versaprm_summary.json`, `prm800k_summary.json`; the two `*_splits.jsonl` are links to `~/scratch/mixed_outcomes_tmp/splits/`.

### Insight

- About half of the VersaPRM training tasks (548 of 1,000) have both passing and failing rollouts at 8 rollouts per task.
- PRM800K is far from balanced: 9.7% of its training traces pass (804 of 8,301). Its solutions were collected by the dataset's authors, not sampled by us at a fixed number per problem. My reading: its second collection phase favoured convincing wrong solutions, which would explain the ratio; I have not checked this against the paper.
- The automatic outcome on PRM800K (final answer matched to the gold answer) disagrees with the human error flag on 5.6% of the official training split after filtering (522 traces with a human-marked error and a matching answer, 3,429 with no marked error and a non-matching answer, of 70,704).
- The PRM800K test set is defined by the human flag, not by the automatic outcome: 117 of the 2,013 evaluated traces have a final answer that matches the gold answer.

### Rules out

- A task shared between training, validation and test: the split is by task, asserted in the script and tested in `tests/test_versaprm_split.py`.
- Human labels leaking into PRM800K training outcomes: the training outcome is the automatic answer match.

It does **not** rule out near-duplicate questions under different task ids.

### For the campaign's question

Supplies the corpus. The mixed-outcome setting is well populated on VersaPRM. On PRM800K it holds only loosely: the number of solutions per problem varies and passing traces are rare.

### Port to this repo

`versaprm.py` and `prm800k.py` are the pilot scripts with one output file renamed (`summary.json` → `versaprm_summary.json`). Run in full into a scratch folder on 2026-12-03, both reproduce the pilot's split files byte for byte (`cmp`). The files under `assets/experiments/c001_outcome_only_pilot/rollout_splits/` are still the pilot's own, linked.

## 2026-12-03 (later): files moved into the repo

The two `*_splits.jsonl` files were moved from `~/scratch/mixed_outcomes_tmp/` into `assets/experiments/c001_outcome_only_pilot/rollout_splits/` on [RESEARCHER]'s word, replacing the links described above. Sizes and row counts were checked after the move. They are the pilot's own files, not a rerun.
