# Worklog: `judge_baseline`

## 2026-12-04, run 1

```
Run:      zero-shot Qwen3-8B judge on the failed test traces of both datasets (942 and 2,013), direct and reasoning modes
Command:  sbatch -p RTXA6Kq --gres=gpu:1 -c 4 --mem=48G -J c002_judge --wrap "bash scripts/experiments/c002_single_survival_scorer/judge_baseline/script.sh"
Needs:    1 card, ~18 hours (direct ~3, reasoning ~15 at a 4,096-token budget; scaled from the smoke's 70-90 ms per generated token)
Writes:   assets/experiments/c002_single_survival_scorer/judge_baseline/ (<dataset>/<mode>.jsonl, judge_baseline.json)
Smoke:    passed, 6 traces per dataset, both modes, 3.5 minutes, 1 A6000
Resume:   yes, skips traces that already have a row
Decides:  None; the reference row of the final table
```

Launched on [RESEARCHER]'s "go" as Slurm job 1132388 on node08, with the thinking budget of the reasoning mode at 4,096 tokens ([RESEARCHER]'s word); log in `assets/experiments/c002_single_survival_scorer/judge_baseline/slurm-1132388.out`.

**Ended** 2026-12-05 07:33, Slurm state COMPLETED after 30 h 44 min (the card estimated 18 h; PRM800K reasoning ran at about 32 s per trace). `.judge.done`, `.score.done` and `.done` are present; the four row files hold 942, 942, 2,013 and 2,013 rows, one per failed test trace with a step label.

**What was run.** Qwen3-8B (`setup/model/qwen3_8b_judge_v1`), zero-shot, reads the problem and the numbered steps, is told that the solution contains at least one error, and is asked for the earliest incorrect step. Direct mode: thinking off, every step number scored by its log-probability as the answer. Reasoning mode: thinking on with sampling (one seed), up to 4,096 thinking tokens, then the thinking is closed and every step number is scored the same way. Failed test traces of both datasets; no training, no outcome labels, no step labels.

**Result** (`assets/experiments/c002_single_survival_scorer/judge_baseline/judge_baseline.json`; test split, one run).

| Dataset | Mode | Step@1, all | Step@1, early | Step@1 within one step, all | Mean offset, all | Thinking closed within budget | Mean thinking tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VersaPRM (942; 670 early) | direct | 0.254 | 0.354 | 0.516 | −2.01 | | |
| VersaPRM | reasoning | 0.359 | 0.436 | 0.551 | −1.83 | 76.2% | 2,514 |
| PRM800K (2,013; 1,957 early) | direct | 0.320 | 0.325 | 0.500 | +1.06 | | |
| PRM800K | reasoning | 0.592 | 0.599 | 0.720 | +0.02 | 55.7% | 3,231 |

For comparison, the test numbers of C001 that set this campaign's bars: outcome-only scorers 0.293 on VersaPRM early errors (value probe, relative drop) and 0.362 on PRM800K (bidirectional terminal survival); the probe trained with step labels reached 0.462 on PRM800K.

**Insight.**

- The judge with reasoning is above every outcome-only scorer of C001 on both datasets, by 14 points on VersaPRM early errors (0.436 against 0.293) and 23 points on PRM800K (0.592 against 0.362). On PRM800K it is also above the probe trained with step labels (0.462).
- Without reasoning the judge is mixed: above the C001 scorers on VersaPRM early errors (0.354 against 0.293) and below on PRM800K (0.320 against 0.362).
- On VersaPRM the judge names a step about two steps before the labelled first error on average (offset −2.01 and −1.83), so its Step@1 over all traces (0.254, 0.359) is lower than on early errors: it rarely blames the last step, where many labelled first errors sit. The outcome-only scorers err the other way (they blame the last step).
- The thinking budget cut off 24% of VersaPRM traces and 44% of PRM800K traces; those were scored from unfinished thinking, so the reasoning numbers are a lower bound for a larger budget.
- The costs differ by orders of magnitude: the reasoning mode took about 32 s per PRM800K trace on one A6000, the scorers a forward pass of a small MLP on cached embeddings.

**Limits.** One sampling seed for the reasoning mode, so no spread is known. The judge is told that the trace contains an error; the scorers are also evaluated on failed traces only, but they are never told so in training. PRM800K solutions are public and may be in the training data of Qwen3-8B; this cannot be checked here.

**What it rules out.** That the outcome-only scorers of this project are competitive with reading the trace: a zero-shot judge of the same model, with reasoning, is far above the campaign's bars (0.29 and 0.34) on both datasets.

**For the campaign's question.** The reference row of the final table is now fixed. Even a scorer that met both bars would sit below the reasoning judge on both datasets; what the outcome-only scorer could still claim is cost (no generation at test time) and that it needs no instruction that an error exists.
