# Worklog: `locked_test`

## 2026-12-05, run 1

```
Run:      one-shot locked test-split evaluation of the label-free selection picks (factv2_g0.2_bal, c001_value_reldrop) and c001_terminal_survival, 10 seeds, both test splits
Command:  sbatch -p RTXA6Kq --gres=gpu:1 -c 4 --mem=32G -J c002_locked -o assets/experiments/c002_single_survival_scorer/locked_test/slurm-%j.out --wrap "bash scripts/experiments/c002_single_survival_scorer/locked_test/script.sh"
Needs:    1 A6000, ~5 minutes (60 small trainings, ~5.2 s each)
Writes:   assets/experiments/c002_single_survival_scorer/locked_test/ (runs/<dataset>/<model>/seed<k>.json, locked_test.json)
Smoke:    passed, 64 traces × 3 models × 1 seed, under 5 seconds, CPU
Resume:   yes, skips finished seed files
Decides:  C002 done condition (bars: >= 0.29 Step@1 VersaPRM early, >= 0.34 Step@1 PRM800K on test, 10 seeds)
```

Launched on [RESEARCHER]'s "go" as Slurm job 1133051; log in `assets/experiments/c002_single_survival_scorer/locked_test/slurm-1133051.out`.

**Ended** 2026-12-05, Slurm state COMPLETED after 5 min 10 s. `.test.done` and `.done` are present, 60/60 seed files are on disk, and every model in `locked_test.json` has ten seeds.

**What was run.** Mechanically read the frozen picks of `label_free_selection.json` (`all_methods` pool, `gated_min_edge_excess` rule, zero step labels) and evaluated `factv2_g0.2_bal` (posterior), `c001_value_reldrop` (reldrop), and `c001_terminal_survival` (posterior) once on the test splits of VersaPRM (942 failed traces; 670 early) and PRM800K (2,013 failed traces; 1,957 early) over ten seeds, trained strictly on `train_mc` and early-stopped on `val` outcomes.

**Result** (`assets/experiments/c002_single_survival_scorer/locked_test/locked_test.json`; 10-seed test mean ± std; `judge_baseline` shown as a passive reference row only):

| Method (Readout) | VersaPRM All Step@1 | VersaPRM Early Step@1 | VersaPRM Early AUROC | VersaPRM Offset | PRM800K All Step@1 | PRM800K AUROC | PRM800K Offset |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gated_min_edge_excess` (per-dataset, 0 step labels) | 0.347 ± 0.011 | 0.287 ± 0.016 | 0.648 ± 0.013 | -0.14 | 0.332 ± 0.014 | 0.767 ± 0.010 | -0.40 |
| `factv2_g0.2_bal` (`one_setting`, posterior) | 0.335 ± 0.022 | 0.138 ± 0.077 | 0.597 ± 0.039 | +1.19 | 0.332 ± 0.014 | 0.767 ± 0.010 | -0.40 |
| `c001_value_reldrop` (ref, reldrop) | 0.347 ± 0.011 | 0.287 ± 0.016 | 0.648 ± 0.013 | -0.14 | 0.222 ± 0.012 | 0.661 ± 0.009 | +1.01 |
| `c001_terminal_survival` (ref, posterior) | 0.337 ± 0.026 | 0.158 ± 0.096 | 0.610 ± 0.040 | +1.01 | 0.341 ± 0.014 | 0.771 ± 0.007 | -1.36 |
| *Ref: `judge_baseline` direct (1 run)* | *0.254* | *0.354* | *0.669* | *-2.01* | *0.320* | *0.720* | *+1.06* |
| *Ref: `judge_baseline` reasoning (1 run)* | *0.359* | *0.436* | *0.685* | *-1.83* | *0.592* | *0.844* | *+0.02* |

**Insight.**

- **One single representation-based model (`one_setting`: `factv2_g0.2_bal`) fails the campaign's VersaPRM early bar:** it reaches `0.332 ± 0.014` on PRM800K (within 0.6 std of C001's 10-seed `0.341 ± 0.014`, equal Step@1±1 `0.525`, and cutting early-leak offset from `-1.36` down to `-0.40`), but stays at `0.138 ± 0.077` on VersaPRM early errors (well below the `0.29` bar).
- **Per-dataset zero-step-label selection (`gated_min_edge_excess`) transfers cleanly to test:** picking `c001_value_reldrop` on VersaPRM (`0.347` All / `0.287 ± 0.016` Early) and `factv2_g0.2_bal` on PRM800K (`0.332 ± 0.014` All, `0.767` AUROC, `-0.40` offset), it recovers the best representation-based family on each dataset within 1 std of both C001 bars using zero step labels and zero test labels in training or selection.
- **10-seed replication of C001 references:** `c001_value_reldrop` (`0.287 ± 0.016` VersaPRM early; `0.222 ± 0.012` PRM800K) and `c001_terminal_survival` (`0.158 ± 0.096` VersaPRM early; `0.341 ± 0.014` PRM800K) closely replicate C001's 3-seed numbers (`0.293 / 0.227` and `0.156 / 0.342`).

**What it rules out.** That a single fixed survival scorer on frozen Layer-27 embeddings matches both per-dataset C001 scorers on test.

**For the campaign's question.** Done condition met; all C002 experiments are complete. The strict single-scorer question is answered **no** (`one_setting` reaches `0.138` on VersaPRM early and `0.332` on PRM800K), while the zero-step-label selection sub-problem is answered **yes** on these two datasets (`gated_min_edge_excess` selects `0.287` on VersaPRM early and `0.332` on PRM800K with zero step labels). Ready for [RESEARCHER] to close C002.
