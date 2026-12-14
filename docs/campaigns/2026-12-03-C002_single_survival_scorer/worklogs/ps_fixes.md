# Worklog: `ps_fixes`

## 2026-12-04, run 1

```
Run:      prefix-supervised survival at six prefix weights and three pair losses, ten seeds, both datasets, scored on validation only
Command:  sbatch -p RTXA6Kq --gres=gpu:1 -c 4 --mem=32G -J c002_ps_fixes --wrap "bash scripts/experiments/c002_single_survival_scorer/ps_fixes/script.sh"
Needs:    1 card, ~1 hour (360 small trainings; estimate scaled from C001, not measured)
Writes:   assets/experiments/c002_single_survival_scorer/ps_fixes/ (runs/<dataset>/<setting>/seed<k>.json, ps_fixes_val.json)
Smoke:    passed, 64 traces, under 1 minute, CPU and 1 A6000
Resume:   yes, skips finished seed files
Decides:  None; it supplies the validation table that factorised_survival is compared with
```

Launched on [RESEARCHER]'s "go" as Slurm job 1132387 on node08; log in `assets/experiments/c002_single_survival_scorer/ps_fixes/slurm-1132387.out`.

**Ended** 2026-12-04, Slurm state COMPLETED after 1 h 06 min. `.train.done` and `.done` are present, 360 seed files are on disk (the count the log line expects), and every setting of `ps_fixes_val.json` has ten seeds.

**What was run.** The per-step MLP with a prompt prior of C001, plain (not factorised), at prefix weights 0, 0.02, 0.05, 0.1, 0.2, 0.5 and pair loss off, on the mean prefix survival (the C001 form) or on the terminal survival; ten seeds; both datasets; trained on the 1,000 × 8 regime and scored on validation only (835 labelled failed traces on VersaPRM, 1,356 on PRM800K).

**Result** (`assets/experiments/c002_single_survival_scorer/ps_fixes/ps_fixes_val.json`; validation Step@1, mean ± standard deviation over ten seeds; "last" and "first" are the share of failed validation traces whose top-scored step under the posterior readout is the last or the first step).

| Dataset | Setting | Posterior, all | Posterior, early | Hazard, all | Hazard, early | First | Last |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VersaPRM | weight 0, no pair | 0.311 ± 0.022 | 0.127 ± 0.066 | 0.314 ± 0.011 | 0.097 ± 0.077 | 0.067 | 0.630 |
| VersaPRM | weight 0.1, pair on terminal | 0.317 ± 0.018 | 0.136 ± 0.092 | 0.320 ± 0.019 | 0.119 ± 0.107 | 0.062 | 0.627 |
| VersaPRM | weight 0.5, no pair | 0.281 ± 0.058 | 0.142 ± 0.054 | 0.289 ± 0.042 | 0.133 ± 0.062 | 0.268 | 0.470 |
| VersaPRM | weight 0.5, pair on mean prefix (C001) | 0.297 ± 0.044 | 0.204 ± 0.051 | 0.306 ± 0.032 | 0.198 ± 0.065 | 0.193 | 0.363 |
| VersaPRM | weight 0.5, pair on terminal | 0.306 ± 0.022 | 0.158 ± 0.065 | 0.311 ± 0.016 | 0.141 ± 0.078 | 0.134 | 0.515 |
| PRM800K | weight 0, no pair | 0.297 ± 0.019 | 0.299 ± 0.018 | 0.239 ± 0.023 | 0.223 ± 0.025 | 0.125 | 0.058 |
| PRM800K | weight 0.1, pair on terminal | 0.268 ± 0.023 | 0.271 ± 0.023 | 0.225 ± 0.030 | 0.212 ± 0.034 | 0.248 | 0.050 |
| PRM800K | weight 0.5, no pair | 0.219 ± 0.023 | 0.222 ± 0.024 | 0.267 ± 0.019 | 0.266 ± 0.021 | 0.505 | 0.026 |
| PRM800K | weight 0.5, pair on mean prefix (C001) | 0.208 ± 0.032 | 0.212 ± 0.032 | 0.263 ± 0.020 | 0.261 ± 0.022 | 0.501 | 0.015 |
| PRM800K | weight 0.5, pair on terminal | 0.224 ± 0.014 | 0.227 ± 0.014 | 0.239 ± 0.035 | 0.233 ± 0.040 | 0.446 | 0.028 |

The other 26 rows are in the summary file. A top step chosen uniformly would be the first step on 17.6% of VersaPRM traces and 9.7% of PRM800K traces.

**Insight.**

- The two datasets still want opposite settings. On PRM800K the posterior readout falls steadily as the prefix weight rises (0.297 at 0 to 0.219 at 0.5 without a pair loss) and the blame moves to the first step (12.5% to 50.5% of traces). On VersaPRM early errors the best setting is the C001 one (weight 0.5, pair on mean prefix: 0.204), and no smaller weight comes close under any pair loss (0.12 to 0.17).
- Moving the pair loss to the terminal survival did not help early errors on VersaPRM: at every prefix weight above 0 it is at or below the C001 form (0.158 against 0.204 at weight 0.5), and it leaves more blame on the last step (51.5% against 36.3%). The C001 form weights early steps more, and that weighting seems to be what pulled blame off the last step.
- On PRM800K any pair loss lowers the posterior readout at weight 0 (0.297 without, 0.283 on terminal, 0.252 on mean prefix).
- On VersaPRM the Step@1 over all traces barely moves (0.28 to 0.32) because the model blames the last step on 36% to 67% of traces and many first errors are at the last step; early-error Step@1 varies a lot between seeds (standard deviation 0.05 to 0.11), so differences of a few points between settings are not established.
- These are validation numbers; the bars of the campaign (0.29 and 0.34) are test numbers of C001, so the comparison that counts is with the two C001 scorers retrained and scored on validation in `factorised_survival`.

**What it rules out.** That the plain prefix-supervised model becomes good on both datasets once the pair loss is contrasted on the terminal survival and the prefix weight is made small: no setting of the 18 is near the best of both (VersaPRM early at most 0.204, reached only where PRM800K is at its worst, 0.208). It also rules out the pair-loss weighting of C001 as a defect that held the model back.

**For the campaign's question.** The plain model does not give one setting for both datasets; the question now rests on the factorised model. The label-free diagnostics move with the step-label metrics in a readable way (share of blame on the first step on PRM800K, on the last step on VersaPRM), which `label_free_selection` will test.
