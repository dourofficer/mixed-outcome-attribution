# Worklog: `factorised_survival`

## 2026-12-04, run 1

```
Run:      factorised survival and progress model at six prefix weights, pair loss off or on the terminal survival, plus the two C001 scorers retrained; ten seeds, both datasets, scored on validation only
Command:  sbatch -p RTXA6Kq --gres=gpu:1 -c 4 --mem=32G -J c002_factorised --wrap "bash scripts/experiments/c002_single_survival_scorer/factorised_survival/script.sh"
Needs:    1 card, ~1-1.5 hours (280 small trainings, scaled from the first steps of ps_fixes)
Writes:   assets/experiments/c002_single_survival_scorer/factorised_survival/ (runs/<dataset>/<setting>/seed<k>.json, factorised_survival_val.json)
Smoke:    passed, 64 traces, under 1 minute, CPU and 1 A6000
Resume:   yes, skips finished seed files
Decides:  None; validation Step@1 of the factorised model against ps_fixes and the two C001 scorers
```

Launched on [RESEARCHER]'s "go" as Slurm job 1132407; log in `assets/experiments/c002_single_survival_scorer/factorised_survival/slurm-1132407.out`. It started while `ps_fixes` was still running; it does not read the output of `ps_fixes`.

**Ended** 2026-12-04, Slurm state COMPLETED after 46 min. `.train.done` and `.done` are present, 280 seed files are on disk (the count the log line expects), and every setting of `factorised_survival_val.json` has ten seeds.

**What was run.** The factorised model `V_t = S_t * R_t` (per-step MLP with a hazard head, a progress head and a prompt prior; `R_T = 1`) at prefix weights 0, 0.02, 0.05, 0.1, 0.2, 0.5, pair loss off or on the terminal survival; and the two C001 scorers with their original trainers (per-step value probe read out as relative drop; per-step terminal survival read out as first-error posterior). Ten seeds, both datasets, 1,000 × 8 training regime, scored on validation only (835 labelled failed traces on VersaPRM, 1,356 on PRM800K).

**Result** (`assets/experiments/c002_single_survival_scorer/factorised_survival/factorised_survival_val.json`; validation Step@1, mean ± standard deviation over ten seeds; factorised rows use the first-error posterior readout; "last" and "first" are the share of failed validation traces whose top-scored step is the last or the first step).

| Dataset | Setting | All | Early | First | Last | Mean prefix outcome AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| VersaPRM | factorised, weight 0, no pair | 0.319 ± 0.008 | 0.118 ± 0.065 | 0.045 | 0.676 | 0.650 |
| VersaPRM | factorised, weight 0.1, no pair | 0.314 ± 0.012 | 0.119 ± 0.064 | 0.066 | 0.660 | 0.729 |
| VersaPRM | factorised, weight 0.5, no pair | 0.301 ± 0.021 | 0.118 ± 0.065 | 0.130 | 0.611 | 0.735 |
| VersaPRM | factorised, weight 0.5, pair on terminal | 0.324 ± 0.013 | 0.116 ± 0.071 | 0.030 | 0.700 | 0.731 |
| VersaPRM | C001 value probe, relative drop | 0.291 ± 0.017 | 0.245 ± 0.018 | | | |
| VersaPRM | C001 terminal survival, posterior | 0.310 ± 0.015 | 0.135 ± 0.084 | | | |
| PRM800K | factorised, weight 0, no pair | 0.296 ± 0.023 | 0.299 ± 0.022 | 0.175 | 0.050 | 0.775 |
| PRM800K | factorised, weight 0.05, no pair | 0.300 ± 0.019 | 0.301 ± 0.018 | 0.169 | 0.061 | 0.817 |
| PRM800K | factorised, weight 0.5, no pair | 0.241 ± 0.020 | 0.244 ± 0.019 | 0.359 | 0.038 | 0.831 |
| PRM800K | factorised, weight 0.5, pair on terminal | 0.250 ± 0.028 | 0.252 ± 0.029 | 0.267 | 0.039 | 0.813 |
| PRM800K | C001 value probe, relative drop | 0.203 ± 0.009 | 0.202 ± 0.009 | | | |
| PRM800K | C001 terminal survival, posterior | 0.307 ± 0.015 | 0.308 ± 0.014 | | | |

The other factorised rows and the hazard readout are in the summary file; the hazard readout is below the posterior on PRM800K (0.21 to 0.24) and on VersaPRM early errors (0.08 to 0.09).

**Insight.**

- The factorised model behaves like the terminal survival model on both datasets. On VersaPRM early errors it stays at 0.116 to 0.126 at every prefix weight and pair loss, half of the value probe retrained beside it (0.245 ± 0.018) and below the plain prefix-supervised model of `ps_fixes` at its C001 setting (0.204 ± 0.051). On PRM800K it reaches 0.300 at small prefix weights, level with the terminal survival scorer (0.307 ± 0.015) within the seed spread.
- The prefix supervision went into the progress factor and not into the hazard. From weight 0 to 0.02 the mean prefix outcome AUROC rises (0.650 to 0.728 on VersaPRM, 0.775 to 0.818 on PRM800K) while the placement of blame is unchanged (last step blamed on 67% of VersaPRM traces at both). This is the identification concern written in the campaign README: a low prefix value can be fitted by a low `R_t` with no hazard, so the hazard is left to the terminal term.
- On PRM800K the larger prefix weights still move blame to the first step (17.5% of traces at weight 0, 35.9% at 0.5) and lower Step@1 (0.296 to 0.241), less sharply than in the plain model (0.297 to 0.219).
- The C001 scorers keep their order on validation: the value probe is best on VersaPRM early errors and worst on PRM800K; the terminal survival is the reverse.

**What it rules out.** That factorising the prefix value into survival and progress, as built here, gives one outcome-only scorer that matches the per-dataset best: on VersaPRM early errors it is 12 points below the value probe on validation, at every one of its 12 settings.

**For the campaign's question.** On validation the answer leans to no: no setting of the plain model (`ps_fixes`) or of the factorised model matches the value probe on VersaPRM early errors while matching the terminal survival on PRM800K. The campaign has no kill bar, so `label_free_selection` and `locked_test` still run; the test run will state the gap once. `synthetic_identification` (built, deferred) is the check of the identification explanation given above.
