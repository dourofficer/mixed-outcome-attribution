# Worklog: `factorised_v2`

## 2026-12-04, run 1

```
Run:      fixed factorised survival (prompt-anchored, balanced vs unbalanced, sparse, gamma 0..1) + 2 plain balanced ablations + both C001 refs with label-free diagnostics, 10 seeds, both datasets, validation only
Command:  sbatch -p RTXA6Kq --gres=gpu:1 -c 4 --mem=32G -J c002_factv2 -o assets/experiments/c002_single_survival_scorer/factorised_v2/slurm-%j.out --wrap "bash scripts/experiments/c002_single_survival_scorer/factorised_v2/script.sh"
Needs:    1 A6000, ~55 minutes (320 small trainings, scaled from factorised_survival's 46 min for 280)
Writes:   assets/experiments/c002_single_survival_scorer/factorised_v2/ (runs/<dataset>/<setting>/seed<k>.json, factorised_v2_val.json)
Smoke:    passed, 64 traces, 7 settings, under 10 seconds, CPU
Resume:   yes, skips finished seed files
Decides:  None; supplies the fixed validation table and label-free diagnostics for label_free_selection
```

Launched on [RESEARCHER]'s "go" as Slurm job 1132808 on node16; log in `assets/experiments/c002_single_survival_scorer/factorised_v2/slurm-1132808.out`.

**Ended** 2026-12-04, Slurm state COMPLETED after ~28 minutes. `.train.done` and `.done` are present, 320/320 seed files are on disk, and every setting in `factorised_v2_val.json` has ten seeds.

**What was run.** The fixed factorised survival and progress model (`anchor_prompt=True` including `t = 0` with `V_0 = R_0`, `lam_sparse=0.05`, `pair="none"`) across prefix weights `0, 0.1, 0.2, 0.5, 0.8, 1.0` and `balance_outcomes ∈ {false, true}`, plus two balanced plain-PS ablations (`gamma ∈ {0.5, 1.0}`) and both C001 references (`c001_terminal_survival`, `c001_value_reldrop`) emitting common population-calibrated `val_terminal_nll` and full `label_free` diagnostics; ten seeds, both datasets, validation only.

**Result** (`assets/experiments/c002_single_survival_scorer/factorised_v2/factorised_v2_val.json`; validation Step@1 mean ± std over 10 seeds, primary readout: `posterior` for survival models, `reldrop` for `c001_value_reldrop`):

| Dataset | Setting | All | Early | Early AUROC | Offset | First | Last | `val_terminal_nll` | `tAUC` | `pAUC` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VersaPRM | `factv2_g0_unbal` | 0.319 ± 0.009 | 0.115 ± 0.064 | 0.569 | +0.96 | 0.041 | 0.686 | 0.5334 | 0.817 | 0.648 |
| VersaPRM | `factv2_g0.2_bal` | 0.313 ± 0.016 | 0.115 ± 0.063 | 0.563 | +0.77 | 0.061 | 0.666 | 0.5332 | 0.817 | 0.732 |
| VersaPRM | `factv2_g0.5_bal` | 0.306 ± 0.021 | 0.111 ± 0.065 | 0.554 | +0.55 | 0.085 | 0.653 | 0.5348 | 0.816 | 0.737 |
| VersaPRM | `factv2_g1_bal` | 0.310 ± 0.015 | 0.100 ± 0.066 | 0.551 | +0.62 | 0.063 | 0.693 | 0.5476 | 0.812 | 0.739 |
| VersaPRM | `plainv2_g0.5_bal` | 0.321 ± 0.017 | 0.147 ± 0.069 | 0.589 | +0.53 | 0.064 | 0.595 | 0.5856 | 0.785 | 0.723 |
| VersaPRM | `plainv2_g1_bal` | 0.338 ± 0.018 | 0.186 ± 0.079 | 0.596 | +0.13 | 0.095 | 0.509 | 0.6053 | 0.754 | 0.719 |
| VersaPRM | `c001_terminal_survival` | 0.310 ± 0.015 | 0.135 ± 0.084 | 0.579 | +0.52 | 0.063 | 0.612 | 0.5350 | 0.819 | 0.688 |
| VersaPRM | `c001_value_reldrop` | 0.291 ± 0.017 | 0.245 ± 0.018 | 0.612 | -0.54 | 0.118 | 0.250 | 0.5426 | 0.818 | 0.740 |
| PRM800K | `factv2_g0_unbal` | 0.313 ± 0.013 | 0.314 ± 0.012 | 0.759 | -1.60 | 0.140 | 0.064 | 0.2251 | 0.900 | 0.772 |
| PRM800K | `factv2_g0_bal` | 0.312 ± 0.019 | 0.307 ± 0.019 | 0.756 | -0.19 | 0.058 | 0.113 | 0.2305 | 0.892 | 0.760 |
| PRM800K | `factv2_g0.2_bal` | 0.311 ± 0.015 | 0.308 ± 0.015 | 0.756 | -0.67 | 0.095 | 0.097 | 0.2318 | 0.893 | 0.816 |
| PRM800K | `factv2_g0.5_bal` | 0.292 ± 0.019 | 0.290 ± 0.018 | 0.741 | -1.06 | 0.161 | 0.101 | 0.2305 | 0.892 | 0.823 |
| PRM800K | `factv2_g1_bal` | 0.250 ± 0.030 | 0.252 ± 0.029 | 0.722 | -2.14 | 0.292 | 0.057 | 0.2456 | 0.874 | 0.818 |
| PRM800K | `factv2_g1_unbal` | 0.200 ± 0.022 | 0.203 ± 0.022 | 0.698 | -3.59 | 0.452 | 0.019 | 0.2335 | 0.886 | 0.829 |
| PRM800K | `plainv2_g0.5_bal` | 0.258 ± 0.026 | 0.259 ± 0.027 | 0.728 | -1.58 | 0.277 | 0.082 | 0.2679 | 0.870 | 0.804 |
| PRM800K | `plainv2_g1_bal` | 0.228 ± 0.032 | 0.232 ± 0.032 | 0.710 | -2.24 | 0.374 | 0.043 | 0.2861 | 0.843 | 0.791 |
| PRM800K | `c001_terminal_survival` | 0.303 ± 0.018 | 0.304 ± 0.017 | 0.756 | -1.67 | 0.167 | 0.067 | 0.2243 | 0.898 | 0.780 |
| PRM800K | `c001_value_reldrop` | 0.206 ± 0.011 | 0.206 ± 0.011 | 0.648 | +0.49 | 0.127 | 0.057 | 0.2509 | 0.868 | 0.819 |

All 16 settings per dataset and both readouts are in `factorised_v2_val.json`.

**Insight.**

- **On PRM800K, the audit fixes worked clearly:** restoring `lam_sparse=0.05` and adding `balance_outcomes=True` + `anchor_prompt=True` raises `factv2_g0.2_bal` to **`0.311 ± 0.015`** (above `c001_terminal_survival` `0.303 ± 0.018`) while eliminating the early-leak bias (offset `-1.67 → -0.67` at $\gamma=0.2$ and `-0.19` at $\gamma=0.0$; first-step share `0.095` matches uniform `0.097`). At higher $\gamma$, class balancing adds `+3.0` pts at $\gamma=0.5$ (`0.262 → 0.292`) and `+5.0` pts at $\gamma=1.0$ (`0.200 → 0.250`), and beats `plainv2` by `+3.4` pts at $\gamma=0.5$ (`0.292` vs `0.258`).
- **On VersaPRM, the `R_t` factorisation still routes prefix signal away from hazard even after anchoring `t = 0` and setting `gamma = 1.0`:** `factv2_g1_bal` reaches `pAUC = 0.739` (matching `c001_value_reldrop` `0.740`) yet stays at `0.100` early Step@1 (`last = 0.693`), whereas removing `R_t` (`plainv2_g1_bal`) rises to `0.338` all / `0.186` early (`last = 0.509`). Contrast with `synthetic_identification`: when intermediate errors are clean (`step_labels` AUROC `0.94`), `factorised_v2_g1` breaks the terminal shortcut (`0.448`); on real VersaPRM L27 where intermediate error cues are noisy (`earlyAUC ≈ 0.61`) and `h_T` strongly predicts the final answer (`tAUC = 0.818`), firing irreversible hazard before `T` risks penalising passing traces at `T`, whereas routing noisy prefix signal into `R_t` is cost-free at `T` because `R_T = 1` erases it.
- **No single survival setting matches both C001 winners:** the best survival model on VersaPRM early (`plainv2_g1_bal`, `0.186`) drops to `0.228` on PRM800K, while `factv2_g0.2_bal` (`0.311` on PRM800K) sits at `0.115` on VersaPRM early.

**What it rules out.** That fixing prompt anchoring, class balancing, hazard sparsity, and high $\gamma$ makes the `V_t = S_t * R_t` factorisation beat the value probe on VersaPRM early errors at Layer 27.

**For the campaign's question.** On validation, **no single representation-based survival setting matches both C001 winners simultaneously**—however, `factv2_g0.2_bal` improves on C001's terminal survival on PRM800K (`0.311` vs `0.303`, with near-zero offset bias), and including full label-free diagnostics for all 16 settings (including `c001_value_reldrop`) lets `label_free_selection` directly test whether a single zero-step-label rule can automatically pick the right representation-based scorer for each dataset.
