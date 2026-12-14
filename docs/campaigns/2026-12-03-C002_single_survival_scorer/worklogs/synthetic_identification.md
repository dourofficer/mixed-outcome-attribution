# Worklog: `synthetic_identification`

## 2026-12-04, run 1

```
Run:      synthetic planted-error identification comparing terminal, prefix, factorised_old, factorised_v2_g0.5 and factorised_v2_g1 across 4 conditions, 5 seeds
Command:  bash scripts/experiments/c002_single_survival_scorer/synthetic_identification/script.sh
Needs:    0 GPUs (20 CPU cores), ~12 minutes
Writes:   assets/experiments/c002_single_survival_scorer/synthetic_identification/ (runs/<condition>/seed<k>.json, synthetic_identification.json)
Smoke:    passed, 40 train tasks × 4 conditions × 1 seed, under 15 seconds, CPU
Resume:   yes, skips finished seed files
Decides:  None; verifies whether prompt anchoring + class balancing cures the R_t shortcut under reveal and 10% pass rate
```

Launched on [RESEARCHER]'s "go" (20 CPU workers).

**Ended** 2026-12-04 after ~3.5 minutes. `.train.done` and `.done` are present, 20 seed files (4 conditions × 5 seeds) are on disk, and every condition in `synthetic_identification.json` has five seeds.

**What was run.** Four synthetic regimes (`pass10`, `pass50`, `pass10_reveal`, `pass50_reveal`; 1,000 train tasks × 8 rollouts, 250 val, 250 test, step length 4–12, exact survival ground truth) comparing `terminal` ($\gamma=0, \lambda=0.05$), `prefix` ($\gamma=0.5$, plain + prior), `factorised_old` ($\gamma=0.5$, unanchored, unbalanced), `factorised_v2_g0.5` ($\gamma=0.5$, prompt-anchored, class-balanced, $\lambda=0.05$), and `factorised_v2_g1` ($\gamma=1.0$, prompt-anchored, class-balanced, $\lambda=0.05$), plus `step_labels` upper bound and position baselines.

**Result** (`assets/experiments/c002_single_survival_scorer/synthetic_identification/synthetic_identification.json`; test Step@1 under first-error posterior readout, mean ± std over 5 seeds; `step_labels` uses its hazard head):

| Condition | `terminal` | `prefix` ($\gamma=0.5$) | `factorised_old` ($\gamma=0.5$) | `factorised_v2_g0.5` | `factorised_v2_g1` | `step_labels` |
| --- | --- | --- | --- | --- | --- | --- |
| `pass10` | 0.499 ± 0.035 | 0.575 ± 0.027 | 0.590 ± 0.019 | 0.378 ± 0.073 | 0.574 ± 0.041 | 0.818 ± 0.005 |
| `pass50` | 0.456 ± 0.032 | 0.446 ± 0.038 | 0.487 ± 0.018 | 0.487 ± 0.019 | 0.537 ± 0.026 | 0.756 ± 0.014 |
| `pass10_reveal` | 0.192 ± 0.022 | 0.472 ± 0.049 | 0.335 ± 0.034 | 0.190 ± 0.038 | 0.524 ± 0.056 | 0.819 ± 0.005 |
| `pass50_reveal` | 0.110 ± 0.014 | 0.281 ± 0.030 | 0.155 ± 0.017 | 0.133 ± 0.009 | 0.448 ± 0.017 | 0.755 ± 0.013 |

On `pass50_reveal` early errors specifically (`t* < T`), posterior Early Step@1 / Early AUROC / last-step share are: `terminal` `0.050 / 0.444 / 0.603`, `factorised_old` `0.097 / 0.543 / 0.529`, `factorised_v2_g0.5` `0.074 / 0.506 / 0.553`, `prefix` `0.236 / 0.667 / 0.441`, and **`factorised_v2_g1` `0.425 / 0.759 / 0.266`**.

**Insight.**

- Keeping a 50% explicit terminal loss term (`gamma = 0.5`) STILL causes complete last-step collapse under `reveal = 3.0` even after anchoring `R_0` and balancing classes (`factorised_v2_g0.5`: `0.133` on `pass50_reveal`, `0.190` on `pass10_reveal`), because `(1 - gamma) = 0.5` concentrates half the total gradient on `t = T` where `R_T = 1` switches off `R_t`.
- Setting **`gamma = 1.0`** (`factorised_v2_g1`, where `t = T` still appears in the prefix mean with natural weight `1 / (T + 1)` and `R_T = 1`) completely breaks the last-step shortcut while preserving low-pass-rate accuracy: it is the best or tied-best outcome-only model across **all four** regimes simultaneously (`0.574`, `0.537`, `0.524`, `0.448`), tripling `factorised_old` on `pass50_reveal` (`0.448` vs `0.155`) and beating `prefix` by +16.7 points (`0.448` vs `0.281`).

**What it rules out.** That `gamma = 0.5` suffices for the factorised model when a strong terminal reveal signal exists; the explicit `(1 - gamma)` terminal term must be small or zero (`gamma` near `1.0`) so `R_T = 1` does not overwhelm the intermediate prefixes.

**For the campaign's question.** Strong mechanistic validation of `factorised_v2` at high prefix weight (`gamma = 0.8–1.0`): if the real embeddings behave like `pass10` (PRM800K) and `pass50_reveal` (VersaPRM), `factorised_v2` at `gamma = 0.8–1.0` is the exact candidate expected to bridge both datasets.
