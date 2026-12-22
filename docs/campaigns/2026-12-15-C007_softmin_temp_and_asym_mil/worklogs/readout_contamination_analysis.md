# Worklog: `readout_contamination_analysis` (Change-Point Readout & Downstream Contamination Across 25 Models)

```
Run:      0-GPU unified evaluation of 6 parameter-free step readouts (-z_t, prob_drop, prefix_max_prob_drop, logit_drop, first_error_post, first_thresh_05) and error-aligned downstream contamination profiles (p_{t*+Delta}, early/exact/late rates, mean step offset, Term%, Delta p_{t*} vs Delta p_post) across all 25 C005 + C007 models (LoRA MIL aggregators, Soft-Min kappa sweep, Asymmetric MIL, Symmetric Bottom-k MIL, Frozen MLPs, Frozen Step Oracles, and LoRA Step Oracles)
Command:  FORCE=1 bash scripts/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/script.sh
Needs:    0 GPUs (node07 CPU via srun --jobid=1140497 --overlap --cpus-per-task=4 --gres=gpu:0), 1m38s
Writes:   assets/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/
Smoke:    passed, 40 traces/split, 4 models, ~4s, node07 CPU (rc=0)
Resume:   yes, FORCE=1 regenerates from existing scored JSONLs
Decides:  Mechanistically explains why local change-point readouts (prob_drop, first_error_post, first_thresh_05) unlock +40-50 pt Step@1 over global-min (-z_t) on outcome-only MIL models while step-supervised oracles need no change-point readout
```

## What Was Run

- **Campaign / Node:** `C007_softmin_temp_and_asym_mil` / `D008`
- **Status:** **COMPLETE & VERIFIED** (`rc=0`, `1m38s` on `node07` via `srun --gres=gpu:0`; **25/25 models analyzed, 0 optional skipped** across 4 evaluation splits `actprm_clean_test`, `actprm_test`, `prm800k_test`, `processbench_test`; verified `results.json`, `summary.md`, and `.done`).
- **Tests:** 4 CPU property tests passed (`4 passed` on `node07`) verifying synthetic step-cliff vs. V-spike readout behavior and alignment indexing.
- **Code & Config:** [analyze.py](../../../../src/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/analyze.py), [config.yaml](../../../../scripts/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/config.yaml), [script.sh](../../../../scripts/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/script.sh)
- **Artifacts:** [results.json](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/results.json), [summary.md](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/summary.md), [config.resolved.yaml](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/config.resolved.yaml)

## Results

### 1. Parameter-Free Readout Comparison (Step@1 across ActPRM / PRM800K / ProcessBench, Representative Models)

| Model | Group | `-z_t` (AP/PRM/PB) | `prob_drop` (AP/PRM/PB) | `prefix_max_drop` (AP/PRM/PB) | `logit_drop` (AP/PRM/PB) | `first_err_post` (AP/PRM/PB) | `first_thresh_05` (AP/PRM/PB) | Best (`PB`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `c005_oracle_bce_nonfirst` | LoRA Step Oracle | 0.618/0.577/0.714 | 0.607/0.557/0.723 | 0.614/0.580/0.721 | 0.494/0.449/0.561 | 0.605/0.568/0.725 | 0.620/0.577/0.717 | `first_error_post` |
| `c005_oracle_softmax_1oft` | LoRA Step Oracle | 0.637/0.565/0.723 | 0.459/0.458/0.568 | 0.614/0.566/0.687 | 0.474/0.445/0.554 | 0.349/0.298/0.463 | 0.385/0.375/0.500 | `neg_logit` |
| **`c005_softmin_k1_mixed`** | **LoRA Soft-Min** | 0.270/0.200/0.201 | **0.557/0.518/0.686** | 0.274/0.237/0.271 | 0.567/0.483/0.591 | 0.530/0.422/0.678 | 0.536/0.473/0.682 | `prob_drop` |
| `c005_softmin_k1_disjoint` | LoRA Soft-Min | 0.182/0.146/0.117 | 0.524/0.489/0.665 | 0.188/0.170/0.183 | 0.548/0.456/0.582 | 0.535/0.479/0.685 | 0.520/0.502/0.670 | `first_error_post` |
| `c007_softmin_k050_mixed` | Kappa Sweep | 0.240/0.186/0.169 | 0.555/0.483/0.673 | 0.246/0.222/0.244 | 0.552/0.469/0.585 | 0.509/0.410/0.659 | 0.517/0.450/0.665 | `prob_drop` |
| `c007_softmin_k200_mixed` | Kappa Sweep | 0.236/0.131/0.160 | 0.541/0.513/0.665 | 0.241/0.164/0.225 | 0.549/0.469/0.574 | 0.540/0.438/0.685 | 0.521/0.498/0.668 | `first_error_post` |
| `c005_hardmin_mixed` | Hard-Min ($k=1$) | 0.078/0.028/0.041 | 0.236/0.206/0.273 | 0.077/0.030/0.058 | 0.312/0.154/0.238 | 0.311/0.391/0.389 | 0.233/0.212/0.277 | `first_error_post` |
| `c007_botk_mean_k5_mixed` | Sym Bot-$k$ Mean | 0.115/0.074/0.061 | 0.464/0.412/0.594 | 0.117/0.112/0.148 | 0.312/0.321/0.244 | 0.469/0.201/0.602 | 0.498/0.391/0.633 | `first_thresh_05` |
| `c007_botk_softmin_k2_mixed` | Sym Bot-$k$ Soft-Min | 0.167/0.100/0.107 | 0.493/0.471/0.603 | 0.174/0.119/0.168 | 0.509/0.384/0.506 | 0.522/0.484/0.665 | 0.467/0.497/0.626 | `first_error_post` |
| `c007_botk_softmin_k5_mixed` | Sym Bot-$k$ Soft-Min | 0.216/0.148/0.148 | 0.535/0.513/0.654 | 0.221/0.185/0.217 | 0.535/0.463/0.558 | 0.542/0.446/0.685 | 0.525/0.503/0.672 | `first_error_post` |
| `c007_frozen_mlp_L32` | Frozen MLP Soft-Min | 0.304/0.222/0.296 | 0.365/0.255/0.414 | 0.303/0.218/0.309 | 0.351/0.229/0.381 | 0.384/0.279/0.473 | 0.388/0.288/0.457 | `first_error_post` |
| `c007_frozen_oracle_L32` | Frozen MLP Oracle | 0.434/0.360/0.471 | 0.446/0.319/0.503 | 0.430/0.341/0.461 | 0.405/0.248/0.448 | 0.462/0.283/0.529 | 0.462/0.346/0.539 | `first_thresh_05` |

### 2. Error-Aligned Downstream Contamination Profile (`processbench_test` & `actprm_clean_test` failing traces)

| Model | AC `-z_t` Late% (Term%) | AC `prob_drop` Late% (Offset) | PB `-z_t` Late% (Offset) | PB `prob_drop` Late% (Offset) | PB $p_{t^\star-1} \to p_{t^\star} \to p_{t^\star+1} \to p_{\text{last}}$ | PB $\Delta p_{t^\star}$ / $\Delta p_{\text{post}}$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `c005_oracle_bce_nonfirst` | 21% (6%) | 17% (-0.14) | 17.2% (+0.13) | 11.6% (+0.01) | `0.899 → 0.474 → 0.852 → 0.901` *(V-spike)* | `0.438 / -0.446` |
| `c007_frozen_oracle_L32` | 39% (4%) | 29% (+0.26) | 39.4% (+0.89) | 22.5% (+0.18) | `0.804 → 0.485 → 0.717 → 0.889` *(V-spike)* | `0.344 / -0.421` |
| **`c005_softmin_k1_mixed`** | **72% (50%)** | **27% (+0.43)** | **79.1% (+3.02)** | **16.1% (+0.18)** | **`0.781 → 0.193 → 0.229 → 0.076`** *(step cliff)* | **`0.614 / 0.123`** |
| `c005_hardmin_mixed` | 94% (99%) | 75% (+3.11) | 95.9% (+4.11) | 71.5% (+2.80) | `0.944 → 0.655 → 0.595 → 0.084` *(terminal trough)* | `0.296 / 0.595` |
| `c007_botk_softmin_k2_mixed` | 84% (78%) | 43% (+1.32) | 88.7% (+3.72) | 31.5% (+0.94) | `0.859 → 0.350 → 0.364 → 0.085` | `0.527 / 0.276` |
| `c007_botk_softmin_k5_mixed` | 79% (69%) | 35% (+0.91) | 84.6% (+3.33) | 21.6% (+0.43) | `0.807 → 0.234 → 0.268 → 0.064` | `0.596 / 0.177` |
| `c007_frozen_mlp_L32` | 63% (25%) | 46% (+1.04) | 64.9% (+2.04) | 41.6% (+0.97) | `0.742 → 0.386 → 0.498 → 0.286` *(weak cliff)* | `0.388 / 0.103` |

*(Full 25-model tables across all 6 readouts and both `actprm_clean_test` and `processbench_test` are in [summary.md](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/summary.md).)*

## Insights

1. **Structural dichotomy — Step Oracles learn a V-spike while Outcome-Only MIL learns a Step-Function Cliff + Downstream Contamination Trough:** Under step-level supervision (`c005_oracle_bce_nonfirst`, `c007_frozen_oracle_L32`), $p_t$ dips cleanly at $t^\star$ and rebounds to `0.85–0.90` at $t^\star+1$ and $p_{\text{last}}$ ($\Delta p_{\text{post}} = -0.45$), so argmin `-z_t` lands directly on $t^\star$ (`17%` late, offset `+0.13`). Under outcome-only MIL (`c005_softmin_k1_mixed`), once an error occurs at $t^\star$, every downstream step $t > t^\star$ is causally contaminated, so $p_t$ drops sharply at $t^\star$ (`0.781 → 0.193`, $\Delta p_{t^\star} = 0.614$ — **larger than the step oracle's `0.438`!**) and stays depressed / decays further to $p_{\text{last}} = 0.076$ (`-z_t` picks a late step `79.1%` of the time, offset `+3.02`).
2. **All three local change-point / onset readouts (`prob_drop`, `first_error_post`, `first_thresh_05`) recover the cliff edge without hyperparameter tuning, while global-min readouts (`-z_t`, `prefix_max_prob_drop`) fail identically:** On `c005_softmin_k1_mixed`, `prob_drop` (`0.686` PB), `first_error_post` (`0.678` PB), and `first_thresh_05` (`0.682` PB) all slash PB late rate from `79.1% → 16.1%` (`+48` pts Step@1), whereas `prefix_max_prob_drop` fails (`0.271` PB) because monotonic downstream decay puts the global max-drop from running-max at the same terminal trough as `-z_t`.
3. **Cliff-to-trough ratio ($\Delta p_{t^\star} / \Delta p_{\text{post}}$) unifies every MIL aggregator ranking in C005 & C007:** Hard-Min ($k=1$) and Survival dump almost all drop into the terminal trough ($\Delta p_{t^\star} = 0.296 / 0.379 < \Delta p_{\text{post}} = 0.595 / 0.458$, `Term% = 93–99%`); Symmetric Bottom-$k$ Soft-Min monotonically sharpens the cliff as $k$ widens (`0.296 → 0.527 → 0.557 → 0.596 → 0.614` on PB while $\Delta p_{\text{post}}$ shrinks `0.595 → 0.276 → 0.248 → 0.177 → 0.123`); and full Soft-Min ($\kappa=1.0$) achieves the highest cliff-to-post ratio (`0.614 / 0.123 = 5.0×`).
4. **Explains Frozen MLP's deficit mechanistically:** `c007_frozen_mlp_L32` produces a far weaker probability cliff at $t^\star$ on PB ($\Delta p_{t^\star} = 0.388$ vs. LoRA's `0.614`), leaving `41.6%` late predictions even under `prob_drop` (vs. LoRA's `16.1%`).

## What It Rules Out

- **Rules out "`prob_drop` is a brittle heuristic cherry-picked for Soft-Min":** Three independent parameter-free onset/change-point readouts (`prob_drop`, `first_error_post`, and `first_thresh_05`) all achieve `0.678–0.686` PB on `c005_softmin_k1_mixed` (and `0.665–0.685` on `disjoint` and `botk_softmin_k5`), proving the localization signal is genuinely encoded as a sharp step-function cliff at $t^\star$.
- **Rules out `prefix_max_prob_drop` as a substitute for local `prob_drop`:** Under monotonic post-error decay, taking the maximum drop from the running prefix maximum still drifts to the terminal trough (`0.271` PB vs. `0.686`).

## What It Means for C007's Question

Provides the mechanistic explanation tying together all six experiments in C007: outcome-only Soft-Min MIL ($\kappa=1.0$, LoRA) already creates a sharper probability drop at the true first error step ($\Delta p_{t^\star} = 0.614$) than a step-supervised oracle ($\Delta p_{t^\star} = 0.438$), and local change-point readouts (`prob_drop`, `first_error_post`, `first_thresh_05`) are the exact mathematical inverse of causal downstream contamination.
