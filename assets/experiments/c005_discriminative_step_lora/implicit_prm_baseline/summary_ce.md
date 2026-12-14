# C005 Implicit PRM Baselines (Yuan et al., 2024: I1 CE & I2 DPO)

All arms trained on Block A Clean ActPRM (`5k` mixed tasks = `10k` traces, `312` steps, `seed=20261209`, `beta=0.05`).

| Arm (ckpt) | Readout | Val AUROC | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | Offset | PRM800K Step@1 (early) / AUROC-1st | ProcessBench Step@1 / AUROC-1st | PB F1 (Youden) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `i1_implicit_prm_ce (end@312)` | `neg_step_reward` | 0.894 | **0.402** (0.386) / 0.736 | 0.412 / 0.749 | +1.53 | **0.294** (0.286) / 0.729 | **0.394** / 0.743 | 0.433 |
| `i1_implicit_prm_ce (end@312)` | `neg_step_reward_norm` | 0.894 | **0.249** (0.224) / 0.691 | 0.265 / 0.707 | +2.28 | **0.055** (0.035) / 0.638 | **0.261** / 0.669 | 0.343 |
| `i1_implicit_prm_ce (end@312)` | `neg_prefix_reward` | 0.894 | **0.118** (0.084) / 0.516 | 0.124 / 0.530 | +2.81 | **0.028** (0.001) / 0.418 | **0.068** / 0.428 | 0.115 |
| `i1_implicit_prm_ce (end@312)` | `first_error_post` | 0.894 | **0.118** (0.120) / 0.539 | 0.109 / 0.514 | -3.81 | **0.088** (0.091) / 0.591 | **0.188** / 0.610 | 0.261 |
| `i1_implicit_prm_ce (best_auroc@260)` | `neg_step_reward` | 0.905 | **0.401** (0.385) / 0.739 | 0.415 / 0.754 | +1.56 | **0.293** (0.285) / 0.729 | **0.389** / 0.738 | 0.446 |
| `i1_implicit_prm_ce (best_auroc@260)` | `neg_step_reward_norm` | 0.905 | **0.229** (0.203) / 0.685 | 0.250 / 0.703 | +2.30 | **0.053** (0.033) / 0.636 | **0.249** / 0.666 | 0.340 |
| `i1_implicit_prm_ce (best_auroc@260)` | `neg_prefix_reward` | 0.905 | **0.122** (0.083) / 0.519 | 0.125 / 0.535 | +2.99 | **0.029** (0.001) / 0.417 | **0.062** / 0.424 | 0.107 |
| `i1_implicit_prm_ce (best_auroc@260)` | `first_error_post` | 0.905 | **0.118** (0.120) / 0.540 | 0.110 / 0.515 | -3.83 | **0.088** (0.091) / 0.591 | **0.188** / 0.610 | 0.266 |
