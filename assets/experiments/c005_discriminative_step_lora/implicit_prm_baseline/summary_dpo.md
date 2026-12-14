# C005 Implicit PRM Baselines (Yuan et al., 2024: I1 CE & I2 DPO)

All arms trained on Block A Clean ActPRM (`5k` mixed tasks = `10k` traces, `312` steps, `seed=20261209`, `beta=0.05`).

| Arm (ckpt) | Readout | Val AUROC | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | Offset | PRM800K Step@1 (early) / AUROC-1st | ProcessBench Step@1 / AUROC-1st | PB F1 (Youden) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `i2_implicit_prm_dpo (end@312)` | `neg_step_reward` | 0.937 | **0.408** (0.390) / 0.778 | 0.427 / 0.793 | +1.51 | **0.312** (0.304) / 0.753 | **0.368** / 0.739 | 0.466 |
| `i2_implicit_prm_dpo (end@312)` | `neg_step_reward_norm` | 0.937 | **0.150** (0.113) / 0.662 | 0.164 / 0.682 | +2.95 | **0.053** (0.031) / 0.641 | **0.167** / 0.639 | 0.232 |
| `i2_implicit_prm_dpo (end@312)` | `neg_prefix_reward` | 0.937 | **0.061** (0.007) / 0.508 | 0.078 / 0.529 | +4.02 | **0.028** (0.001) / 0.411 | **0.044** / 0.409 | 0.071 |
| `i2_implicit_prm_dpo (end@312)` | `first_error_post` | 0.937 | **0.056** (0.059) / 0.507 | 0.049 / 0.486 | -4.12 | **0.088** (0.091) / 0.591 | **0.138** / 0.599 | 0.218 |
| `i2_implicit_prm_dpo (best_auroc@312)` | `neg_step_reward` | 0.937 | **0.408** (0.390) / 0.778 | 0.427 / 0.793 | +1.51 | **0.312** (0.304) / 0.753 | **0.368** / 0.739 | 0.466 |
| `i2_implicit_prm_dpo (best_auroc@312)` | `neg_step_reward_norm` | 0.937 | **0.150** (0.113) / 0.662 | 0.164 / 0.682 | +2.95 | **0.053** (0.031) / 0.641 | **0.167** / 0.639 | 0.232 |
| `i2_implicit_prm_dpo (best_auroc@312)` | `neg_prefix_reward` | 0.937 | **0.061** (0.007) / 0.508 | 0.078 / 0.529 | +4.02 | **0.028** (0.001) / 0.411 | **0.044** / 0.409 | 0.071 |
| `i2_implicit_prm_dpo (best_auroc@312)` | `first_error_post` | 0.937 | **0.056** (0.059) / 0.507 | 0.049 / 0.486 | -4.12 | **0.088** (0.091) / 0.591 | **0.138** / 0.599 | 0.218 |
