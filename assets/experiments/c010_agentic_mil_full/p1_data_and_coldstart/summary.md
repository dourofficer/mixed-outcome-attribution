# C010 Pillar 1 (`p1_data_and_coldstart`) Summary

Primary readout: `logit_drop_z0` (prompt-anchored `logit_drop_z0`). Completed arms: `6/6`.

## Arm Comparison (Selected by `val_auroc` vs. Oracle Peak vs. Final Epoch)

| Arm | Best `val_auroc` Ep | Val AUROC | OOD Mean T1 (`val_auroc`) | Oracle Peak Ep | Oracle OOD T1 | Final Ep OOD T1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cap_cold_disjoint` | 1.0 | 0.5231 | 9.85% | 2.5 | 18.14% | 15.59% |
| `cap_cold_mixed` | 3.5 | 0.5737 | 12.21% | 4.5 | 14.76% | 14.36% |
| `cap_warm_mixed` | 5.0 | 0.5711 | 17.34% | 2.0 | 17.95% | 17.34% |
| `m1_cold_disjoint` | 4.0 | 0.6248 | 14.42% | 1.5 | 15.90% | 12.39% |
| `m1_cold_mixed` | 4.0 | 0.6819 | 13.00% | 2.0 | 13.81% | 11.90% |
| `m1_warm_mixed` | 3.0 | 0.6231 | 19.79% | 2.5 | 21.21% | 17.57% |

## Q3: Outcome-Only Validation Correlation With Downstream OOD Top-1

| Group | Metric | $n$ Ckpts | Spearman $\rho$ | Pearson $r$ |
| :--- | :--- | :---: | :---: | :---: |
| `all_combined` | `val_auroc` | 60 | 0.0943 | 0.111 |
| `all_combined` | `val_pair_acc` | 60 | 0.1221 | 0.0976 |
| `all_combined` | `val_interior_auroc` | 60 | -0.2893 | -0.3055 |
| `all_combined` | `val_interior_pair_acc` | 60 | -0.2823 | -0.2242 |
| `all_combined` | `val_composite` | 60 | 0.087 | 0.1056 |
| `captain` | `val_auroc` | 30 | 0.0846 | 0.0979 |
| `captain` | `val_pair_acc` | 30 | 0.3745 | 0.4129 |
| `captain` | `val_interior_auroc` | 30 | 0.0559 | -0.0082 |
| `captain` | `val_interior_pair_acc` | 30 | 0.0673 | 0.1107 |
| `captain` | `val_composite` | 30 | 0.2363 | 0.237 |
| `m1` | `val_auroc` | 30 | -0.0893 | -0.0556 |
| `m1` | `val_pair_acc` | 30 | -0.2221 | -0.1983 |
| `m1` | `val_interior_auroc` | 30 | -0.6256 | -0.5883 |
| `m1` | `val_interior_pair_acc` | 30 | -0.405 | -0.4514 |
| `m1` | `val_composite` | 30 | -0.2191 | -0.1356 |
