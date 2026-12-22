# C007 Symmetric Bottom-k MIL Study (Bottom-k Mean & Bottom-k Soft-Min, k in {2,3,5}, Mixed)

## Primary Table (`ckpt_end`, `prob_drop` readout)

| Arm | Curation | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC (F1) | ActPRM Clean Step@1 | Pos FP `P(z<0|y=1)` |
| --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| Mean (k->0) *(C005)* | mixed | 0.9346 | 0.252 / 0.710 | 0.101 / 0.720 | 0.273 / 0.761 (0.370) | 0.261 | — |
| Soft-Min (full, k=1.0) *(C005)* | mixed | 0.9448 | 0.557 / 0.823 | 0.518 / 0.835 | 0.686 / 0.893 (0.738) | 0.553 | — |
| Hard-Min (k=1) *(C005)* | mixed | 0.9442 | 0.236 / 0.698 | 0.206 / 0.715 | 0.273 / 0.730 (0.433) | 0.238 | — |
| `botk_softmin_k2_mixed` | mixed | 0.9435 | 0.493 / 0.794 | 0.471 / 0.820 | 0.603 / 0.865 (0.688) | 0.481 | 0.029 |
| `botk_softmin_k3_mixed` | mixed | 0.9422 | 0.486 / 0.797 | 0.475 / 0.818 | 0.619 / 0.866 (0.687) | 0.468 | 0.031 |
| `botk_softmin_k5_mixed` | mixed | 0.9447 | 0.535 / 0.814 | 0.513 / 0.833 | 0.654 / 0.880 (0.732) | 0.530 | 0.044 |

## Diagnostic Slices (`ckpt_end`, `prob_drop` on ActPRM Clean Test + Secondary Readouts)

| Arm | `-z_t` (AP/PRM/PB) | `first_err_post` (AP/PRM/PB) | Short≤5 / Med6-12 / Long>12 | Term / Non-Term | `pos_min_z` | `fail_gap` |
| --- | :---: | :---: | :---: | :---: | ---: | ---: |
| `botk_softmin_k2_mixed` | 0.167/0.100/0.107 | 0.522/0.484/0.665 | 0.675/0.468/0.351 | 0.804/0.463 | +1.64 | +3.59 |
| `botk_softmin_k3_mixed` | 0.178/0.125/0.111 | 0.520/0.467/0.675 | 0.662/0.450/0.351 | 0.761/0.451 | +1.50 | +3.86 |
| `botk_softmin_k5_mixed` | 0.216/0.148/0.148 | 0.542/0.446/0.685 | 0.706/0.524/0.394 | 0.739/0.517 | +1.25 | +4.20 |
