# C007 Soft-Min MIL Temperature Sweep (kappa in {0.25, 0.5, 2.0, 4.0} x Mixed/Disjoint)

## Primary Table (`ckpt_end`, `prob_drop` readout)

| Arm | Curation | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC (F1) | ActPRM Clean Step@1 | Pos FP `P(z<0|y=1)` |
| --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| Mean (k->0) *(C005)* | disjoint | 0.9359 | 0.425 / 0.748 | 0.128 / 0.728 | 0.474 / 0.808 (—) | 0.428 | — |
| Mean (k->0) *(C005)* | mixed | 0.9346 | 0.252 / 0.710 | 0.101 / 0.720 | 0.273 / 0.761 (0.370) | 0.261 | — |
| Soft-Min (k=1.0) *(C005)* | disjoint | 0.9525 | 0.524 / 0.809 | 0.489 / 0.831 | 0.665 / 0.883 (0.740) | 0.517 | — |
| Soft-Min (k=1.0) *(C005)* | mixed | 0.9448 | 0.557 / 0.823 | 0.518 / 0.835 | 0.686 / 0.893 (0.738) | 0.553 | — |
| Hard-Min (k->inf) *(C005)* | disjoint | 0.9430 | 0.464 / 0.785 | 0.444 / 0.807 | 0.546 / 0.844 (—) | 0.443 | — |
| Hard-Min (k->inf) *(C005)* | mixed | 0.9442 | 0.236 / 0.698 | 0.206 / 0.715 | 0.273 / 0.730 (0.433) | 0.238 | — |
| `softmin_k200_disjoint` | disjoint | 0.9480 | 0.525 / 0.808 | 0.491 / 0.820 | 0.640 / 0.877 (0.708) | 0.515 | 0.039 |

## Diagnostic Slices (`ckpt_end`, `prob_drop` on ActPRM Clean Test + Secondary Readouts)

| Arm | `-z_t` (AP/PRM/PB) | `first_err_post` (AP/PRM/PB) | Short≤5 / Med6-12 / Long>12 | Term / Non-Term | `pos_min_z` | `fail_gap` |
| --- | :---: | :---: | :---: | :---: | ---: | ---: |
| `softmin_k200_disjoint` | 0.216/0.163/0.153 | 0.534/0.450/0.679 | 0.744/0.486/0.399 | 0.717/0.504 | +1.42 | +3.91 |
