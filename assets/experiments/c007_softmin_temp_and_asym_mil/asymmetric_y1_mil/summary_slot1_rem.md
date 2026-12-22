# C007 Asymmetric y=1 MIL Study (Trimmed-y1 m in {1,3} + Asym Top-k/Bot-k k in {3,5} x Mixed/Disjoint)

## Primary Table (`ckpt_end`, `prob_drop` readout)

| Arm | Curation | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC (F1) | ActPRM Clean Step@1 | Pos FP `P(z<0|y=1)` |
| --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| Soft-Min (m=0, k=1.0) *(C005)* | disjoint | 0.9525 | 0.524 / 0.809 | 0.489 / 0.831 | 0.665 / 0.883 (0.740) | 0.517 | — |
| Soft-Min (m=0, k=1.0) *(C005)* | mixed | 0.9448 | 0.557 / 0.823 | 0.518 / 0.835 | 0.686 / 0.893 (0.738) | 0.553 | — |
| `trimmed_m3_disjoint` | disjoint | 0.5305 | 0.030 / 0.386 | 0.088 / 0.401 | 0.122 / 0.379 (0.094) | 0.038 | 0.130 |
| `asym_top3_bot3_disjoint` | disjoint | 0.5007 | 0.030 / 0.450 | 0.088 / 0.529 | 0.122 / 0.559 (0.139) | 0.038 | 0.534 |
| `asym_top5_bot5_disjoint` | disjoint | 0.6870 | 0.030 / 0.564 | 0.088 / 0.598 | 0.122 / 0.624 (0.109) | 0.038 | 0.392 |

## Diagnostic Slices (`ckpt_end`, `prob_drop` on ActPRM Clean Test + Secondary Readouts)

| Arm | `-z_t` (AP/PRM/PB) | `first_err_post` (AP/PRM/PB) | Short≤5 / Med6-12 / Long>12 | Term / Non-Term | `pos_min_z` | `fail_gap` |
| --- | :---: | :---: | :---: | :---: | ---: | ---: |
| `trimmed_m3_disjoint` | 0.031/0.087/0.122 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -14.95 | -10.53 |
| `asym_top3_bot3_disjoint` | 0.031/0.084/0.121 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -16.37 | -6.93 |
| `asym_top5_bot5_disjoint` | 0.031/0.088/0.122 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -21.28 | -7.28 |
