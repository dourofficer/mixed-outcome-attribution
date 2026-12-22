# C007 Asymmetric y=1 MIL Study (Trimmed-y1 m in {1,3} + Asym Top-k/Bot-k k in {3,5} x Mixed/Disjoint)

## Primary Table (`ckpt_end`, `prob_drop` readout)

| Arm | Curation | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC (F1) | ActPRM Clean Step@1 | Pos FP `P(z<0|y=1)` |
| --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| Soft-Min (m=0, k=1.0) *(C005)* | disjoint | 0.9525 | 0.524 / 0.809 | 0.489 / 0.831 | 0.665 / 0.883 (0.740) | 0.517 | — |
| Soft-Min (m=0, k=1.0) *(C005)* | mixed | 0.9448 | 0.557 / 0.823 | 0.518 / 0.835 | 0.686 / 0.893 (0.738) | 0.553 | — |
| `trimmed_m3_mixed` | mixed | 0.3934 | 0.030 / 0.389 | 0.088 / 0.394 | 0.122 / 0.374 (0.009) | 0.038 | 0.133 |
| `asym_top3_bot3_mixed` | mixed | 0.5082 | 0.030 / 0.456 | 0.088 / 0.520 | 0.122 / 0.554 (0.088) | 0.038 | 0.742 |
| `asym_top5_bot5_mixed` | mixed | 0.6852 | 0.030 / 0.562 | 0.088 / 0.601 | 0.122 / 0.627 (0.109) | 0.038 | 0.457 |

## Diagnostic Slices (`ckpt_end`, `prob_drop` on ActPRM Clean Test + Secondary Readouts)

| Arm | `-z_t` (AP/PRM/PB) | `first_err_post` (AP/PRM/PB) | Short≤5 / Med6-12 / Long>12 | Term / Non-Term | `pos_min_z` | `fail_gap` |
| --- | :---: | :---: | :---: | :---: | ---: | ---: |
| `trimmed_m3_mixed` | 0.031/0.089/0.122 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -15.52 | -10.64 |
| `asym_top3_bot3_mixed` | 0.030/0.076/0.112 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -15.70 | -6.23 |
| `asym_top5_bot5_mixed` | 0.031/0.084/0.120 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -22.78 | -7.64 |
