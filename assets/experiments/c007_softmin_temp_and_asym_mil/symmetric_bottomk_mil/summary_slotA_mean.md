# C007 Symmetric Bottom-k MIL Study (Bottom-k Mean & Bottom-k Soft-Min, k in {2,3,5}, Mixed)

## Primary Table (`ckpt_end`, `prob_drop` readout)

| Arm | Curation | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC (F1) | ActPRM Clean Step@1 | Pos FP `P(z<0|y=1)` |
| --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| Mean (k->0) *(C005)* | mixed | 0.9346 | 0.252 / 0.710 | 0.101 / 0.720 | 0.273 / 0.761 (0.370) | 0.261 | — |
| Soft-Min (full, k=1.0) *(C005)* | mixed | 0.9448 | 0.557 / 0.823 | 0.518 / 0.835 | 0.686 / 0.893 (0.738) | 0.553 | — |
| Hard-Min (k=1) *(C005)* | mixed | 0.9442 | 0.236 / 0.698 | 0.206 / 0.715 | 0.273 / 0.730 (0.433) | 0.238 | — |
| `botk_mean_k2_mixed` | mixed | 0.9435 | 0.438 / 0.775 | 0.431 / 0.798 | 0.566 / 0.845 (0.673) | 0.431 | 0.027 |
| `botk_mean_k3_mixed` | mixed | 0.9440 | 0.454 / 0.768 | 0.434 / 0.792 | 0.576 / 0.843 (0.683) | 0.439 | 0.040 |
| `botk_mean_k5_mixed` | mixed | 0.9435 | 0.464 / 0.758 | 0.412 / 0.784 | 0.594 / 0.840 (0.693) | 0.442 | 0.062 |

## Diagnostic Slices (`ckpt_end`, `prob_drop` on ActPRM Clean Test + Secondary Readouts)

| Arm | `-z_t` (AP/PRM/PB) | `first_err_post` (AP/PRM/PB) | Short≤5 / Med6-12 / Long>12 | Term / Non-Term | `pos_min_z` | `fail_gap` |
| --- | :---: | :---: | :---: | :---: | ---: | ---: |
| `botk_mean_k2_mixed` | 0.133/0.066/0.072 | 0.503/0.412/0.643 | 0.656/0.410/0.298 | 0.826/0.409 | +1.36 | +3.10 |
| `botk_mean_k3_mixed` | 0.116/0.064/0.057 | 0.504/0.371/0.654 | 0.631/0.422/0.319 | 0.783/0.419 | +0.64 | +3.28 |
| `botk_mean_k5_mixed` | 0.115/0.074/0.061 | 0.469/0.201/0.602 | 0.606/0.424/0.351 | 0.674/0.429 | -0.11 | +3.97 |
