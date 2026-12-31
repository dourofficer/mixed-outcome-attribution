# C010 `p234_method_design` — Pillars 2 + 5 Unified `2×2×2` Factorial Summary

- Arms analyzed: `7`

## Magentic-One (`WW-HC` n=58, `TE-M1` n=90)

| Arm | W | λ | Selector | Ep | Val AUROC | ww_hc LD / PD / FEP | te_m1 LD / PD / FEP | IntHijack LD | StepAUC | delayed_t+1 LD | VRAM / Min |
| --- | - | - | --- | -- | --------- | --- | --- | --- | --- | --- | --- |
| `m1_v24_causal_sm10` | 0 | 0.0 | `val_auroc` | ep3.0 | 0.63827 | 20.7% / 22.4% / 20.7% | 14.4% / 14.4% / 7.8% | 25.5% / 34.9% | 0.800 / 0.766 | 5.0% / 12.5% | 62.45G / 477.36m |
| `m1_v24_causal_sm10` | 0 | 0.0 | `val_int_trim3_auroc` | ep2.5 | 0.63566 | 20.7% / 22.4% / 20.7% | 14.4% / 16.7% / 8.9% | 25.5% / 31.3% | 0.804 / 0.770 | 5.0% / 12.5% | 62.45G / 477.36m |
| `m1_v24_causal_sm10` | 0 | 0.0 | `oracle_ld` | ep1.5 | 0.59982 | 20.7% / 20.7% / 10.3% | 15.6% / 13.3% / 4.4% | 27.7% / 41.0% | 0.769 / 0.764 | 5.0% / 7.5% | 62.45G / 477.36m |
| `m1_v24_causal_sm10_pref25` | 0 | 0.25 | `val_auroc` | ep2.5 | 0.62585 | 20.7% / 20.7% / 20.7% | 15.6% / 12.2% / 6.7% | 25.5% / 20.5% | 0.758 / 0.743 | 10.0% / 10.0% | 63.01G / 534.29m |
| `m1_v24_causal_sm10_pref25` | 0 | 0.25 | `val_int_trim3_auroc` | ep1.5 | 0.60067 | 17.2% / 17.2% / 3.5% | 21.1% / 17.8% / 5.6% | 23.4% / 32.5% | 0.703 / 0.760 | 5.0% / 15.0% | 63.01G / 534.29m |
| `m1_v24_causal_sm10_pref25` | 0 | 0.25 | `oracle_ld` | ep2.0 | 0.62357 | 20.7% / 19.0% / 13.8% | 17.8% / 11.1% / 5.6% | 27.7% / 22.9% | 0.727 / 0.728 | 10.0% / 12.5% | 63.01G / 534.29m |
| `m1_v24_lookw2_sm10` | 2 | 0.0 | `val_auroc` | ep1.0 | 0.5861 | 19.0% / 20.7% / 10.3% | 8.9% / 11.1% / 2.2% | 19.1% / 30.1% | 0.649 / 0.726 | 5.0% / 5.0% | NoneG / Nonem |
| `m1_v24_lookw2_sm10` | 2 | 0.0 | `val_int_trim3_auroc` | ep1.0 | 0.5861 | 19.0% / 20.7% / 10.3% | 8.9% / 11.1% / 2.2% | 19.1% / 30.1% | 0.649 / 0.726 | 5.0% / 5.0% | NoneG / Nonem |
| `m1_v24_lookw2_sm10` | 2 | 0.0 | `oracle_ld` | ep1.0 | 0.5861 | 19.0% / 20.7% / 10.3% | 8.9% / 11.1% / 2.2% | 19.1% / 30.1% | 0.649 / 0.726 | 5.0% / 5.0% | NoneG / Nonem |

## CaptainAgent (`WW-AG` n=126, `TE-Cap` n=85)

| Arm | W | λ | Selector | Ep | Val AUROC | ww_ag LD / PD / FEP | te_cap LD / PD / FEP | IntHijack LD | StepAUC | delayed_t+1 LD | VRAM / Min |
| --- | - | - | --- | -- | --------- | --- | --- | --- | --- | --- | --- |
| `cap_v24_causal_sm10` | 0 | 0.0 | `val_auroc` | ep3.0 | 0.63835 | 23.8% / 25.4% / 25.4% | 17.6% / 16.5% / 22.4% | 47.2% / 13.0% | 0.724 / 0.845 | 2.8% / 5.0% | 62.47G / 344.82m |
| `cap_v24_causal_sm10` | 0 | 0.0 | `val_int_trim3_auroc` | ep2.5 | 0.63729 | 23.0% / 25.4% / 24.6% | 17.6% / 17.6% / 20.0% | 50.5% / 14.3% | 0.729 / 0.849 | 2.8% / 5.0% | 62.47G / 344.82m |
| `cap_v24_causal_sm10` | 0 | 0.0 | `oracle_ld` | ep1.5 | 0.62265 | 23.0% / 25.4% / 24.6% | 22.4% / 21.2% / 21.2% | 41.8% / 10.4% | 0.711 / 0.818 | 2.8% / 10.0% | 62.47G / 344.82m |
| `cap_v24_causal_sm10_pref25` | 0 | 0.25 | `val_auroc` | ep2.5 | 0.62806 | 23.8% / 25.4% / 26.2% | 21.2% / 21.2% / 23.5% | 41.8% / 9.1% | 0.760 / 0.895 | 2.8% / 10.0% | 62.93G / 364.71m |
| `cap_v24_causal_sm10_pref25` | 0 | 0.25 | `val_int_trim3_auroc` | ep2.5 | 0.62806 | 23.8% / 25.4% / 26.2% | 21.2% / 21.2% / 23.5% | 41.8% / 9.1% | 0.760 / 0.895 | 2.8% / 10.0% | 62.93G / 364.71m |
| `cap_v24_causal_sm10_pref25` | 0 | 0.25 | `oracle_ld` | ep2.5 | 0.62806 | 23.8% / 25.4% / 26.2% | 21.2% / 21.2% / 23.5% | 41.8% / 9.1% | 0.760 / 0.895 | 2.8% / 10.0% | 62.93G / 364.71m |
| `cap_v24_lookw2_sm10` | 2 | 0.0 | `val_auroc` | ep2.0 | 0.63673 | 19.8% / 19.8% / 17.5% | 21.2% / 18.8% / 23.5% | 36.3% / 10.4% | 0.628 / 0.846 | 8.3% / 5.0% | 62.48G / 343.34m |
| `cap_v24_lookw2_sm10` | 2 | 0.0 | `val_int_trim3_auroc` | ep2.5 | 0.63446 | 18.2% / 22.2% / 21.4% | 20.0% / 15.3% / 20.0% | 40.7% / 15.6% | 0.665 / 0.888 | 2.8% / 10.0% | 62.48G / 343.34m |
| `cap_v24_lookw2_sm10` | 2 | 0.0 | `oracle_ld` | ep1.0 | 0.61733 | 18.2% / 20.6% / 19.8% | 25.9% / 23.5% / 24.7% | 44.0% / 6.5% | 0.697 / 0.856 | 2.8% / 15.0% | 62.48G / 343.34m |
| `cap_v24_lookw2_sm10_pref25` | 2 | 0.25 | `val_auroc` | ep3.0 | 0.61712 | 22.2% / 23.0% / 23.0% | 22.4% / 15.3% / 20.0% | 38.5% / 5.2% | 0.692 / 0.808 | 5.6% / 15.0% | 62.94G / 370.51m |
| `cap_v24_lookw2_sm10_pref25` | 2 | 0.25 | `val_int_trim3_auroc` | ep2.5 | 0.61663 | 22.2% / 23.8% / 21.4% | 21.2% / 17.6% / 20.0% | 39.6% / 5.2% | 0.716 / 0.833 | 5.6% / 10.0% | 62.94G / 370.51m |
| `cap_v24_lookw2_sm10_pref25` | 2 | 0.25 | `oracle_ld` | ep1.0 | 0.59322 | 21.4% / 20.6% / 19.8% | 24.7% / 24.7% / 17.6% | 35.2% / 1.3% | 0.709 / 0.840 | 5.6% / 15.0% | 62.94G / 370.51m |

### `captain` 2×2 Factorial Effects (pp on 2-benchmark mean)

- `val_auroc`: Lookahead-W2 main = `-0.22 pp` LD (`-3.36 pp` FEP), Pref25 main = `+1.77 pp` LD (`+1.00 pp` FEP), interaction = `+0.01 pp` LD.
- `val_int_trim3_auroc`: Lookahead-W2 main = `-1.00 pp` LD (`-2.86 pp` FEP), Pref25 main = `+2.37 pp` LD (`+1.28 pp` FEP), interaction = `+0.41 pp` LD.
- `oracle_ld`: Lookahead-W2 main = `-0.02 pp` LD (`-3.36 pp` FEP), Pref25 main = `+0.41 pp` LD (`-0.78 pp` FEP), interaction = `+1.19 pp` LD.

## Val-to-OOD Spearman Correlations

- `m1` `mean_ld_top1`: `{'val_auroc': 0.7026, 'val_pair_acc': 0.6322, 'val_prefix_pair_acc': 0.6329, 'val_interior_auroc': 0.7885, 'val_int_trim3_auroc': 0.5463, 'val_softmin_k05_auroc': 0.7225}`
- `m1` `mean_fep_top1`: `{'val_auroc': 0.9131, 'val_pair_acc': 0.9197, 'val_prefix_pair_acc': 0.467, 'val_interior_auroc': 0.6447, 'val_int_trim3_auroc': 0.363, 'val_softmin_k05_auroc': 0.8889}`
- `captain` `mean_ld_top1`: `{'val_auroc': -0.0605, 'val_pair_acc': -0.0141, 'val_prefix_pair_acc': 0.1978, 'val_interior_auroc': -0.1035, 'val_int_trim3_auroc': -0.2141, 'val_softmin_k05_auroc': -0.0944}`
- `captain` `mean_fep_top1`: `{'val_auroc': 0.7118, 'val_pair_acc': 0.7291, 'val_prefix_pair_acc': 0.4975, 'val_interior_auroc': 0.422, 'val_int_trim3_auroc': 0.4542, 'val_softmin_k05_auroc': 0.6435}`

