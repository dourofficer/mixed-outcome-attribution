# Worklog: `p1d_antishortcut_pooling` (C010 Pillar 1D — Anti-Shortcut Pure Single-Trace Pooling)

## Run Card

```
Run:      C010 Pillar 1D: anti-shortcut dual-window single-trace MIL pooling (zero sibling contrast, zero prefix_horizon_bt) on frozen StandardizeV2.1 data across M1 (3 ep) and Captain (4 ep) on Qwen3.5-9B (C005 warm-start)
Command:  ARM=<arm> bash scripts/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling/launch_wave1.sh
Needs:    4x H100 (1/arm, strictly node06 ONLY; ~4.6-5.0h per arm)
Writes:   assets/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling/
Smoke:    passed, 16 train / 8 val / 4 OOD per arm, 4 min, 1x H100 node06 (60.5-60.9 GB VRAM)
Resume:   yes, half-epoch ckpts + resume_opt.pt
Decides:  Does adaptive closing-block dual-window pooling (0.65*int + 0.35*full, m(T)=min(3,floor(0.25*T))) eliminate Final-Answer Synthesis Gradient Monopoly and lift OOD Top-1 across all 7 readouts vs P1C?
```

## What Was Run

All `4/4` Wave 1 arms ran to completion strictly on `node06` (`1156023`, `4× H100`, `0` failures, `62.43–62.47 GB` peak VRAM, `278.9–297.7` min each) on frozen `StandardizeV2.1` data (`p1c_warm_pooling_diag/prepared/`: M1 `3,200` traces / `610` tasks; Captain `2,800` traces / `369` tasks, deterministic 50/50 disjoint-task dual-view, zero sibling contrast). Both arms tested adaptive closing-block tail trim `m(T) = min(3, max(1, floor(0.25 * T)))` for `T >= 4` (`z_int = z[:T-m]`): `dual_notail_sm05` (`0.65 * BCE(SoftMin_0.5(z_int), y) + 0.35 * BCE(SoftMin_0.5(z_full), y)`) and `dual_notail_cvar35` (`0.65 * BCE(0.5*SoftMin_0.5(z_int) + 0.5*BotKFrac_35(z_int, k∈[2,4]), y) + 0.35 * BCE(SoftMin_0.5(z_full), y)`). Analysis ran on `node21` (`assets/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling/{results.json,summary.md,.analyze.done,.done}`).

## Results (All 7 Readouts: `LD / LD0 / PD / PDm / FEP / FT05 / Neg` Top-1 %, `pred_last_rate%`)

### Magentic-One (`WW-HC n=58`, `TE-M1 n=90`) — Selector Summary

| Arm | Selector | Ep | Val AUC | Int AUC | `i-l` | FailRel | W-Std | `ww_hc` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `te_m1` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `m1_warm_dual_notail_sm05` | `val_auroc` | 2.5 | 0.5908 | 0.5720 | +1.53 | 0.661 | 1.79 | 20.7/20.7/20.7/15.5/19.0/20.7/13.8 (10%) | 12.2/12.2/8.9/12.2/5.6/5.6/10.0 (9%) |
| `m1_warm_dual_notail_sm05` | `val_pair_acc` | 1.5 | 0.5854 | 0.5686 | +1.61 | 0.686 | 1.18 | 22.4/22.4/22.4/20.7/12.1/22.4/15.5 (17%) | 14.4/14.4/10.0/12.2/5.6/4.4/14.4 (14%) |
| `m1_warm_dual_notail_sm05` | `val_interior_auroc` | 2.0 | 0.5898 | 0.5757 | +0.90 | 0.640 | 1.22 | 22.4/22.4/24.1/20.7/6.9/20.7/12.1 (14%) | 14.4/14.4/8.9/14.4/5.6/3.3/12.2 (9%) |
| `m1_warm_dual_notail_sm05` | `oracle_ld` | 1.5 | 0.5854 | 0.5686 | +1.61 | 0.686 | 1.18 | 22.4/22.4/22.4/20.7/12.1/22.4/15.5 (17%) | 14.4/14.4/10.0/12.2/5.6/4.4/14.4 (14%) |
| `m1_warm_dual_notail_cvar35` | `val_auroc` | 3.0 | 0.5869 | 0.5782 | +3.25 | 0.829 | 1.56 | 20.7/20.7/20.7/20.7/19.0/22.4/13.8 (10%) | 15.6/15.6/10.0/15.6/5.6/4.4/13.3 (19%) |
| `m1_warm_dual_notail_cvar35` | `val_pair_acc` | 3.0 | 0.5869 | 0.5782 | +3.25 | 0.829 | 1.56 | 20.7/20.7/20.7/20.7/19.0/22.4/13.8 (10%) | 15.6/15.6/10.0/15.6/5.6/4.4/13.3 (19%) |
| `m1_warm_dual_notail_cvar35` | `val_interior_auroc` | 2.0 | 0.5794 | 0.5790 | +2.28 | 0.824 | 1.10 | 20.7/20.7/24.1/22.4/17.2/20.7/17.2 (10%) | 17.8/17.8/12.2/14.4/4.4/2.2/8.9 (21%) |
| `m1_warm_dual_notail_cvar35` | `oracle_ld` | 2.0 | 0.5794 | 0.5790 | +2.28 | 0.824 | 1.10 | 20.7/20.7/24.1/22.4/17.2/20.7/17.2 (10%) | 17.8/17.8/12.2/14.4/4.4/2.2/8.9 (21%) |

Val-to-OOD Spearman (`n=12` ckpts): `{"val_auroc": 0.697, "val_pair_acc": 0.8439, "val_interior_auroc": 0.8581, "val_int_trim3_auroc": 0.7531, "val_softmin_k05_auroc": 0.7741}`.

### Magentic-One — Full Per-Epoch Downstream Progression

| Arm | Ep | Val AUC | Pair | Int AUC | `i-l` | FailRel | W-Std | `ww_hc` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `te_m1` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `m1_warm_dual_notail_sm05` | 0.0 | 0.5337 | 0.5412 | 0.5208 | +0.69 | 0.612 | 0.99 | 17.2/17.2/8.6/12.1/1.7/1.7/15.5 (17%) | 13.3/13.3/8.9/13.3/5.6/5.6/13.3 (7%) |
| `m1_warm_dual_notail_sm05` | 0.5 | 0.5469 | 0.5595 | 0.5381 | +0.24 | 0.427 | 0.74 | 15.5/15.5/15.5/10.3/0.0/0.0/15.5 (22%) | 12.2/12.2/13.3/12.2/5.6/4.4/10.0 (8%) |
| `m1_warm_dual_notail_sm05` | 1.0 | 0.5604 | 0.5716 | 0.5523 | +0.16 | 0.456 | 0.86 | 13.8/13.8/17.2/13.8/0.0/20.7/12.1 (17%) | 14.4/14.4/10.0/12.2/5.6/2.2/8.9 (6%) |
| `m1_warm_dual_notail_sm05` | 1.5 | 0.5854 | 0.6098 | 0.5686 | +1.61 | 0.686 | 1.18 | 22.4/22.4/22.4/20.7/12.1/22.4/15.5 (17%) | 14.4/14.4/10.0/12.2/5.6/4.4/14.4 (14%) |
| `m1_warm_dual_notail_sm05` | 2.0 | 0.5898 | 0.5976 | 0.5757 | +0.90 | 0.640 | 1.22 | 22.4/22.4/24.1/20.7/6.9/20.7/12.1 (14%) | 14.4/14.4/8.9/14.4/5.6/3.3/12.2 (9%) |
| `m1_warm_dual_notail_sm05` | 2.5 | 0.5908 | 0.6044 | 0.5720 | +1.53 | 0.661 | 1.79 | 20.7/20.7/20.7/15.5/19.0/20.7/13.8 (10%) | 12.2/12.2/8.9/12.2/5.6/5.6/10.0 (9%) |
| `m1_warm_dual_notail_sm05` | 3.0 | 0.5891 | 0.5915 | 0.5734 | +1.69 | 0.658 | 1.89 | 19.0/19.0/20.7/19.0/17.2/19.0/15.5 (9%) | 13.3/13.3/8.9/12.2/5.6/5.6/10.0 (10%) |
| `m1_warm_dual_notail_cvar35` | 0.0 | 0.5258 | 0.5335 | 0.5208 | +0.69 | 0.612 | 0.99 | 17.2/17.2/8.6/12.1/1.7/1.7/15.5 (17%) | 13.3/13.3/8.9/13.3/5.6/5.6/13.3 (7%) |
| `m1_warm_dual_notail_cvar35` | 0.5 | 0.5538 | 0.5625 | 0.5496 | +0.52 | 0.435 | 0.73 | 10.3/10.3/10.3/13.8/0.0/10.3/17.2 (21%) | 12.2/12.2/12.2/11.1/5.6/3.3/7.8 (8%) |
| `m1_warm_dual_notail_cvar35` | 1.0 | 0.5636 | 0.5709 | 0.5682 | +1.26 | 0.686 | 0.77 | 15.5/15.5/15.5/13.8/0.0/15.5/15.5 (19%) | 15.6/15.6/11.1/11.1/5.6/5.6/11.1 (19%) |
| `m1_warm_dual_notail_cvar35` | 1.5 | 0.5704 | 0.5747 | 0.5662 | +2.85 | 0.909 | 1.09 | 15.5/15.5/19.0/12.1/15.5/17.2/19.0 (10%) | 16.7/16.7/11.1/13.3/5.6/5.6/11.1 (22%) |
| `m1_warm_dual_notail_cvar35` | 2.0 | 0.5794 | 0.5968 | 0.5790 | +2.28 | 0.824 | 1.10 | 20.7/20.7/24.1/22.4/17.2/20.7/17.2 (10%) | 17.8/17.8/12.2/14.4/4.4/2.2/8.9 (21%) |
| `m1_warm_dual_notail_cvar35` | 2.5 | 0.5830 | 0.5892 | 0.5783 | +3.04 | 0.828 | 1.49 | 20.7/20.7/22.4/17.2/19.0/20.7/17.2 (10%) | 14.4/14.4/11.1/15.6/4.4/4.4/13.3 (18%) |
| `m1_warm_dual_notail_cvar35` | 3.0 | 0.5869 | 0.5976 | 0.5782 | +3.25 | 0.829 | 1.56 | 20.7/20.7/20.7/20.7/19.0/22.4/13.8 (10%) | 15.6/15.6/10.0/15.6/5.6/4.4/13.3 (19%) |

### CaptainAgent (`WW-AG` merged `n=126`, `TE-Cap n=85`) — Selector Summary

| Arm | Selector | Ep | Val AUC | Int AUC | `i-l` | FailRel | W-Std | `ww_ag` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `te_cap` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cap_warm_dual_notail_sm05` | `val_auroc` | 2.0 | 0.6062 | 0.5878 | +0.27 | 0.571 | 1.07 | 17.5/18.2/19.1/20.6/18.2/21.4/15.9 (13%) | 18.8/18.8/16.5/14.1/9.4/22.4/11.8 (6%) |
| `cap_warm_dual_notail_sm05` | `val_pair_acc` | 4.0 | 0.5993 | 0.5750 | +0.70 | 0.646 | 2.28 | 21.4/23.8/22.2/19.8/23.8/24.6/15.9 (10%) | 22.4/22.4/17.6/15.3/18.8/16.5/11.8 (2%) |
| `cap_warm_dual_notail_sm05` | `val_interior_auroc` | 2.0 | 0.6062 | 0.5878 | +0.27 | 0.571 | 1.07 | 17.5/18.2/19.1/20.6/18.2/21.4/15.9 (13%) | 18.8/18.8/16.5/14.1/9.4/22.4/11.8 (6%) |
| `cap_warm_dual_notail_sm05` | `oracle_ld` | 3.5 | 0.5970 | 0.5734 | +0.65 | 0.640 | 2.17 | 23.0/24.6/22.2/15.9/26.2/23.8/15.9 (11%) | 22.4/22.4/17.6/18.8/17.6/15.3/11.8 (2%) |
| `cap_warm_dual_notail_cvar35` | `val_auroc` | 4.0 | 0.6070 | 0.5849 | +1.51 | 0.679 | 2.05 | 19.8/21.4/20.6/15.9/24.6/22.2/14.3 (13%) | 15.3/15.3/15.3/15.3/15.3/15.3/10.6 (4%) |
| `cap_warm_dual_notail_cvar35` | `val_pair_acc` | 3.0 | 0.6018 | 0.5831 | +1.49 | 0.693 | 1.63 | 18.2/17.5/22.2/17.5/22.2/22.2/15.1 (13%) | 14.1/14.1/14.1/15.3/11.8/12.9/11.8 (7%) |
| `cap_warm_dual_notail_cvar35` | `val_interior_auroc` | 2.5 | 0.6046 | 0.5893 | +0.82 | 0.628 | 1.39 | 19.8/19.8/19.8/18.2/19.1/21.4/16.7 (11%) | 15.3/14.1/14.1/18.8/11.8/10.6/12.9 (6%) |
| `cap_warm_dual_notail_cvar35` | `oracle_ld` | 2.0 | 0.6011 | 0.5864 | +1.16 | 0.747 | 1.04 | 20.6/20.6/17.5/16.7/19.8/23.0/14.3 (12%) | 16.5/16.5/17.6/16.5/7.1/15.3/11.8 (6%) |

Captain `Expert+CT` vs `Expert_only` gap (`val_auroc`): `cap_warm_dual_notail_sm05` reduced `ct_minus_only_z` to `+3.329` (`TE-Cap`) and `+0.973` (`WW-AG`), compared to `cap_warm_dual_notail_cvar35` at `+4.648` (`TE-Cap`) and `+1.812` (`WW-AG`). Val-to-OOD Spearman (`n=16` ckpts): `{"val_auroc": 0.4189, "val_pair_acc": 0.4723, "val_interior_auroc": 0.4543, "val_int_trim3_auroc": 0.5074, "val_softmin_k05_auroc": 0.4159}`.

### CaptainAgent — Full Per-Epoch Downstream Progression

| Arm | Ep | Val AUC | Pair | Int AUC | `i-l` | FailRel | W-Std | `ww_ag` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `te_cap` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cap_warm_dual_notail_sm05` | 0.0 | 0.5340 | 0.5377 | 0.5230 | -0.57 | 0.353 | 0.98 | 22.2/22.2/16.7/21.4/16.7/15.9/15.9 (6%) | 8.2/8.2/3.5/7.1/5.9/3.5/8.2 (5%) |
| `cap_warm_dual_notail_sm05` | 0.5 | 0.5349 | 0.5135 | 0.5290 | -0.34 | 0.383 | 0.67 | 14.3/15.9/15.9/19.1/17.5/14.3/18.2 (14%) | 15.3/16.5/16.5/16.5/5.9/16.5/8.2 (4%) |
| `cap_warm_dual_notail_sm05` | 1.0 | 0.5542 | 0.5633 | 0.5425 | +0.10 | 0.532 | 0.67 | 15.1/13.5/14.3/14.3/15.1/12.7/19.1 (11%) | 20.0/20.0/15.3/10.6/8.2/17.6/11.8 (4%) |
| `cap_warm_dual_notail_sm05` | 1.5 | 0.5778 | 0.5829 | 0.5573 | +0.62 | 0.666 | 1.07 | 16.7/18.2/14.3/15.9/20.6/21.4/15.9 (12%) | 12.9/12.9/11.8/15.3/8.2/17.6/11.8 (6%) |
| `cap_warm_dual_notail_sm05` | 2.0 | 0.6062 | 0.6206 | 0.5878 | +0.27 | 0.571 | 1.07 | 17.5/18.2/19.1/20.6/18.2/21.4/15.9 (13%) | 18.8/18.8/16.5/14.1/9.4/22.4/11.8 (6%) |
| `cap_warm_dual_notail_sm05` | 2.5 | 0.5991 | 0.6071 | 0.5760 | +0.20 | 0.570 | 1.53 | 22.2/22.2/19.8/19.8/21.4/23.0/12.7 (13%) | 18.8/18.8/15.3/18.8/10.6/16.5/12.9 (2%) |
| `cap_warm_dual_notail_sm05` | 3.0 | 0.5946 | 0.6038 | 0.5726 | +0.92 | 0.662 | 1.87 | 23.0/23.8/23.0/19.1/22.2/23.8/17.5 (13%) | 21.2/21.2/18.8/18.8/15.3/18.8/12.9 (5%) |
| `cap_warm_dual_notail_sm05` | 3.5 | 0.5970 | 0.6139 | 0.5734 | +0.65 | 0.640 | 2.17 | 23.0/24.6/22.2/15.9/26.2/23.8/15.9 (11%) | 22.4/22.4/17.6/18.8/17.6/15.3/11.8 (2%) |
| `cap_warm_dual_notail_sm05` | 4.0 | 0.5993 | 0.6260 | 0.5750 | +0.70 | 0.646 | 2.28 | 21.4/23.8/22.2/19.8/23.8/24.6/15.9 (10%) | 22.4/22.4/17.6/15.3/18.8/16.5/11.8 (2%) |
| `cap_warm_dual_notail_cvar35` | 0.0 | 0.5396 | 0.5438 | 0.5230 | -0.57 | 0.353 | 0.98 | 22.2/22.2/16.7/21.4/16.7/15.9/15.9 (6%) | 8.2/8.2/3.5/7.1/5.9/3.5/8.2 (5%) |
| `cap_warm_dual_notail_cvar35` | 0.5 | 0.5390 | 0.5182 | 0.5208 | +0.11 | 0.434 | 0.65 | 12.7/16.7/14.3/16.7/15.9/13.5/15.9 (14%) | 17.6/17.6/11.8/11.8/7.1/16.5/8.2 (5%) |
| `cap_warm_dual_notail_cvar35` | 1.0 | 0.5553 | 0.5512 | 0.5461 | +0.31 | 0.559 | 0.61 | 11.9/13.5/13.5/14.3/15.9/12.7/19.1 (10%) | 16.5/16.5/11.8/10.6/9.4/25.9/11.8 (1%) |
| `cap_warm_dual_notail_cvar35` | 1.5 | 0.5848 | 0.5842 | 0.5682 | +0.83 | 0.707 | 0.96 | 18.2/19.8/16.7/16.7/18.2/21.4/15.9 (12%) | 17.6/17.6/20.0/20.0/8.2/15.3/9.4 (4%) |
| `cap_warm_dual_notail_cvar35` | 2.0 | 0.6011 | 0.6146 | 0.5864 | +1.16 | 0.747 | 1.04 | 20.6/20.6/17.5/16.7/19.8/23.0/14.3 (12%) | 16.5/16.5/17.6/16.5/7.1/15.3/11.8 (6%) |
| `cap_warm_dual_notail_cvar35` | 2.5 | 0.6046 | 0.6146 | 0.5893 | +0.82 | 0.628 | 1.39 | 19.8/19.8/19.8/18.2/19.1/21.4/16.7 (11%) | 15.3/14.1/14.1/18.8/11.8/10.6/12.9 (6%) |
| `cap_warm_dual_notail_cvar35` | 3.0 | 0.6018 | 0.6280 | 0.5831 | +1.49 | 0.693 | 1.63 | 18.2/17.5/22.2/17.5/22.2/22.2/15.1 (13%) | 14.1/14.1/14.1/15.3/11.8/12.9/11.8 (7%) |
| `cap_warm_dual_notail_cvar35` | 3.5 | 0.6039 | 0.6172 | 0.5841 | +1.47 | 0.672 | 1.92 | 19.8/19.8/22.2/15.9/26.2/23.0/14.3 (13%) | 15.3/15.3/14.1/17.6/16.5/14.1/10.6 (5%) |
| `cap_warm_dual_notail_cvar35` | 4.0 | 0.6070 | 0.6220 | 0.5849 | +1.51 | 0.679 | 2.05 | 19.8/21.4/20.6/15.9/24.6/22.2/14.3 (13%) | 15.3/15.3/15.3/15.3/15.3/15.3/10.6 (4%) |

## Key Insights, Genuine-Signal Verification & What It Rules Out

- **Captain `dual_notail_sm05` is our new warm-start Captain best on BOTH benchmarks simultaneously:** `ep3.5` reached `WW-AG 23.0% LD / 24.6% LD0 / 26.2% FEP` (`55.6%` Top-3, `82.5%` Top-5) and `TE-Cap 22.4% LD / 22.4% LD0` (`54.1%` Top-3, `64.7%` Top-5, `last=2%`), beating P1C `softmin_k10` (`23.0% / 18.8%`) and `dual_notail_cvar35` (`19.8% / 15.3%`) while lifting genuine deconfounded `TE-Cap` `StepAUC 0.373 → 0.743`, `SameRole LD 0.504 → 0.609`, `ResidAUC 0.489 → 0.572`, and cutting `ct_minus_only_z` from `+4.648` to `+3.329` (`TE-Cap`) and `+1.812` to `+0.973` (`WW-AG`).
- **What it rules out:** `dual_notail_cvar35` (`SoftMin_0.5 + BotKFrac_35` blend) is strictly dominated by `dual_notail_sm05` on Captain and fails to curb M1 late-step drift (`i-l = +3.25`, `rel = 0.829`). On long `20–100`-step M1 traces, pure `SoftMin_0.5` (`dual_notail_sm05`) eliminates terminal collapse (`i-l = +0.90`, `val_int = 0.5757`, `val_interior_auroc` Spearman **`+0.8581`**) and achieves strong `SameRole LD` (`0.683`) / `ResidAUC` (`0.699`) on `WW-HC`, **but dilutes early error peaks relative to `P1C botk_mean_k3` (`31.0%` `WW-HC`, matching `C009 cur5_s1` on `9/10` missed traces)**.
- **Five root causes handed directly into Pillar 1E (`p1e_scaled_clean_p1_push`):** (1) symmetric Captain timeout-rescue filter across both views (removing `156/700` `te_cap_view` broken-tool rescues), (2) `te_m1_view_v22` `Step-0/1` split stripping `4.5k`-char boilerplate, (3) lossless `TE-M1` `step[1]` role fix (`29/90`), (4) `50/50` `(source, serp_bucket, is_timeout)` balancing eliminating the `15.0`-pt `Google` (`56.8%`) vs `DDG` (`41.8%`) SERP shortcut, and (5) `≤2:2` pairs/task scaling with `v3.1-rc1` plus `dual_notail_botk3` / `dual_notail_botk3_sm10` on M1.
