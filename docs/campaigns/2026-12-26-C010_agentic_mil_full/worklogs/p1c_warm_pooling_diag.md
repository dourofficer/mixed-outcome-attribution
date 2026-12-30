# Worklog: `p1c_warm_pooling_diag` (Pillar 1C — Warm-Start Pure Pooling Diagnostic on `StandardizeV2.1`)

## Run Card

```
Run:      C010 Pillar 1C — post-audit StandardizeV2.1 (fixed 50/50 disjoint-task dual-view, M1 Updated Ledger, Captain canonical Expert+CT merge) + C005 warm-start pure pooling sweep (softmin_k05, softmin_k10, botk_mean_k3, botk_frac_20) x 2 systems (M1 N=3,200, Captain N=2,800), zero sibling contrast
Command:  ARM=<arm> bash scripts/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/launch_3ep.sh && STAGE=analyze bash scripts/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/script.sh
Needs:    4x H100 (node06 ONLY, two 2-Cap + 2-M1 waves), ~3.5h/arm Captain / ~4.9h/arm M1 for 3 epochs
Writes:   assets/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/{prepared,arms,results.json,summary.md}
Smoke:    passed, 16 train / 8 val / 4 OOD (1 GPU, 60.0 GB VRAM, zero P0 audit violations)
Resume:   partial (half-epoch ckpt + optimizer resume, plus 3x ENFILE auto-retry)
Decides:  Compares warm-start pure pooling objectives on clean StandardizeV2.1 data and isolates remaining single-trace shortcuts/traps for Pillar 1D
```

## What Was Run

- Applied all 5 P0/P1 independent audit fixes in `StandardizeV2.1` ([standardize_v21.py](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/src/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/standardize_v21.py), [prepare_p1c.py](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/src/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/prepare_p1c.py)): exact `50/50` disjoint-task fixed dual-view on M1 (`N=3,200`, `1,600 ww_hc_view` w/ `20,410` interleaved `Updated Ledger:\n` steps + `1,600 te_m1_view`, `610` mixed tasks) and Captain (`N=2,800`, `1,400 ww_ag_view_merged` w/ `5,777` merged CT steps, `0` phantom rescues, `0` multi-GC restarts + `1,400 te_cap_view` cleaned of `140` corrupted `Orchestrator` CT blocks & `32` orphaned `Select next speaker: Computer_terminal` turns, `369` mixed tasks), plus canonical `Expert+CT` merging on `WW-AG` eval (`eval_ww_ag_merged.jsonl`, `n=126`, `ww_ag_14`/`ww_ag_59` strictly counted as misses, standalone `TERMINATE` untouched).
- Trained all `8/8` arms from C005 math Soft-Min warm-start (`lr_lora=2e-5, lr_head=1e-4, bs=16, 3 epochs, max_grad_norm=1.0, weight_decay=0.05, pass_var=0, logit_l2=0`, zero sibling contrast) strictly on `node06` (`4× H100`, Slurm `1156023`, `62.4–62.5 GB` peak VRAM, `207.7–212.9 min` Cap / `295.6–296.8 min` M1, `8/8` `.done`, `0` failures).
- Ran `STAGE=analyze` on `node21` into [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/results.json) and [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/summary.md), alongside persisted Wave 1 per-trace forensics (`p1c_wave1_forensics.json`).

## Results (All 7 Readouts: `LD / LD0 / PD / PDm / FEP / FT05 / Neg`, Top-1 %)

### Magentic-One (`WW-HC n=58`, `TE-M1 n=90`)

| Arm | Selector | Ep | Val AUC | Pair | Int AUC | i-l | W-Std | `ww_hc` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `te_m1` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `m1_warm_softmin_k05` | `val_auroc` | 2.0 | 0.6353 | 0.646 | 0.5711 | +3.75 | 1.76 | 24.1/24.1/27.6/15.5/24.1/27.6/19.0 (14%) | 16.7/16.7/10.0/13.3/4.4/5.6/8.9 (26%) |
| `m1_warm_softmin_k05` | `val_interior_auroc` | 1.5 | 0.6325 | 0.659 | 0.5737 | +4.05 | 1.66 | 20.7/20.7/27.6/19.0/25.9/24.1/20.7 (12%) | 15.6/15.6/11.1/13.3/4.4/5.6/11.1 (27%) |
| `m1_warm_softmin_k10` | `val_auroc` | 3.0 | 0.6552 | 0.665 | 0.5585 | +4.85 | 2.32 | 22.4/22.4/19.0/15.5/24.1/22.4/15.5 (16%) | 16.7/16.7/15.6/11.1/5.6/7.8/12.2 (20%) |
| `m1_warm_softmin_k10` | `val_interior_auroc` | 2.0 | 0.6492 | 0.659 | 0.5643 | +3.47 | 1.68 | 25.9/25.9/24.1/24.1/22.4/22.4/17.2 (12%) | 16.7/16.7/13.3/13.3/3.3/6.7/8.9 (17%) |
| `m1_warm_botk_mean_k3` | `val_auroc` / `val_int` | 3.0 | 0.6375 | 0.640 | 0.5482 | +3.20 | 1.34 | **27.6/27.6/29.3**/24.1/20.7/20.7/24.1 (19%) | 12.2/12.2/12.2/13.3/6.7/6.7/11.1 (14%) |
| `m1_warm_botk_mean_k3` | `val_pair_acc` / `oracle_ld` | 2.0 | 0.6261 | 0.641 | 0.5290 | +2.79 | 1.19 | **31.0/31.0/29.3**/20.7/19.0/20.7/25.9 (21%) | 15.6/15.6/15.6/15.6/7.8/7.8/10.0 (20%) |
| `m1_warm_botk_frac_20` | `val_auroc` | 3.0 | 0.6468 | 0.650 | 0.5489 | +3.98 | 1.77 | 22.4/22.4/19.0/13.8/24.1/20.7/17.2 (14%) | 14.4/14.4/16.7/17.8/6.7/8.9/12.2 (31%) |
| `m1_warm_botk_frac_20` | `val_interior_auroc` | 1.5 | 0.6308 | 0.633 | 0.5639 | +3.21 | 1.23 | 19.0/19.0/22.4/6.9/19.0/19.0/19.0 (22%) | **17.8/17.8**/14.4/15.6/6.7/15.6/11.1 (30%) |

- `LD` Top-1 / Top-3 / Top-5 at `best_val_auroc`: `m1_warm_softmin_k05` `WW-HC 24.1/41.4/51.7` (`maxIdx=12: 14%`), `TE-M1 16.7/28.9/38.9` (`maxIdx=3: 14%`); `m1_warm_softmin_k10` `WW-HC 22.4/46.6/53.4` (`maxIdx=8: 14%`), `TE-M1 16.7/26.7/36.7` (`maxIdx=3: 20%`); `m1_warm_botk_mean_k3` `WW-HC 27.6/43.1/50.0` (`maxIdx=4: 43%`), `TE-M1 12.2/30.0/42.2` (`maxIdx=3: 39%`); `m1_warm_botk_frac_20` `WW-HC 22.4/44.8/50.0` (`maxIdx=8: 12%`), `TE-M1 14.4/28.9/35.6` (`maxIdx=3: 11%`).
- Val-to-OOD Spearman (`n=24` ckpts): `val_auroc = +0.5680`, `val_pair_acc = +0.5233`, `val_softmin_k05_auroc = +0.3734`, `val_interior_auroc = +0.2268`.

### CaptainAgent (`WW-AG` merged `n=126`, `TE-Cap n=85`)

| Arm | Selector | Ep | Val AUC | Pair | Int AUC | i-l | W-Std | `ww_ag` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `te_cap` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cap_warm_softmin_k05` | `val_auroc` / `val_int` | 2.5 | 0.6334 | 0.654 | 0.5947 | +1.31 | 1.59 | 19.1/20.6/19.8/18.2/19.8/23.8/16.7 (13%) | 17.6/17.6/18.8/20.0/15.3/20.0/10.6 (8%) |
| `cap_warm_softmin_k10` | `val_auroc` / `oracle_ld` | 3.0 | 0.6280 | 0.655 | 0.5831 | +1.70 | 1.56 | **23.0/23.8**/18.2/16.7/18.2/22.2/15.9 (11%) | 18.8/18.8/20.0/21.2/20.0/20.0/11.8 (5%) |
| `cap_warm_softmin_k10` | `val_interior_auroc` | 2.0 | 0.6200 | 0.625 | 0.5839 | +0.94 | 1.14 | 18.2/18.2/15.9/15.1/17.5/18.2/15.1 (11%) | 16.5/16.5/21.2/20.0/17.6/21.2/12.9 (5%) |
| `cap_warm_botk_mean_k3` | `val_auroc` | 2.5 | 0.6191 | 0.620 | 0.5739 | +0.99 | 1.18 | 19.8/15.9/14.3/15.1/17.5/14.3/16.7 (13%) | 14.1/14.1/15.3/16.5/20.0/17.6/15.3 (2%) |
| `cap_warm_botk_mean_k3` | `val_interior_auroc` | 3.0 | 0.6191 | 0.633 | 0.5753 | +1.45 | 1.33 | 19.8/16.7/12.7/15.1/16.7/16.7/17.5 (13%) | 15.3/15.3/16.5/15.3/21.2/17.6/14.1 (4%) |
| `cap_warm_botk_frac_20` | `val_auroc` / `val_int` | 3.0 | 0.6300 | 0.637 | 0.5884 | +1.59 | 1.53 | 22.2/23.0/14.3/14.3/16.7/19.1/17.5 (14%) | 17.6/17.6/17.6/20.0/20.0/16.5/11.8 (4%) |
| `cap_warm_botk_frac_20` | `oracle_ld` | 2.5 | 0.6280 | 0.631 | 0.5819 | +1.20 | 1.39 | 21.4/20.6/13.5/15.9/15.9/18.2/18.2 (14%) | 18.8/18.8/18.8/**22.4**/20.0/20.0/15.3 (4%) |

- `LD` Top-1 / Top-3 / Top-5 at `best_val_auroc`: `cap_warm_softmin_k05` `WW-AG 19.1/50.8/76.2`, `TE-Cap 17.6/42.4/57.6`; `cap_warm_softmin_k10` `WW-AG 23.0/53.2/76.2`, `TE-Cap 18.8/41.2/58.8`; `cap_warm_botk_mean_k3` `WW-AG 19.8/49.2/73.8`, `TE-Cap 14.1/45.9/61.2`; `cap_warm_botk_frac_20` `WW-AG 22.2/51.6/74.6`, `TE-Cap 17.6/40.0/57.6`.
- Val-to-OOD Spearman (`n=24` ckpts): `val_pair_acc = +0.5872`, `val_auroc = +0.5821`, `val_interior_auroc = +0.5612`, `val_softmin_k05_auroc = +0.5499`.

## Insight (Including Sober Caveats)

- **Large legitimate gain on `WW-HC` and `WW-AG` from `StandardizeV2.1` + warm-start (pure pooling, zero sibling contrast):**
  - On `WW-HC` (`n=58`), `StandardizeV2.1` (`Updated Ledger` parity) + warm-start lifted `LD` from `8.6–15.5%` (P1B cold-start) to `22.4–27.6%` at `best_val_auroc` across all 4 arms—with **`m1_warm_botk_mean_k3`** reaching **`27.6%` `LD` / `29.3%` `PD` at `best_val_auroc` (`ep3.0`)** and **`31.0%` `LD` / `29.3%` `PD` at `best_val_pair_acc` (`ep2.0`)**, 1 trace shy of the `≥32%` target. *Sober caveat:* `m1_warm_botk_mean_k3` still concentrated `43%` of `WW-HC` predictions on Step 4 (`maxIdx=4: 43%`) and `39%` of `TE-M1` predictions on Step 3 (`maxIdx=3: 39%`), whereas Soft-Min (`k05`/`k10`) and `botk_frac_20` spread predictions cleanly (`maxIdx <= 12–20%`). Thus part of `k=3`'s `WW-HC` lead reflects an early-observation-step bias that simultaneously hurts `TE-M1` (`12.2%` `LD` vs `16.7%`).
  - On `WW-AG` (`n=126`, canonical `Expert+CT` merged), eliminating the `67.5%` CT hijack and `756` phantom rescues lifted `LD` `+15–18 pts` over raw unmerged P1B (`4.8–7.1%` → **`23.0%` `LD` / `23.8%` `LD0` on `cap_warm_softmin_k10` @ `best_val ep3.0`**, `53.2%` Top-3, `76.2%` Top-5, `50.8%` `Within±1`; `22.2%` `LD` / `23.0%` `LD0` on `cap_warm_botk_frac_20` @ `ep3.0`). *Sober caveat:* `23.0%` is still `22 pts` below the `≥45%` target, and `ww_ag_view_merged` contains only `197` unique clean tasks (`val_bce` rose `0.698 → 0.805` by `ep2.5`).
- **Unified forensic diagnosis — Final-Answer Synthesis Gradient Monopoly (why `TE-M1` stayed `12–18%` and `TE-Cap` regressed below P1B `23.5%`):**
  - On **M1**, both `κ=0.5` and `κ=1.0` (and `botk_frac_20`) converged to the same late-step attractor (`fail_min_relpos → 0.85–0.92`, `i-l → +3.5 to +4.9`, `TE-M1 pred_last → 17–31%`), starving early interior root-cause steps (`median gt_relpos = 0.34–0.43`).
  - On **Captain**, merging `ww_ag_view_merged` + C005 warm-start induced a `-4.6` global logit penalty against `Expert_only` prose turns (`mean_z = -2.67 to -3.31` vs `Expert+CT +1.90` on `TE-Cap` at `ep3.0`), because closing answer summaries (`step[T-1]` in `ww_ag_view_merged`, `step[T-3..T-1]` in `te_cap_view`) are `Expert_only` turns—causing `Expert_only` to hijack **`77/85` (`90.6%`) of `TE-Cap`** and **`95/126` (`75.4%`) of `WW-AG`** `LD` predictions (`TE-Cap` dropped to `17.6–18.8%` `LD` vs P1B cold-start `23.5%`). This is compounded by `te_cap_view` still retaining `156/700` (`22.3%`) `is_timeout=True, y=1` parametric-rescue passes pushing failing `Expert+CT` turns positive.

## What It Rules Out

- **Rules out `κ`-annealing (`0.5 → 1.0`) as a standalone fix for late-step drift:** Both fixed `κ=0.5` and `κ=1.0` collapsed to the identical late-step equilibrium on M1 (`fail_min_relpos = 0.85–0.92`, `i-l = +3.5 to +4.9`) and behaved nearly identically on Captain (`i-l = +1.31 vs +1.70`).
- **Rules out relying on fixed `botk_mean_k3` without checking `maxIdx` concentration:** While `m1_warm_botk_mean_k3` hit `27.6–31.0%` on `WW-HC`, it reintroduced a heavy Step-4/Step-3 spike (`43% / 39%`) and diluted short 5-step `WW-AG` traces (`19.8%` vs `23.0%`).
- **Rules out blaming `StandardizeV2.1` merging for Captain's `TE-Cap` dip:** `TE-Cap` itself wasn't changed by `WW-AG` merging; the dip came from cross-view `Expert_only` closing-synthesis depression (`-4.6` gap) and un-filtered `te_cap_view` timeout rescues (`156/700` `y=1`).

## What It Means for C010

Pillar 1C delivered clean, collapse-bounded gains on `WW-HC` (`22.4–31.0%`) and `WW-AG` (`19.1–23.8%`) while proving that pure single-trace pooling over the *full* trace still hits a structural **Final-Answer Synthesis Gradient Monopoly** (plus `te_cap_view`'s `156` timeout-rescue false passes and Captain's `369`-task ceiling). This directly drives **Pillar 1D** (`p1d_antishortcut_pooling`, running now across `4× H100` on `node06`): adaptive tail-trimmed dual-window pooling (`dual_notail_sm05` and `dual_notail_cvar35` w/ `k∈[2,4]`) on exact frozen `StandardizeV2.1`, with symmetric `te_cap_view` timeout-rescue filtering queued as the next clean data lever if the `Expert+CT` vs `Expert_only` gap persists.

## 2026-12-29 — Per-Epoch Downstream Progression (`ep0.0` to `ep3.0`, All 7 Readouts)

Per [RESEARCHER]'s request, all half-epoch checkpoints are reported below (validation selection is provisional while selection metrics remain under review; [analyze_p1c.py](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/src/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/analyze_p1c.py) and [analyze_p1d.py](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/src/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling/analyze_p1d.py) now emit these tables automatically in `summary.md` and `by_epoch` in `results.json`).

### Magentic-One (`WW-HC` / `TE-M1`)

| Arm | Ep | Val AUC | Pair | Int AUC | i-l | W-Std | `ww_hc` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `te_m1` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `m1_warm_softmin_k05` | 0.0 | 0.5398 | 0.5518 | 0.5208 | +0.69 | 0.99 | 17.2/17.2/8.6/12.1/1.7/1.7/15.5 (17%) | 13.3/13.3/8.9/13.3/5.6/5.6/13.3 (7%) |
| `m1_warm_softmin_k05` | 0.5 | 0.5725 | 0.5968 | 0.5502 | +0.61 | 0.77 | 15.5/15.5/17.2/12.1/0.0/1.7/15.5 (22%) | 14.4/14.4/10.0/12.2/5.6/5.6/10.0 (10%) |
| `m1_warm_softmin_k05` | 1.0 | 0.5991 | 0.5983 | 0.5526 | +1.35 | 0.98 | 19.0/19.0/20.7/19.0/6.9/19.0/15.5 (16%) | 16.7/16.7/10.0/11.1/4.4/4.4/12.2 (13%) |
| `m1_warm_softmin_k05` | 1.5 | 0.6325 | 0.6585 | 0.5737 | +4.05 | 1.66 | 20.7/20.7/27.6/19.0/25.9/24.1/20.7 (12%) | 15.6/15.6/11.1/13.3/4.4/5.6/11.1 (27%) |
| `m1_warm_softmin_k05` | 2.0 | 0.6353 | 0.6456 | 0.5711 | +3.75 | 1.76 | 24.1/24.1/27.6/15.5/24.1/27.6/19.0 (14%) | 16.7/16.7/10.0/13.3/4.4/5.6/8.9 (26%) |
| `m1_warm_softmin_k05` | 2.5 | 0.6314 | 0.6456 | 0.5665 | +4.53 | 2.38 | 24.1/24.1/22.4/13.8/27.6/24.1/19.0 (10%) | 13.3/13.3/12.2/12.2/3.3/7.8/10.0 (19%) |
| `m1_warm_softmin_k05` | 3.0 | 0.6345 | 0.6433 | 0.5670 | +5.18 | 2.57 | 24.1/24.1/20.7/15.5/25.9/24.1/17.2 (10%) | 13.3/13.3/11.1/14.4/3.3/5.6/8.9 (21%) |
| `m1_warm_softmin_k10` | 0.0 | 0.5287 | 0.5404 | 0.5113 | +0.69 | 0.99 | 17.2/17.2/8.6/12.1/1.7/1.7/15.5 (17%) | 13.3/13.3/8.9/13.3/5.6/5.6/13.3 (7%) |
| `m1_warm_softmin_k10` | 0.5 | 0.5658 | 0.5854 | 0.5371 | +0.66 | 0.72 | 19.0/19.0/19.0/15.5/1.7/1.7/15.5 (26%) | 17.8/17.8/13.3/11.1/5.6/5.6/14.4 (8%) |
| `m1_warm_softmin_k10` | 1.0 | 0.6231 | 0.6319 | 0.5582 | +2.02 | 0.96 | 19.0/19.0/20.7/12.1/1.7/20.7/17.2 (24%) | 14.4/14.4/8.9/11.1/5.6/8.9/12.2 (17%) |
| `m1_warm_softmin_k10` | 1.5 | 0.6411 | 0.6479 | 0.5622 | +3.68 | 1.53 | 22.4/22.4/20.7/15.5/22.4/19.0/20.7 (17%) | 15.6/15.6/13.3/11.1/3.3/8.9/12.2 (22%) |
| `m1_warm_softmin_k10` | 2.0 | 0.6492 | 0.6585 | 0.5643 | +3.47 | 1.68 | 25.9/25.9/24.1/24.1/22.4/22.4/17.2 (12%) | 16.7/16.7/13.3/13.3/3.3/6.7/8.9 (17%) |
| `m1_warm_softmin_k10` | 2.5 | 0.6483 | 0.6601 | 0.5604 | +4.40 | 2.24 | 24.1/24.1/19.0/22.4/25.9/19.0/13.8 (14%) | 14.4/14.4/16.7/11.1/7.8/8.9/12.2 (16%) |
| `m1_warm_softmin_k10` | 3.0 | 0.6552 | 0.6654 | 0.5585 | +4.85 | 2.32 | 22.4/22.4/19.0/15.5/24.1/22.4/15.5 (16%) | 16.7/16.7/15.6/11.1/5.6/7.8/12.2 (20%) |
| `m1_warm_botk_mean_k3` | 0.0 | 0.5050 | 0.5091 | 0.4842 | +0.69 | 0.99 | 17.2/17.2/8.6/12.1/1.7/1.7/15.5 (17%) | 13.3/13.3/8.9/13.3/5.6/5.6/13.3 (7%) |
| `m1_warm_botk_mean_k3` | 0.5 | 0.5462 | 0.5686 | 0.5154 | +0.74 | 0.87 | 22.4/22.4/19.0/5.2/10.3/12.1/20.7 (31%) | 12.2/12.2/10.0/12.2/4.4/4.4/6.7 (8%) |
| `m1_warm_botk_mean_k3` | 1.0 | 0.5401 | 0.5556 | 0.5014 | +0.99 | 0.90 | 15.5/15.5/19.0/13.8/17.2/17.2/20.7 (10%) | 13.3/13.3/8.9/11.1/4.4/6.7/6.7 (9%) |
| `m1_warm_botk_mean_k3` | 1.5 | 0.6071 | 0.6166 | 0.5413 | +2.41 | 1.07 | 24.1/24.1/25.9/13.8/20.7/19.0/20.7 (31%) | 16.7/16.7/11.1/13.3/6.7/8.9/11.1 (16%) |
| `m1_warm_botk_mean_k3` | 2.0 | 0.6261 | 0.6410 | 0.5290 | +2.79 | 1.19 | 31.0/31.0/29.3/20.7/19.0/20.7/25.9 (21%) | 15.6/15.6/15.6/15.6/7.8/7.8/10.0 (20%) |
| `m1_warm_botk_mean_k3` | 2.5 | 0.6270 | 0.6349 | 0.5380 | +2.87 | 1.29 | 29.3/29.3/25.9/27.6/20.7/20.7/22.4 (24%) | 12.2/12.2/13.3/13.3/5.6/7.8/10.0 (16%) |
| `m1_warm_botk_mean_k3` | 3.0 | 0.6375 | 0.6402 | 0.5482 | +3.20 | 1.34 | 27.6/27.6/29.3/24.1/20.7/20.7/24.1 (19%) | 12.2/12.2/12.2/13.3/6.7/6.7/11.1 (14%) |
| `m1_warm_botk_frac_20` | 0.0 | 0.5278 | 0.5328 | 0.5106 | +0.69 | 0.99 | 17.2/17.2/8.6/12.1/1.7/1.7/15.5 (17%) | 13.3/13.3/8.9/13.3/5.6/5.6/13.3 (7%) |
| `m1_warm_botk_frac_20` | 0.5 | 0.5716 | 0.5869 | 0.5433 | +1.20 | 0.87 | 19.0/19.0/20.7/12.1/6.9/19.0/17.2 (29%) | 14.4/14.4/12.2/12.2/5.6/6.7/8.9 (12%) |
| `m1_warm_botk_frac_20` | 1.0 | 0.6060 | 0.6014 | 0.5385 | +1.60 | 0.91 | 17.2/17.2/19.0/13.8/8.6/19.0/17.2 (24%) | 14.4/14.4/11.1/10.0/4.4/12.2/8.9 (17%) |
| `m1_warm_botk_frac_20` | 1.5 | 0.6308 | 0.6334 | 0.5639 | +3.21 | 1.23 | 19.0/19.0/22.4/6.9/19.0/19.0/19.0 (22%) | 17.8/17.8/14.4/15.6/6.7/15.6/11.1 (30%) |
| `m1_warm_botk_frac_20` | 2.0 | 0.6371 | 0.6471 | 0.5406 | +3.09 | 1.39 | 19.0/19.0/19.0/12.1/20.7/19.0/19.0 (16%) | 13.3/13.3/14.4/14.4/7.8/11.1/11.1 (29%) |
| `m1_warm_botk_frac_20` | 2.5 | 0.6385 | 0.6471 | 0.5465 | +3.40 | 1.63 | 22.4/22.4/20.7/13.8/24.1/19.0/17.2 (14%) | 15.6/15.6/15.6/15.6/4.4/11.1/11.1 (28%) |
| `m1_warm_botk_frac_20` | 3.0 | 0.6468 | 0.6502 | 0.5489 | +3.98 | 1.77 | 22.4/22.4/19.0/13.8/24.1/20.7/17.2 (14%) | 14.4/14.4/16.7/17.8/6.7/8.9/12.2 (31%) |

### CaptainAgent (`WW-AG` merged / `TE-Cap`)

| Arm | Ep | Val AUC | Pair | Int AUC | i-l | W-Std | `ww_ag` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `te_cap` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cap_warm_softmin_k05` | 0.0 | 0.5404 | 0.5398 | 0.5230 | -0.57 | 0.98 | 22.2/22.2/16.7/21.4/16.7/15.9/15.9 (6%) | 8.2/8.2/3.5/7.1/5.9/3.5/8.2 (5%) |
| `cap_warm_softmin_k05` | 0.5 | 0.5568 | 0.5526 | 0.5315 | -0.41 | 0.70 | 15.9/16.7/16.7/19.1/17.5/14.3/18.2 (14%) | 16.5/16.5/14.1/14.1/7.1/14.1/8.2 (4%) |
| `cap_warm_softmin_k05` | 1.0 | 0.5760 | 0.5916 | 0.5516 | +0.38 | 0.76 | 15.1/14.3/13.5/13.5/15.9/15.1/15.9 (11%) | 15.3/15.3/12.9/11.8/8.2/20.0/14.1 (2%) |
| `cap_warm_softmin_k05` | 1.5 | 0.6099 | 0.6253 | 0.5856 | +0.85 | 1.23 | 19.8/19.8/15.9/17.5/19.8/19.8/16.7 (13%) | 17.6/17.6/16.5/18.8/8.2/16.5/11.8 (1%) |
| `cap_warm_softmin_k05` | 2.0 | 0.6232 | 0.6321 | 0.5896 | +0.86 | 1.25 | 19.1/19.1/15.9/17.5/19.1/18.2/15.9 (12%) | 18.8/18.8/15.3/17.6/7.1/17.6/10.6 (6%) |
| `cap_warm_softmin_k05` | 2.5 | 0.6334 | 0.6536 | 0.5947 | +1.31 | 1.59 | 19.1/20.6/19.8/18.2/19.8/23.8/16.7 (13%) | 17.6/17.6/18.8/20.0/15.3/20.0/10.6 (8%) |
| `cap_warm_softmin_k05` | 3.0 | 0.6330 | 0.6530 | 0.5930 | +1.69 | 1.77 | 19.8/21.4/21.4/19.1/19.8/24.6/16.7 (13%) | 17.6/17.6/17.6/20.0/16.5/15.3/9.4 (6%) |
| `cap_warm_softmin_k10` | 0.0 | 0.5367 | 0.5424 | 0.5241 | -0.57 | 0.98 | 22.2/22.2/16.7/21.4/16.7/15.9/15.9 (6%) | 8.2/8.2/3.5/7.1/5.9/3.5/8.2 (5%) |
| `cap_warm_softmin_k10` | 0.5 | 0.5518 | 0.5404 | 0.5344 | -0.13 | 0.68 | 15.9/17.5/16.7/19.1/16.7/13.5/19.8 (15%) | 17.6/18.8/14.1/14.1/5.9/16.5/8.2 (4%) |
| `cap_warm_softmin_k10` | 1.0 | 0.5895 | 0.5728 | 0.5633 | +0.81 | 0.80 | 14.3/15.9/11.9/14.3/16.7/13.5/17.5 (13%) | 16.5/16.5/17.6/12.9/8.2/25.9/14.1 (2%) |
| `cap_warm_softmin_k10` | 1.5 | 0.6123 | 0.6172 | 0.5807 | +0.94 | 1.10 | 20.6/20.6/15.9/17.5/19.1/20.6/17.5 (10%) | 17.6/17.6/22.4/22.4/14.1/21.2/11.8 (1%) |
| `cap_warm_softmin_k10` | 2.0 | 0.6200 | 0.6253 | 0.5839 | +0.94 | 1.14 | 18.2/18.2/15.9/15.1/17.5/18.2/15.1 (11%) | 16.5/16.5/21.2/20.0/17.6/21.2/12.9 (5%) |
| `cap_warm_softmin_k10` | 2.5 | 0.6246 | 0.6348 | 0.5812 | +1.34 | 1.43 | 21.4/22.2/16.7/15.9/20.6/26.2/16.7 (13%) | 17.6/17.6/20.0/17.6/21.2/21.2/12.9 (6%) |
| `cap_warm_softmin_k10` | 3.0 | 0.6280 | 0.6550 | 0.5831 | +1.70 | 1.56 | 23.0/23.8/18.2/16.7/18.2/22.2/15.9 (11%) | 18.8/18.8/20.0/21.2/20.0/20.0/11.8 (5%) |
| `cap_warm_botk_mean_k3` | 0.0 | 0.5327 | 0.5323 | 0.5304 | -0.57 | 0.98 | 22.2/22.2/16.7/21.4/16.7/15.9/15.9 (6%) | 8.2/8.2/3.5/7.1/5.9/3.5/8.2 (5%) |
| `cap_warm_botk_mean_k3` | 0.5 | 0.5583 | 0.5452 | 0.5343 | +0.56 | 0.68 | 15.9/16.7/14.3/15.9/16.7/19.1/16.7 (12%) | 20.0/20.0/20.0/15.3/12.9/16.5/10.6 (0%) |
| `cap_warm_botk_mean_k3` | 1.0 | 0.5858 | 0.5707 | 0.5543 | +0.74 | 0.77 | 15.9/14.3/12.7/11.1/15.9/14.3/19.1 (11%) | 16.5/16.5/14.1/12.9/10.6/17.6/12.9 (0%) |
| `cap_warm_botk_mean_k3` | 1.5 | 0.6081 | 0.5957 | 0.5669 | +0.70 | 0.90 | 15.9/14.3/11.9/12.7/15.1/14.3/18.2 (13%) | 12.9/12.9/14.1/16.5/17.6/16.5/12.9 (0%) |
| `cap_warm_botk_mean_k3` | 2.0 | 0.6143 | 0.6152 | 0.5716 | +1.02 | 1.03 | 17.5/15.9/11.9/12.7/15.1/13.5/18.2 (13%) | 14.1/14.1/16.5/14.1/20.0/16.5/12.9 (1%) |
| `cap_warm_botk_mean_k3` | 2.5 | 0.6191 | 0.6200 | 0.5739 | +0.99 | 1.18 | 19.8/15.9/14.3/15.1/17.5/14.3/16.7 (13%) | 14.1/14.1/15.3/16.5/20.0/17.6/15.3 (2%) |
| `cap_warm_botk_mean_k3` | 3.0 | 0.6191 | 0.6334 | 0.5753 | +1.45 | 1.33 | 19.8/16.7/12.7/15.1/16.7/16.7/17.5 (13%) | 15.3/15.3/16.5/15.3/21.2/17.6/14.1 (4%) |
| `cap_warm_botk_frac_20` | 0.0 | 0.5301 | 0.5209 | 0.5228 | -0.57 | 0.98 | 22.2/22.2/16.7/21.4/16.7/15.9/15.9 (6%) | 8.2/8.2/3.5/7.1/5.9/3.5/8.2 (5%) |
| `cap_warm_botk_frac_20` | 0.5 | 0.5520 | 0.5566 | 0.5202 | +0.39 | 0.68 | 19.1/18.2/14.3/15.9/17.5/15.9/17.5 (11%) | 18.8/18.8/16.5/15.3/7.1/14.1/11.8 (0%) |
| `cap_warm_botk_frac_20` | 1.0 | 0.5872 | 0.5701 | 0.5558 | +0.73 | 0.77 | 15.9/15.1/11.9/14.3/15.1/12.7/20.6 (14%) | 15.3/15.3/16.5/14.1/8.2/21.2/14.1 (0%) |
| `cap_warm_botk_frac_20` | 1.5 | 0.6106 | 0.5883 | 0.5664 | +0.83 | 1.03 | 17.5/16.7/12.7/14.3/15.1/15.9/17.5 (13%) | 17.6/17.6/17.6/22.4/20.0/18.8/15.3 (0%) |
| `cap_warm_botk_frac_20` | 2.0 | 0.6167 | 0.6038 | 0.5769 | +1.22 | 1.18 | 18.2/17.5/14.3/15.1/16.7/16.7/17.5 (13%) | 20.0/20.0/17.6/20.0/20.0/18.8/14.1 (0%) |
| `cap_warm_botk_frac_20` | 2.5 | 0.6280 | 0.6314 | 0.5819 | +1.20 | 1.39 | 21.4/20.6/13.5/15.9/15.9/18.2/18.2 (14%) | 18.8/18.8/18.8/22.4/20.0/20.0/15.3 (4%) |
| `cap_warm_botk_frac_20` | 3.0 | 0.6300 | 0.6375 | 0.5884 | +1.59 | 1.53 | 22.2/23.0/14.3/14.3/16.7/19.1/17.5 (14%) | 17.6/17.6/17.6/20.0/20.0/16.5/11.8 (4%) |
