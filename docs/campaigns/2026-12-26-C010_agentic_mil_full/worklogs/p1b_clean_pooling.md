# Worklog: `p1b_clean_pooling` (Pillar 1B — Clean Data + Simple Cold-Start Pooling Sweep, Zero Sibling Contrast)

## Run Card

```
Run:      C010 Pillar 1B — clean N=3,200 (100% mixed, excl. tablebench & da_code) cold-start pooling sweep (softmin_k05, softmin_k10, per_prefix_bce, hybrid_k05_prefix) x 2 systems (M1, Captain), pass_var=0, logit_l2=0, max_grad_norm=1.0, zero sibling contrast
Command:  STAGE=all bash scripts/experiments/c010_agentic_mil_full/p1b_clean_pooling/script.sh
Needs:    8x H100 (1/arm across node06 & node07), ~4.2h M1 / ~6.5-8.3h Captain per 5-epoch arm
Writes:   assets/experiments/c010_agentic_mil_full/p1b_clean_pooling/{prepared,arms,results.json,summary.md}
Smoke:    passed, 16 train / 8 val / 4 OOD, 3.4 min, 1x H100 (60.6 GB peak VRAM)
Resume:   partial (ckpt + optimizer every 0.5 epoch)
Decides:  Best cold-start pure pooling objective on clean StandardizeV2 data and diagnoses remaining shortcuts/traps before warm-start Pillar 1C
```

## What Was Run

- Built `N=3,200` `100%` same-task mixed subsets (`50/50` pass/fail) and clean validation splits (`m1 n=342`, `captain n=344`) dropping the inverted `tablebench` and `da_code` sources identified in Pillar 1A.
- Trained all 8 arms from cold-start `Qwen/Qwen3.5-9B` LoRA (`r=16, alpha=32`, `lr_lora=5e-5, lr_head=5e-4`, `bs=16`, `5` epochs w/ `0.5`-ep evals, `pass_var=0`, `logit_l2=0`, `max_grad_norm=1.0`, `init_head_bias=0.0`, `fast_mil_engine.py` varlen packing) across `node06` and `node07`. All `8/8` arms completed `ep5.0` cleanly with `.done` markers and `10/10` post-init eval checkpoints each (`peak VRAM 62.4–62.5 GB`).
- Aggregated all 7 inference readouts (`LD / LD0 / PD / PDm / FEP / FT05 / Neg`) via `STAGE=analyze` on `node21` into [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c010_agentic_mil_full/p1b_clean_pooling/results.json) and [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c010_agentic_mil_full/p1b_clean_pooling/summary.md).

## Results (All 7 Readouts: `LD / LD0 / PD / PDm / FEP / FT05 / Neg`, Top-1 %)

### Magentic-One (`WW-HC n=58`, `TE-M1 n=90`)

| Arm | Selector | Ep | Val AUC | Int AUC | W-Std | `ww_hc` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `te_m1` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `m1_softmin_k05` | `val_interior_auroc` | 1.5 | 0.6640 | 0.6297 | 1.38 | 12.1/12.1/15.5/6.9/0.0/13.8/15.5 (5%) | 14.4/13.3/7.8/7.8/6.7/6.7/10.0 (10%) |
| `m1_softmin_k05` | `val_auroc` | 4.0 | 0.7324 | 0.5979 | 3.98 | 10.3/10.3/13.8/8.6/15.5/13.8/12.1 (7%) | 11.1/10.0/15.6/11.1/11.1/11.1/14.4 (23%) |
| `m1_softmin_k10` | `val_interior_auroc` | 1.5 | 0.6816 | 0.5891 | 1.22 | 8.6/8.6/13.8/6.9/0.0/13.8/15.5 (3%) | 16.7/14.4/7.8/6.7/6.7/7.8/6.7 (19%) |
| `m1_softmin_k10` | `val_auroc` | 4.5 | 0.7491 | 0.5624 | 3.93 | 8.6/8.6/12.1/10.3/13.8/12.1/12.1 (5%) | 13.3/13.3/10.0/10.0/11.1/10.0/10.0 (29%) |
| `m1_per_prefix_bce` | `val_interior_auroc` | 1.5 | 0.6071 | 0.5947 | 0.29 | 12.1/12.1/1.7/1.7/1.7/13.8/13.8 (7%) | 8.9/10.0/6.7/6.7/6.7/6.7/5.6 (1%) |
| `m1_per_prefix_bce` | `val_auroc` | 3.0 | 0.6130 | 0.5810 | 0.56 | 6.9/6.9/3.5/1.7/1.7/8.6/8.6 (5%) | 11.1/11.1/6.7/6.7/6.7/6.7/7.8 (7%) |
| `m1_hybrid_k05_prefix` | `val_interior_auroc` | 1.5 | 0.6256 | 0.6099 | 0.47 | 3.5/3.5/3.5/1.7/1.7/10.3/10.3 (2%) | 8.9/8.9/6.7/6.7/6.7/6.7/7.8 (2%) |
| `m1_hybrid_k05_prefix` | `val_auroc` | 4.0 | 0.6727 | 0.5910 | 1.20 | 5.2/5.2/8.6/5.2/1.7/13.8/10.3 (3%) | 14.4/12.2/7.8/8.9/4.4/5.6/10.0 (11%) |

Val-to-OOD Spearman across M1 (`n=40` ckpts): `val_mean_auroc = +0.7371`, `val_auroc = +0.6713`, `val_softmin_k05_auroc = +0.6699`, `val_pair_acc = +0.6288`, `val_interior_auroc = +0.3628`.

### CaptainAgent (Raw Unmerged `WW-AG n=126`, `TE-Cap n=85`)

| Arm | Selector | Ep | Val AUC | Int AUC | W-Std | `ww_ag` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) | `te_cap` LD/LD0/PD/PDm/FEP/FT05/Neg (last%) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `cap_softmin_k05` | `val_auroc` / `val_int` | 3.0 | 0.5869 | 0.5682 | 1.51 | 4.8/5.6/4.8/4.8/8.7/7.1/4.0 (13%) | 23.5/23.5/11.8/12.9/12.9/21.2/9.4 (1%) |
| `cap_softmin_k05` | `oracle_ld` | 5.0 | 0.5813 | 0.5618 | 2.40 | 4.8/6.3/7.1/5.6/7.1/6.3/6.3 (11%) | **29.4/28.2**/12.9/20.0/23.5/23.5/10.6 (1%) |
| `cap_softmin_k10` | `val_auroc` / `oracle` | 4.0 | 0.5760 | 0.5556 | 2.12 | 7.1/6.3/5.6/4.8/7.1/4.8/4.0 (12%) | 21.2/21.2/12.9/16.5/**25.9**/17.6/11.8 (1%) |
| `cap_per_prefix_bce` | `val_auroc` | 5.0 | 0.5573 | 0.5489 | 0.41 | 9.5/9.5/12.7/15.1/15.9/13.5/6.3 (28%) | 11.8/12.9/5.9/5.9/7.1/10.6/3.5 (6%) |
| `cap_per_prefix_bce` | `oracle_ld` | 4.0 | 0.5487 | 0.5399 | 0.35 | 13.5/14.3/13.5/14.3/17.5/10.3/7.9 (25%) | 11.8/14.1/5.9/5.9/7.1/5.9/2.4 (4%) |
| `cap_hybrid_k05_prefix` | `val_auroc` / `val_int` | 5.0 | 0.5644 | 0.5550 | 0.58 | 7.9/7.1/14.3/15.1/14.3/11.9/4.8 (30%) | 12.9/12.9/7.1/5.9/7.1/14.1/8.2 (6%) |

Val-to-OOD Spearman across Captain (`n=40` ckpts): `val_softmin_k05_auroc = +0.8009`, `val_auroc = +0.7918`, `val_mean_auroc = +0.7743`, `val_interior_auroc = +0.7282`, `val_pair_acc = +0.5740`.

## Insight

- **Pure Soft-Min (`κ=0.5`) already transfers strongly to `TE-Cap` from cold-start alone:** `cap_softmin_k05` reaches **`23.5%` Top-1 (`LD`/`LD0`) at `best_val` (`ep3.0`)** and **`29.4%` Top-1 (`LD`) / `28.2%` (`LD0`) / `23.5%` (`FEP`/`FT05`) at `ep5.0`** with **`1%` `pred_last_rate`**, and `cap_softmin_k10` reaches **`25.9%` `FEP` / `21.2%` `LD` at `best_val` (`ep4.0`)**, with strong val-to-OOD Spearman (`+0.79` to `+0.80`).
- **Four concrete failure modes were isolated by Pillar 1B + its companion forensic audit:**
  1. **Raw `WW-AG` `Computer_terminal` trap:** Unmerged `Computer_terminal` steps hijacked `85/126` (`67.5%`) of `cap_softmin_k05` `WW-AG` predictions (`4.8%` raw LD → `18.3%` immediately upon mapping `CT → prev Expert`).
  2. **Cold-start M1 terminal-step shortcut:** Cold-start `m1_softmin_k05`/`k10` peaked on interior attribution at `ep1.5` (`WW-HC 12.1% LD / 15.5% PD/Neg`, `TE-M1 14.4–16.7% LD`) and then drifted strongly onto late/last steps (`interior_minus_last_z = +7.20 to +8.59`, `fail_min_relpos = 0.85–0.92`, `TE-M1 pred_last = 23–29%`) while lacking `Updated Ledger` steps in training.
  3. **Per-prefix BCE logit squashing:** Supervising every prefix `t` with the final binary outcome `y` forces early/middle steps toward the noisy trace prior `0.5`, crushing `wstd` to `0.29–0.58` and destroying onset contrast on `TE-Cap` (`11.8–14.1%` vs `23.5–29.4%`).
  4. **Captain `ww_ag_view` phantom-rescue false-passes & `te_cap_view` CT artifacts:** Independent data audit uncovered `15–18%` timed-out/failed Captain groupchats rescued by the outer Orchestrator (`y=1` on visibly failing `ww_ag` traces) plus `220` corrupted `Orchestrator` CT attachments in `te_cap_view`.

## What It Rules Out

- **Rules out `per_prefix_bce` and `hybrid_k05_prefix` (uniform per-step outcome BCE) under cold-start MIL:** Both collapse within-trace logit spread (`wstd < 0.6`), underperform pure Soft-Min by `-6` to `-14` pts on val AUROC and `-10` to `-18` pts on `TE-Cap`, and inflate `WW-AG` `pred_last_rate` to `25–36%`.
- **Rules out keeping unmerged `Computer_terminal` steps in `WW-AG`:** Unmerged `Computer_terminal` execution turns consistently hijack Soft-Min predictions (`4.8–7.1%` raw Top-1 vs `23.5–29.4%` on `TE-Cap` from the exact same checkpoints).

## What It Means for C010

Pillar 1B proves that outcome-only Soft-Min MIL already achieves strong zero-step-label transfer (`23.5–29.4%` `TE-Cap` from cold start, `ρ = +0.80` val-to-OOD correlation) when the trajectory format matches (`TE-Cap`), while pinpointing the exact standardization, warm-start, and pooling gaps now directly tested in Pillar 1C (`p1c_warm_pooling_diag`, `StandardizeV2.1` + C005 warm-start + canonical `Computer_terminal` merging + M1 `Updated Ledger` dual-view).

## 2026-12-29 — Sober Re-Assessment & Diagnostic Caveats

- **Overall negative/diagnostic outcome on 3 of 4 benchmarks:** Cold-start MIL without warm-start or format unification fell far short of C010 targets on `WW-HC` (`8.6–15.5%` across readouts vs `≥ 32%`), `TE-M1` (`11.1–16.7%` vs `≥ 27%`), and raw unmerged `WW-AG` (`4.8–9.5%` on Soft-Min vs `≥ 45%`), so Pillar 1B should be read primarily as a diagnostic & ablation step rather than a competitive baseline.
- **Where high numbers appeared—and their sober caveats:** Because readout and stopping criteria are not yet consolidated, it is worth noting that pure cold-start Soft-Min produced a real non-collapsed signal on `TE-Cap` (`n=85`, `pred_last_rate = 1%`): `cap_softmin_k05` reached `23.5%` `LD`/`LD0` at `best_val` (`ep3.0`) and `29.4%` `LD` / `28.2%` `LD0` / `23.5%` `FEP`/`FT05` at `ep5.0`, while `cap_softmin_k10` reached `25.9%` `FEP` (`21.2%` `LD`) at `best_val` (`ep4.0`); however, `29.4%` is a late-epoch (`ep5.0`) figure not picked by `val_auroc` (`ep3.0`), still `5.6–11.5` pts below the `≥ 35%` target, and came from a checkpoint that simultaneously failed on raw `WW-AG` (`4.8%`, `18.3%` after post-hoc `CT → Expert` remap).
- **Caveat on pooled val-to-OOD Spearman (`+0.67` M1 / `+0.79` Cap):** The high pooled 40-checkpoint correlations are largely driven by between-objective separation (`Soft-Min` beating logit-squashed `per_prefix_bce`/`hybrid`, `wstd = 0.29–0.58`); *within* cold-start M1 `Soft-Min` arms, `val_auroc` kept climbing from `ep1.5` (`0.664–0.682`) to `ep4.0–4.5` (`0.732–0.749`) purely via late-step depression (`interior_minus_last_z = +7.20 to +8.59`, `TE-M1 pred_last = 23–29%`) while `val_interior_auroc` and OOD `LD` degraded—confirming `val_auroc` alone cannot be trusted when `interior_minus_last_z` diverges.
