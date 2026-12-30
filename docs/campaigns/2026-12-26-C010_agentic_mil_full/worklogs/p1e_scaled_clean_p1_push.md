# Worklog: `p1e_scaled_clean_p1_push` (Campaign C010, Pillar 1E)

## Entry 1 — Stopped `v2.2 + dual_notail` Wave-1 Diagnostic Record (`2026-12-29 22:05 SGT`)

The initial P1E `4K` matrix (`prepared_4k/` + `dual_notail` + unpaired `build_balanced_epoch_batches` under `assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/arms/`) was stopped after partial Wave-1 execution (`ep0.0..3.5` on Captain, `ep0.0..2.5` on M1) with `[RESEARCHER]` approval (`2026-12-29 21:58 SGT`) to pivot cleanly to the redesigned P1E-v2 (`StandardizeV2.3` + `prepared_4k_v23/` + paired batching + full-trace symmetric pooling under `arms_v23/`). All stopped Wave-1 checkpoints and histories under `arms/` remain preserved untouched on disk.

- **Partial Wave-1 metrics recorded before stop (`arms/`):** `cap_v22_4k_dual_notail_sm05` reached `WW-AG 25.4% LD / 25.8% recast124` (`TE-Cap 12.9% LD`) at `ep3.5`; `cap_v22_4k_dual_notail_sm10` reached `WW-AG 24.6% LD` (`TE-Cap 14.1% LD`) at `ep3.5`; `m1_v22_4k_dual_notail_botk3_sm10` reached `TE-M1 20.0% LD` and `WW-HC StepAUC 0.765` at `ep2.0`; `m1_v22_4k_dual_notail_botk3` stagnated at `WW-HC 13.8% LD` / `StepAUC 0.546` / `val_auroc 0.524`.
- **Four verified root causes motivating the redesign:** (1) pure `dual_notail_botk3` starved `86–95%` of steps on `22–58` step M1 traces (`WW-HC StepAUC 0.546` vs `0.765` with a `50%` `Soft-Min(κ=1.0)` anchor); (2) C010's `build_balanced_epoch_batches` dropped C005/C009's `build_balanced_paired_batches`, breaking same-task `(pass, fail)` co-batching and within-batch source matching; (3) Captain `prepared_4k` was `32.5%` coding (`BigCodeBench + MBPP+`, `+12.5%` `databench_xlsx`, only `39.4%` web vs `91.8%` web on `TE-Cap`), starving `TE-Cap`; (4) deterministic `dual_notail` last-3 trimming over-trims after trailing `TERMINATE` stripping, falsely training clean-only prefixes (`z[:-3]`) toward `y=0` whenever the true first error lies in the last 3 surviving steps (`28%` of `WW-HC`, `19%` of `WW-AG`), pushing `WW-AG pred_last_surviving_rate` monotonically up (`6% -> 33%`).
- **What it rules out:** Pure unanchored `dual_notail_botk3` on long M1 trajectories and unpaired random batches on heavy-coding Captain pools.

## Entry 2 — P1E-v2 (`StandardizeV2.3` + Paired Full-Trace Symmetric `2×4` Matrix) Launch & Run Cards (`2026-12-29 22:16 SGT`)

**Data & code verification (`node21` + `node06`):**
- Built and audited `assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/prepared_4k_v23/`: M1 `N_train=4,000` (`2,000P/2,000F`, `976` tasks, `86.05%` mixed, `1,026` 1:1 pairs, `source_auroc=0.5000`, `serp=0.5158`, `to=[0,0]`, `len=0.5066`, `3.6%` coding, `build_balanced_paired_batches`: `100.0%` same-source / `4.104/8` same-task pairs) + `N_val=440` (`97.27%` mixed); Captain `N_train=4,000` (`2,000P/2,000F`, `1,673` tasks `[+41%]`, `61.72%` mixed, `835` 1:1 pairs, `source_auroc=0.5000`, `to=[0,0]`, `len=0.5120`, `4.3%` coding / `95.7%` web+file+PDF+Excel+science QA after rescuing `+2,149` clean non-coding C004 rollouts, `build_balanced_paired_batches`: `100.0%` same-source / `3.340/8` same-task pairs) + `N_val=440` (`100.0%` mixed); `0` eval leakage, `0` train/val overlap, `0` hygiene defects.
- Added `StandardizeV2.3` model setup (`setup/model/qwen35_9b_lora_longctx_v3.yaml`: `max_seq_len=24576`, `eval_max_seq_len=48000`, `obs_max_tokens=3072`, `reason_max_tokens=3072`), merged Captain `[Computer_terminal]:` action-protection split in `src/utils/agentic_v2.py`, `>16384`-token `100%`-GC VRAM safety guard in `src/utils/fast_mil_engine.py`, `full_{sm10,cvar20_sm10,botk3,sm05}` objectives in `pooling_p1e.py`, and `build_balanced_paired_batches` + `arms_v23/` isolation in `train_p1e.py` / `analyze_p1e.py`.
- Unit tests (`node21`): `37/37` passed (`pytest src/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/tests/`, `22.91s`), `0` C010 setup drift in `src.utils.config check`.
- Smoke checks (`SMOKE=1` on `node06`, `1× H100` each, longest trace included): `m1_v23_paired_full_cvar20_sm10` passed (`max=24,576` tokens, `peak_vram_gb=61.44 GB`, `4.56 min`, `rc=0`) and `cap_v23_paired_full_cvar20_sm10` passed (`max=20,742` tokens, `peak_vram_gb=56.25 GB`, `4.13 min`, `rc=0`).

### Run Cards (Wave 1 active + Wave 2 queued in LPT order on `node06`, `4× H100`, Slurm `1156023`)

```text
Run:      P1E-v2 M1 full-trace Soft-Min (k=1.0) on StandardizeV2.3 24k paired 4K data (Wave 1)
Command:  ARM=m1_v23_paired_full_sm10 bash scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/launch_4k_v23.sh
Needs:    1x H100 (node06), ~4.5-5.5h (3 epochs x 250 steps + 7 evals)
Writes:   assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/arms_v23/m1_v23_paired_full_sm10/
Smoke:    passed (via m1_v23_paired_full_cvar20_sm10), 16 train / 8x2 val / 4 OOD, 4.56m, 61.44 GB peak @ 24,576 toks, 1x H100
Resume:   yes, half-epoch ckpt + resume_opt.pt
Decides:  Best Pillar 1 M1 full-trace pooling objective across WW-HC & TE-M1 (all 7 readouts) without dual_notail distortion

Run:      P1E-v2 M1 full-trace Smooth-Anchored Adaptive Bottom-20% (cvar20 + sm10) on StandardizeV2.3 24k paired 4K data (Wave 1)
Command:  ARM=m1_v23_paired_full_cvar20_sm10 bash scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/launch_4k_v23.sh
Needs:    1x H100 (node06), ~4.5-5.5h (3 epochs x 250 steps + 7 evals)
Writes:   assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/arms_v23/m1_v23_paired_full_cvar20_sm10/
Smoke:    passed, 16 train / 8x2 val / 4 OOD, 4.56m, 61.44 GB peak @ 24,576 toks, 1x H100
Resume:   yes, half-epoch ckpt + resume_opt.pt
Decides:  Tests whether adaptive bottom-20% (k in [2,5]) + 50% Soft-Min(1.0) fixes botk3 gradient starvation on long M1 traces

Run:      P1E-v2 Captain full-trace Soft-Min (k=1.0) on StandardizeV2.3 24k paired non-coding 4K data (Wave 1)
Command:  ARM=cap_v23_paired_full_sm10 bash scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/launch_4k_v23.sh
Needs:    1x H100 (node06), ~5.8-6.3h (3 epochs x 250 steps + 7 evals; Option A resumed at step=125/750 from ckpt_ep0.5.pt)
Writes:   assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/arms_v23/cap_v23_paired_full_sm10/
Smoke:    passed (via cap_v23_paired_full_cvar20_sm10), 16 train / 8x2 val / 4 OOD, 4.13m, 56.25 GB peak @ 20,742 toks, 1x H100
Resume:   yes, half-epoch ckpt + resume_opt.pt
Decides:  Best Pillar 1 Captain full-trace pooling objective across WW-AG & TE-Cap after non-coding 4K top-up & Expert+CT split

Run:      P1E-v2 Captain full-trace Smooth-Anchored Adaptive Bottom-20% (cvar20 + sm10) on StandardizeV2.3 24k paired 4K data (Wave 1)
Command:  ARM=cap_v23_paired_full_cvar20_sm10 bash scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/launch_4k_v23.sh
Needs:    1x H100 (node06), ~5.8-6.3h (3 epochs x 250 steps + 7 evals; Option A resumed at step=125/750 from ckpt_ep0.5.pt)
Writes:   assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/arms_v23/cap_v23_paired_full_cvar20_sm10/
Smoke:    passed, 16 train / 8x2 val / 4 OOD, 4.13m, 56.25 GB peak @ 20,742 toks, 1x H100
Resume:   yes, half-epoch ckpt + resume_opt.pt
Decides:  Tests whether adaptive bottom-20% + Soft-Min(1.0) improves Captain WW-AG + TE-Cap over pure Soft-Min

Run:      P1E-v2 M1 full-trace Bottom-3 Mean (k=3) on StandardizeV2.3 24k paired 4K data (Wave 2, queued LPT #1)
Command:  ARM=m1_v23_paired_full_botk3 bash scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/launch_4k_v23.sh
Needs:    1x H100 (node06), ~4.5-5.5h (3 epochs x 250 steps + 7 evals)
Writes:   assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/arms_v23/m1_v23_paired_full_botk3/
Smoke:    passed (shared pipeline via m1_v23_paired_full_cvar20_sm10 + 37/37 unit tests), 1x H100
Resume:   yes, half-epoch ckpt + resume_opt.pt
Decides:  Clean full-trace replication of C009/P1C botk3 (31.0% WW-HC) on paired v2.3 4K data without dual_notail

Run:      P1E-v2 M1 full-trace Soft-Min (k=0.5) on StandardizeV2.3 24k paired 4K data (Wave 2, queued LPT #2)
Command:  ARM=m1_v23_paired_full_sm05 bash scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/launch_4k_v23.sh
Needs:    1x H100 (node06), ~4.5-5.5h (3 epochs x 250 steps + 7 evals)
Writes:   assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/arms_v23/m1_v23_paired_full_sm05/
Smoke:    passed (shared pipeline via m1_v23_paired_full_cvar20_sm10 + 37/37 unit tests), 1x H100
Resume:   yes, half-epoch ckpt + resume_opt.pt
Decides:  Symmetric temperature comparison (kappa=0.5 vs kappa=1.0) on M1 paired v2.3 4K data

Run:      P1E-v2 Captain full-trace Bottom-3 Mean (k=3) on StandardizeV2.3 24k paired 4K data (Wave 2, queued LPT #3)
Command:  ARM=cap_v23_paired_full_botk3 bash scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/launch_4k_v23.sh
Needs:    1x H100 (node06), ~5.8-6.3h (3 epochs x 250 steps + 7 evals)
Writes:   assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/arms_v23/cap_v23_paired_full_botk3/
Smoke:    passed (shared pipeline via cap_v23_paired_full_cvar20_sm10 + 37/37 unit tests), 1x H100
Resume:   yes, half-epoch ckpt + resume_opt.pt
Decides:  Symmetric botk3 baseline on Captain non-coding paired v2.3 4K data

Run:      P1E-v2 Captain full-trace Soft-Min (k=0.5) on StandardizeV2.3 24k paired 4K data (Wave 2, queued LPT #4)
Command:  ARM=cap_v23_paired_full_sm05 bash scripts/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/launch_4k_v23.sh
Needs:    1x H100 (node06), ~5.8-6.3h (3 epochs x 250 steps + 7 evals)
Writes:   assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/arms_v23/cap_v23_paired_full_sm05/
Smoke:    passed (shared pipeline via cap_v23_paired_full_cvar20_sm10 + 37/37 unit tests), 1x H100
Resume:   yes, half-epoch ckpt + resume_opt.pt
Decides:  Symmetric temperature comparison (kappa=0.5 vs kappa=1.0) on Captain non-coding paired v2.3 4K data
```

## Entry 3 — Full 8/8 P1E-v2 Verified Results, Deconfounded Genuine-Signal Diagnosis, & Pillar 1 Ruling (`2026-12-30 11:35 SGT`)

All `8/8` P1E-v2 arms (`StandardizeV2.3` `24k/48k` + `prepared_4k_v23` + `build_balanced_paired_batches` + symmetric `2×4` full-trace pooling, all `3` epochs / `750` optimizer steps) completed cleanly on `node06` (`1156023`, `4× H100`, `0` errors / `0` OOMs; `.done` verified for all `8/8` arms with all 7 half-epoch evals `ep0.0..3.0`). Official cross-arm analysis and deconfounded genuine-signal diagnosis ran on `node21` (`assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/{results_v23.json,summary_v23.md,diagnosis_v23.json,diagnosis_v23.md}`, `.analyze_v23.done` & `.done` written).

- **Verified runtime & peak VRAM (`arm_results.json`):** M1 arms `398.8–408.3 min` (`62.45 GB` peak VRAM @ `24k` ctx); Captain Wave-1 arms (resumed from `ep0.5` under Option A) `283.6–288.1 min` post-resume, Wave-2 arms `348.2–350.6 min` full `3` ep (`62.37 GB` peak VRAM).

### Headline 8/8 Results (`summary_v23.md`, Official Denominators: `WW-HC 58`, `TE-M1 90`, `WW-AG 126` [`recast124` 124], `TE-Cap 85`)

All 7 readouts reported as **`LD / LD0 / PD / PDm / FEP / FT05 / Neg`** Top-1 % (`last%` = `LD` `pred_last_surviving_rate` from `eval_history.json` / `diagnosis_v23.json`).

#### Magentic-One (`WW-HC` / `TE-M1` official / `TE-M1 v22` role-fixed)

| Arm | Selector / Ep | Val AUC | Pair | Int AUC | i-l | FailRel | `ww_hc` LD/LD0/PD/PDm/FEP/FT05/Neg (LD T3/T5, last%) | `te_m1` LD/LD0/PD/PDm/FEP/FT05/Neg (LD T3/T5, last%) | `te_m1_v22` LD/PD/FEP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `C005_ep0.0` (ref) | `ep0.0` | 0.4904 | 0.5078 | 0.4939 | +0.25 | 0.560 | 17.2/17.2/6.9/12.1/1.7/1.7/17.2 (24.6/31.6, 28%) | 15.6/15.6/7.8/13.3/5.6/5.6/13.3 (37.8/45.6, 7%) | 15.6/7.8/5.6 |
| `m1_v23_paired_full_botk3` | `val_auroc` (`ep3.0`) | 0.6035 | 0.5996 | 0.5141 | +4.24 | 0.812 | **25.9/25.9/29.3/20.7/25.9/24.1/24.1** (43.9/47.4, 30%) | 14.4/14.4/14.4/14.4/8.9/14.4/13.3 (30.0/36.7, 29%) | 13.3/15.6/8.9 |
| `m1_v23_paired_full_botk3` | `val_pair` (`ep2.0`) | 0.5986 | 0.6068 | 0.5088 | +3.07 | 0.765 | 24.1/24.1/24.1/6.9/19.0/22.4/25.9 (last 31%) | **16.7/16.7/18.9/15.6/7.8/10.0/10.0** (last 24%) | 14.4/18.9/7.8 |
| `m1_v23_paired_full_botk3` | `oracle_ld` (`ep2.5`) | 0.5982 | 0.5950 | 0.5114 | +3.84 | 0.790 | **29.3/29.3/27.6/19.0/25.9/24.1/24.1** (last 29%) | 14.4/14.4/15.6/14.4/7.8/14.4/12.2 (last 29%) | 13.3/15.6/7.8 |
| `m1_v23_paired_full_sm10` | `val_auroc` (`ep2.0`) | 0.6204 | 0.6237 | 0.5506 | +2.85 | 0.829 | 22.4/22.4/25.9/13.8/25.9/24.1/19.0 (35.1/40.4, 25%) | 12.2/12.2/11.1/11.1/5.6/6.7/12.2 (28.9/37.8, 21%) | 13.3/11.1/5.6 |
| `m1_v23_paired_full_sm10` | `ep3.0` | 0.6200 | 0.6178 | 0.5461 | +4.37 | 0.818 | 22.4/22.4/24.1/13.8/**27.6**/24.1/20.7 (31.6/38.6, 16%) | 10.0/10.0/**17.8**/13.3/5.6/11.1/10.0 (26.7/35.6, 18%) | 11.1/17.8/6.7 |
| `m1_v23_paired_full_cvar20_sm10` | `val_auroc` (`ep3.0`) | **0.6215** | 0.6191 | 0.5369 | +4.26 | 0.827 | 17.2/17.2/22.4/8.6/19.0/17.2/20.7 (35.1/42.1, 23%) | 12.2/12.2/**18.9**/12.2/5.6/13.3/8.9 (28.9/36.7, 23%) | 13.3/17.8/5.6 |
| `m1_v23_paired_full_cvar20_sm10` | `val_pair` (`ep2.5`) | 0.6202 | 0.6224 | 0.5350 | +4.27 | 0.850 | 22.4/22.4/22.4/10.3/19.0/19.0/20.7 (last 24%) | **16.7/16.7/18.9/13.3/5.6/12.2/8.9** (last 26%) | 15.6/18.9/5.6 |
| `m1_v23_paired_full_sm05` | `val_auroc` (`ep2.0`) | 0.6051 | 0.5977 | **0.5512** | +2.98 | 0.799 | 19.0/19.0/19.0/15.5/20.7/25.9/15.5 (29.8/43.9, 18%) | 13.3/13.3/11.1/11.1/5.6/5.6/10.0 (28.9/37.8, 23%) | 13.3/11.1/5.6 |
| `m1_v23_paired_full_sm05` | `ep3.0` | 0.6033 | 0.5872 | 0.5419 | +4.81 | 0.797 | 19.0/19.0/20.7/17.2/24.1/20.7/19.0 (29.8/49.1, 18%) | 13.3/13.3/16.7/11.1/5.6/3.3/7.8 (28.9/37.8, 19%) | 12.2/16.7/5.6 |

#### CaptainAgent (`WW-AG` merged 126 [`recast124` in brackets] / `TE-Cap` 85)

| Arm | Selector / Ep | Val AUC | Pair | Int AUC | i-l | FailRel | `ww_ag` LD/LD0/PD/PDm/FEP/FT05/Neg (LD T3/T5, last%) | `te_cap` LD/LD0/PD/PDm/FEP/FT05/Neg (LD T3/T5, last%) | `CT-Only` Gap (`ww_ag` / `te_cap`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `C005_ep0.0` (ref) | `ep0.0` | 0.5292 | 0.5241 | 0.5064 | -0.43 | 0.420 | 23.0/23.0/16.7/25.4/16.7/15.1/24.6 (52.4/80.7, 5%) | 8.2/8.2/2.4/5.9/5.9/3.5/8.2 (12.9/21.2, 5%) | — |
| `cap_v23_paired_full_sm10` | `val_auroc` (`ep2.5`) | **0.6380** | 0.6484 | 0.5842 | +3.14 | 0.835 | **25.4/23.8/25.4/23.0/26.2/29.4/13.5** [`29.8%`] (56.5/79.8, 33%) | **21.2/21.2/21.2/23.5/24.7/25.9/11.8** (44.7/58.8, 5%) | +1.62 / +3.24 |
| `cap_v23_paired_full_sm10` | `ep3.0` (`oracle_ld`) | 0.6375 | 0.6444 | 0.5838 | +3.31 | 0.831 | **25.4/24.6/25.4/23.8/29.4/27.8/15.1** [`29.8%`] (56.5/82.3, 35%) | **22.4/22.4/18.8/22.4/24.7/27.1/11.8** (45.9/61.2, 7%) | — |
| `cap_v23_paired_full_sm05` | `val_auroc` (`ep2.5`) | 0.6309 | 0.6323 | **0.5899** | +2.87 | 0.791 | 23.0/23.0/23.0/21.4/**28.6/29.4**/15.9 [`29.8%`] (**60.5/86.3**, 31%) | 21.2/21.2/17.6/21.2/16.5/22.4/11.8 (**48.2**/61.2, 5%) | +1.87 / +3.65 |
| `cap_v23_paired_full_sm05` | `ep3.0` | 0.6305 | 0.6303 | 0.5886 | +3.18 | 0.788 | 23.8/23.0/23.0/19.8/27.8/**29.4**/14.3 [`29.8%`] (59.7/83.9, 34%) | 18.8/18.8/17.6/20.0/14.1/17.6/11.8 (48.2/**63.5**, 6%) | — |
| `cap_v23_paired_full_cvar20_sm10` | `val_auroc` (`ep3.0`) | 0.6292 | **0.6534** | 0.5804 | +3.55 | 0.821 | 21.4/22.2/23.8/22.2/23.0/25.4/18.2 (58.9/80.7, 34%) | 17.6/17.6/17.6/21.2/**25.9**/20.0/12.9 (44.7/58.8, 4%) | +1.66 / +3.12 |
| `cap_v23_paired_full_botk3` | `val_auroc` (`ep2.5`) | 0.6146 | 0.6252 | 0.5756 | +3.40 | 0.757 | 18.2/18.2/18.2/20.6/16.7/18.2/16.7 (53.2/72.6, 33%) | 14.1/14.1/14.1/17.6/15.3/16.5/9.4 (43.5/60.0, 4%) | +1.79 / +2.64 |

### Deconfounded Genuine-Signal Diagnosis vs P1C / P1D / C009 (`diagnosis_v23.md`, `n=57` `WW-HC` / `90` `TE-M1` / `124` `WW-AG` / `85` `TE-Cap`)

- **Captain genuine signal clearly improved over P1C & P1D:** `cap_v23_paired_full_sm10@ep3.0` & `sm05@ep2.5` lift `WW-AG` within-trace `StepAUC` from `0.659` (`P1C sm10`) / `0.656` (`P1D notail_sm05`) to **`0.731–0.755` (`+7–10 pp`)**, exact-onset `OnsetAUC` (`-z[gt]` vs pre-error steps only) from `0.568 / 0.578` to **`0.630–0.652`**, and interior-error (`gt < T-3`, `n=61`) Hit@1 to **`32.8–39.3%` (`FEP`) / `32.8–34.4%` (`FT05`)** (vs `24.7–27.1%` in P1C and `27.1–29.4%` in P1D). On `TE-Cap`, `cap_sm10@ep3.0` hits **`22.4% LD / 27.1% FT05`** (vs `18.8% / 20.0%` P1C, `18.8% / 22.4%` P1D, and `+19 pp` over zero-shot C005 `8.2% / 3.5%`). Val-to-OOD selection on Captain (`n=24`) is highly reliable: `val_int_trim3_auroc → LD/FT05` Spearman = **`+0.8737 / +0.8712`**, `val_pair_acc → FEP` = **`+0.8682`**, `val_auroc → LD/FEP` = **`+0.7999 / +0.8599`**.
- **M1 genuine `StepAUC` improved, while exposing the structural interior-error wall of single-trace causal MIL:** On `WW-HC`, `m1_v23_paired_full_sm10@ep2.0` reaches **`StepAUC = 0.797` / `OnsetAUC = 0.825`** (highest of any model, beating `P1C sm10` `0.759 / 0.772`, `P1D` `0.778 / 0.777`, `c009_cur5_s1` `0.648 / 0.738`, and `c009_cur6_uniq` `0.547 / 0.685`) and reaches **`27.5%` interior-error `FEP` Hit@1** (`n=40`, vs `20.0%` on `c009_cur5_s1`), while `m1_botk3` reaches `29.3%` `PD` (`ep3.0`) / `29.3%` `LD` (`ep2.5`). However, on **`TE-M1` (`n=72` interior vs `18` tail)**, all 4 M1 arms plateau at `10.0–16.7% LD` / `14.4–18.9% PD` (only `6.9–15.3%` on the 72 interior errors), and exact-onset rank (`OnsetAUC 0.604–0.703`, `IntDrop% 0.569–0.646`) actually dips below zero-shot `C005_ep0.0` (`0.737 / 0.674`) as `i-l` grows from `+0.25` to `+4.24–4.81`.
- **Interior vs. Tail gap & Role-Bias asymmetry (key guidance for Pillars 2–5):** Across both systems, raw `LD` wins heavily on tail errors (`gt >= T-3`: `52.9–58.8%` `WW-HC`, `68.4–73.7%` `TE-Cap`) while lagging badly on interior errors (`gt < T-3`: `7.5–12.5%` `WW-HC`, `7.6%` `TE-Cap`, `6.9–11.1%` `TE-M1`), whereas onset-based `FEP` / `FT05` doubles/triples interior Hit@1 (`27.5%` `WW-HC`, `32.8–39.3%` `WW-AG`, `16.7–19.7%` `TE-Cap`) because `i-l = +3.1 to +4.8` steals `LD`'s argmax. Counterfactual per-split role-mean centering (`Expert+CT` vs `Expert_only` gap `+1.62 to +3.65`) lifts `WW-AG LD` by **`+4.8 to +5.6 pp`** (`25.8% -> 30.6%` on `cap_sm10`; `23.4% -> 29.0%` on `cap_sm05`) and `c009_cur5_s1` `WW-HC` to `38.6%`, but *hurts* `TE-Cap` (`22.4% -> 12.9%`) where `Expert_only` genuinely carries error steps — proving role bias must be reduced during training (e.g., same-task interior contrast & cross-step context), not post-hoc subtraction.
- **What it rules out:** (1) `botk3` on Captain (`WW-AG 18.2–19.1%`, `TE-Cap 14.1%`, `StepAUC 0.591`, `-7 to -11 pp` behind `Soft-Min`); (2) `cvar20_sm10` beating plain `Soft-Min(κ=1.0)` on either system; (3) expecting Pillar 1F data tweaks or single-trace causal MIL pooling alone to break M1's interior `val_int_trim3 ~ 0.49–0.525` / `TE-M1 ~ 18.9%` plateau or close the `+8 to +15 pp` gap to campaign targets (`WW-HC ≥ 32%`, `WW-AG ≥ 45%`, `TE-M1 ≥ 27%`, `TE-Cap ≥ 35%`).
- **What it means for C010 (Pillar 1 Lock Recommendation):** **Lock Pillar 1 data & standardization** on `StandardizeV2.3` (`24k/48k`, `3072` step cap, merged Captain `[Computer_terminal]:` split, symmetric trailing `TERMINATE` stripping) + `prepared_4k_v23` (`4,000` train / `440` val per system) + `build_balanced_paired_batches` + `Soft-Min(κ=1.0)` (with `botk3` as M1 comparator), **skip Pillar 1F**, and move directly to **Pillars 2–5** targeting the two proven bottlenecks: (a) interior same-task sibling contrast (`L_prefix`, Pillar 5) to break the `i-l = +3.1–4.8` late-step monopoly and lift `TE-M1`/`TE-Cap` interior Hit@1, and (b) anti-leakage local lookahead / cross-step representation + calibrated onset (`z_0`) alignment (Pillars 2–4). Awaiting `[RESEARCHER]` review and `"go"` before launching any Pillars 2–5 compute.

## Entry 4 — StandardizeV2.4 Fix & Zero-Retraining Verification (`prepared_4k_v24/`, `2026-12-30 13:38 SGT`)

Following the independent 359-trace GPU benchmark failure audit (`assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/benchmark_failure_audit/audit_report.md`) and raw `TE-M1` `step_records.json` inspection, `[RESEARCHER]` approved fixing all confirmed standardization bugs first before discussing Pillars 2–5. Implemented backward-compatible **StandardizeV2.4** (`src/utils/standardize_v2.py`, `src/utils/agentic_v2.py`, `standardize_v22.py`, `prepare_p1e_v24.py`, `tests/test_standardize_v24.py`) and built zero-confound `assets/experiments/c010_agentic_mil_full/p1e_scaled_clean_p1_push/prepared_4k_v24/` (leaving `prepared_4k_v23/` and `arms_v23/` untouched).

- **Standardization fixes implemented & verified (`48/48` pytest passed on `node21` in `28.70s`; `prepared_4k_v24/` built in `66.16s` via `v24_upgrade_audit.json`):**
  - **Lossless `TE-M1` progress-ledger preservation (`load_te_m1_v24` / `format_te_progress_ledger_json`):** Stopped unwrapping `TE-M1` Orchestrator progress-ledger JSONs (`unwrap_te_instruction_json`), preserving all **`1,217` `Updated Ledger:\n{JSON}`** steps including **`40/40` gold ledger steps** (`is_request_satisfied`, `is_in_loop`, `is_progress_being_made`, `next_speaker`, `instruction_or_question.{reason, answer}`) with `90/90` `gt_local == gt_orig`.
  - **Complete deterministic `TE-M1` Orchestrator role attribution (`is_te_m1_orchestrator_call`):** Fixed **`1,044` mislabeled Orchestrator turns** before observation attachment (including all `68` mislabeled final-answer calls so `TE-M1` is **`90/90 = 100%` Orchestrator-ending**, plus `55` mid-stall fact-sheet/plan turns, removing `10` false WebSurfer screenshot attachments onto Orchestrator fact-sheets while preserving all `586/586` OCR'd images and `ComputerTerminal` stdout attachments).
  - **Inline `[ComputerTerminal]:` action-protection split (`src/utils/agentic_v2.py`):** Protected `Updated Ledger:\n{JSON}` before `\n\n[ComputerTerminal]:` from head/tail truncation on any role.
  - **Symmetric `te_m1_view_v24` in M1 train & val (`prepared_4k_v24/m1/`):** Upgraded the exact same `4,000` train / `440` val traces (`1,997` `te_m1_view_v24` + `2,003` `ww_hc_view`) to **`100.0%` (`4,000/4,000` train, `440/440` val) `Updated Ledger:\n{JSON}` coverage** (`19,044` delegations replaced 1-for-1, `1,793` final `is_request_satisfied=true` ledgers inserted before final synthesis, `2,802` `ComputerTerminal` steps merged inline, `0` standalone CT steps in `te_m1_view_v24`, `0` empty steps).
  - **Trailing empty-step hygiene (`strip_trailing_empty=True`):** Stripped the `2` dead `""` trailing steps exposed on `ww_ag_36` and `ww_ag_99` after `TERMINATE` stripping (`0` empty steps across all `359` eval and `8,880` train/val traces; `124/126` `ww_ag` `gt_preserved` unchanged).

- **Zero-retraining GPU sanity check on `node06` (`1× H100`, `857.0s`, `stdv24_zero_retrain_check/stdv24_check_results.json`, `.done` verified):** Scoring existing V2.3-trained checkpoints directly on `prepared_4k_v24/` eval splits (`LD / LD0 / PD / PDm / FEP / FT05 / Neg` Top-1 %):
  - `m1_sm10@ep2.0` (`te_m1_v23_base -> te_m1_v24_full`): **`13.3/13.3/11.1/12.2/5.6/7.8/12.2`** (`LD W1 23.3%`, `PD W1 16.7%`, `Coder=-1.18`) → **`18.9/17.8/16.7/17.8/3.3/6.7/8.9`** (**`+5.6 pp` `LD`/`PD`/`PDm` Top-1**, **`LD W1 34.4% [+11.1 pp]`**, **`PD W1 27.8% [+11.1 pp]`**, `Coder=+0.28` [+1.46 logit recovery!]).
  - `m1_sm10@ep3.0` (`te_m1_v23_base -> te_m1_v24_full`): **`11.1/11.1/15.6/13.3/6.7/11.1/10.0`** (`LD T3 26.7%`, `W1 20.0%`, `Coder=-0.80`) → **`16.7/16.7/16.7/14.4/7.8/12.2/10.0`** (**`+5.6 pp` `LD` Top-1**, **`LD T3 32.2% [+5.5 pp]`**, **`LD W1 31.1% [+11.1 pp]`**, **`Coder=+1.66` [+2.45 logit recovery, now matching `WebSurfer +1.63`!]**).
  - `m1_botk3@ep3.0` (`te_m1_v23_base -> te_m1_v24_full`): **`12.2/12.2/15.6/13.3/7.8/14.4/12.2`** (`W1 20.0%`, `Coder=+0.14`) → **`14.4/14.4/12.2/12.2/7.8/11.1/8.9`** (**`+2.2 pp` `LD` Top-1**, `W1 23.3% [+3.3 pp]`, **`Coder=+2.53` [+2.40 logit recovery!]**).
  - `ww_hc_v24` (`m1_botk3@ep3.0`: `27.6% LD / 29.3% FEP`, `T3/T5 43.1/48.3%`) and `ww_ag_v24` (`cap_sm10@ep3.0`: `25.4% LD / 29.4% FEP`, `0` empty steps) verified intact with zero regressions.
- **Key insight:** The previously mysterious M1 `Coder` negative logit bias on `TE-M1` (`-1.18` to `+0.14`) was an artifact of TraceElephant mis-tagging `9` failed Orchestrator final-answer turns as `Coder`; fixing Orchestrator role attribution lifted `Coder` mean logit by `+1.46` to `+2.45` straight back in line with `WebSurfer`/`Orchestrator`!
- **What it rules out:** Any remaining `TE-M1` ledger-erasure, mislabeled final-answer role, or empty-trailing-step defects in `StandardizeV2.4`. Ready to discuss Pillars 2–5 next steps with `[RESEARCHER]` (no training runs launched).
