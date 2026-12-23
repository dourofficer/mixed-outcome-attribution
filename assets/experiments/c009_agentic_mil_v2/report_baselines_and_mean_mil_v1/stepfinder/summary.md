# StepFinder (Zhu et al., KDD 2026) Baseline Reproduction Summary

- Backbone: `/export/home3/thanhdo/hub/Qwen/Qwen3-Embedding-0.6B` (last-token pooling, `content_dim=128`, `agent_dim=32`, `max_length=8192`)
- Seeds: `[6, 20, 42]` (std reported as population std `ddof=0` matching ReCast Table 1; sample std `ddof=1` also saved in `results.json`)
- Zero evaluation leakage verified against all 58 `WW-HC` and 90 `TE-M1` (`74` GAIA + `16` AB) tasks (exact + `task_id` + 35-char prefix + substring + token Jaccard `>= 0.5`).

## Results (Top-1 / Top-3 / Top-5 Accuracy, %)

| Run (Dataset × Preset) | Level | WW-HC (n=58) T1 / T3 / T5 | TE-M1 Pooled (n=90) T1 / T3 / T5 | TE-GAIA (n=74) T1 | TE-AB (n=16) T1 |
| --- | --- | --- | --- | --- | --- |
| `wwpro_m1_clean__recast_f3` | `L0_raw` | 8.05 ± 2.93 / 13.22 ± 2.93 / 21.84 ± 3.25 | 5.56 ± 0.91 / 10.74 ± 1.39 / 19.63 ± 2.77 | 5.86 ± 0.64 | 4.17 ± 2.95 |
| `wwpro_m1_clean__recast_f3` | `L4_keep_te` | 8.62 ± 2.82 / 17.82 ± 5.86 / 25.86 ± 2.82 | 5.56 ± 1.81 / 11.11 ± 2.40 / 19.63 ± 1.39 | 5.86 ± 1.69 | 4.17 ± 2.95 |
| `wwpro_m1_clean__stepfinder_hc` | `L0_raw` | 14.37 ± 3.25 / 24.71 ± 2.15 / 35.63 ± 2.15 | 5.56 ± 0.00 / 17.04 ± 3.43 / 30.37 ± 3.67 | 5.41 ± 0.00 | 6.25 ± 0.00 |
| `wwpro_m1_clean__stepfinder_hc` | `L4_keep_te` | 13.22 ± 0.81 / 30.46 ± 0.81 / 39.66 ± 3.72 | 5.19 ± 0.52 / 20.37 ± 2.28 / 31.11 ± 3.95 | 4.95 ± 0.64 | 6.25 ± 0.00 |
| `recast_clean__recast_f3` | `L0_raw` | 4.60 ± 1.63 / 17.82 ± 2.15 / 35.06 ± 1.63 | 5.93 ± 1.39 / 18.89 ± 6.35 / 36.67 ± 12.21 | 6.76 ± 1.10 | 2.08 ± 2.95 |
| `recast_clean__recast_f3` | `L4_keep_te` | 4.02 ± 2.15 / 20.11 ± 2.15 / 36.78 ± 5.86 | 3.70 ± 0.52 / 14.44 ± 1.57 / 28.89 ± 3.27 | 4.05 ± 0.00 | 2.08 ± 2.95 |
| `wwpro_m1_plus_recast_clean__recast_f3` | `L0_raw` | 8.05 ± 1.63 / 18.97 ± 2.44 / 29.31 ± 8.79 | 8.15 ± 2.28 / 19.26 ± 3.43 / 34.07 ± 1.89 | 8.56 ± 2.78 | 6.25 ± 0.00 |
| `wwpro_m1_plus_recast_clean__recast_f3` | `L4_keep_te` | 9.77 ± 0.81 / 17.24 ± 2.82 / 27.01 ± 0.81 | 7.78 ± 0.91 / 16.67 ± 2.40 / 30.37 ± 2.10 | 8.11 ± 1.10 | 6.25 ± 0.00 |
| `tracertraj_clean__recast_f3` | `L0_raw` | 8.05 ± 2.93 / 18.39 ± 2.93 / 29.31 ± 2.82 | 5.93 ± 2.62 / 14.44 ± 3.95 / 24.81 ± 3.43 | 5.86 ± 2.30 | 6.25 ± 5.10 |
| `tracertraj_clean__recast_f3` | `L4_keep_te` | 9.77 ± 4.53 / 21.26 ± 3.25 / 31.03 ± 1.41 | 4.44 ± 1.57 / 14.07 ± 4.09 / 22.96 ± 4.29 | 4.50 ± 1.27 | 4.17 ± 2.95 |
| `pooled_clean__recast_f3` | `L0_raw` | 6.32 ± 2.15 / 16.67 ± 3.54 / 27.01 ± 1.63 | 7.41 ± 0.52 / 25.19 ± 4.29 / 37.78 ± 3.27 | 8.11 ± 0.00 | 4.17 ± 2.95 |
| `pooled_clean__recast_f3` | `L4_keep_te` | 8.62 ± 2.44 / 16.67 ± 4.06 / 28.74 ± 5.86 | 5.56 ± 1.81 / 15.56 ± 0.91 / 26.67 ± 2.40 | 5.86 ± 2.30 | 4.17 ± 2.95 |
| `pooled_clean__stepfinder_hc` | `L0_raw` | 11.49 ± 4.06 / 25.86 ± 3.72 / 34.48 ± 4.88 | 4.44 ± 1.81 / 17.78 ± 4.16 / 28.52 ± 5.90 | 4.50 ± 1.69 | 4.17 ± 2.95 |
| `pooled_clean__stepfinder_hc` | `L4_keep_te` | 12.07 ± 2.82 / 26.44 ± 2.93 / 39.66 ± 3.72 | 6.67 ± 0.91 / 16.67 ± 2.40 / 25.19 ± 1.89 | 7.21 ± 0.64 | 4.17 ± 2.95 |
