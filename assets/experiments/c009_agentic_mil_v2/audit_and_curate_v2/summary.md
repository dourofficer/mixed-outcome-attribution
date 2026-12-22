# C009 `audit_and_curate_v2` — Quality & Benchmark-Alignment Audit

- **Smoke:** `False`
- **Eval Leakage Overlaps (train/val vs OOD benchmarks):** `{'who_and_when_hc': 0, 'traceelephant_m1_gaia': 0, 'traceelephant_m1_ab': 0, 'mp_bench_m1_gaia': 0}` (all verified `0`).

## 1. Curations & Val Split vs. OOD Benchmarks (Scale, Length Shortcut & Timeout Alignment)

| Cohort | Traces (Pass/Fail) | Tasks (Mixed) | Pairs | Timeout Fail % | Med Steps (P / F) | Len-Only AUROC | Pair P(F>P) / Med F/P | Web-Hybrid % |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `val_mixed` | 356 (168/188) | 110 (110) | 263 | 55.9% | 20.0 / 43.0 | 0.6733 | 55.9% / 1.075 | 86.0% |
| `cur1_strict_mixed` | 1955 (933/1022) | 622 (622) | 1415 | 48.2% | 23.0 / 38.0 | 0.6239 | 52.4% / 1.048 | 85.9% |
| `cur2_web_aligned_mixed` | 1499 (784/715) | 549 (549) | 983 | 35.0% | 24.0 / 28.0 | 0.5385 | 49.2% / 1.0 | 91.1% |
| `cur3_shortcut_free_mixed` | 1042 (537/505) | 369 (369) | 707 | 14.8% | 20.0 / 20.0 | 0.5006 | 41.0% / 1.0 | 77.3% |
| `cur4_expanded_web_balanced` | 3201 (1635/1566) | 1433 (549) | 983 | 22.2% | 24.0 / 26.0 | 0.5189 | 49.2% / 1.0 | 95.9% |
| `who_and_when_hc` *(OOD)* | 58 (0/58) | 58 (—) | — | — | — / 31.5 | — | — | 100.0% |
| `traceelephant_m1_gaia` *(OOD)* | 74 (0/74) | 74 (—) | — | — | — / 24.5 | — | — | 100.0% |
| `traceelephant_m1_ab` *(OOD)* | 16 (0/16) | 16 (—) | — | — | — / 39.5 | — | — | 100.0% |
| `mp_bench_m1_gaia` *(OOD)* | 100 (0/100) | 100 (—) | — | — | — / 32.5 | — | — | 100.0% |

## 2. Agent-Role Mix & Action vs. Tool-Output Token Structure (Why Step Pooling Matters)

| Cohort | Orch % | WebSurfer % | Coder/Asst % | FileSurfer % | Terminal % | ToolOut Steps % | WS ToolOut % | WS Med Action / Total Chars | Mistake-Agent Top-2 (OOD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `val_mixed` | 54.1% | 34.1% | 3.0% | 0.3% | 8.5% | 33.6% | 93.8% | 70 / 3062 | — |
| `cur1_strict_mixed` | 54.1% | 36.9% | 2.9% | 0.3% | 5.9% | 35.7% | 93.7% | 70 / 3066 | — |
| `cur2_web_aligned_mixed` | 54.1% | 37.6% | 2.6% | 0.3% | 5.5% | 36.4% | 93.9% | 70 / 3126 | — |
| `cur3_shortcut_free_mixed` | 54.8% | 36.2% | 3.1% | 0.2% | 5.7% | 35.3% | 94.8% | 71 / 3186 | — |
| `cur4_expanded_web_balanced` | 54.2% | 38.5% | 2.7% | 0.2% | 4.4% | 37.0% | 94.0% | 72 / 3127 | — |
| `who_and_when_hc` | 77.8% | 19.4% | 1.3% | 1.2% | 0.3% | 20.3% | 98.2% | 55 / 2827 | WebSurfer 55%, Orchestrator 33% |
| `traceelephant_m1_gaia` | 35.6% | 54.3% | 3.5% | 6.4% | 0.1% | 30.7% | 38.6% | 810 / 859 | WebSurfer 57%, Orchestrator 35% |
| `traceelephant_m1_ab` | 19.5% | 80.5% | 0.0% | 0.0% | 0.0% | 34.7% | 39.9% | 861 / 926 | WebSurfer 88%, Orchestrator 12% |
| `mp_bench_m1_gaia` | 56.1% | 33.5% | 3.6% | 3.8% | 3.0% | 34.0% | 89.9% | 83 / 3418 | Orchestrator 49%, WebSurfer 37% |
