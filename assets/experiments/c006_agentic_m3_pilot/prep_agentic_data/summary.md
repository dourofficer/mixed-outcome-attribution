# C006 `prep_agentic_data` Summary

- **Smoke:** `False`
- **Train Option A (`train_trajectories_optA.jsonl`):** `1840` traces (`1183` pass / `657` fail; `1656` web/coding + `184` math = `10.0%` math; `115` timeout fails / `542` non-timeout fails; `0` GAIA).

| Source | Total | Pass | Fail | Fail (Timeout) |
| --- | ---: | ---: | ---: | ---: |
| `dabench` | 535 | 345 | 190 | 3 |
| `dsqa` | 208 | 101 | 107 | 49 |
| `frames` | 308 | 231 | 77 | 8 |
| `math` | 184 | 87 | 97 | 0 |
| `taskcraft` | 357 | 265 | 92 | 32 |
| `webwalkerqa` | 248 | 154 | 94 | 23 |

## OOD Evaluation Splits (Verified `0` Leakage)

| Split | Traces | Med Scoreable Steps | Max Steps | Overlap w/ Train |
| --- | ---: | ---: | ---: | ---: |
| `who_and_when_hc` | 58 | 31.5 | 129 | 0 |
| `traceelephant_m1_gaia` | 74 | 24.5 | 50 | 0 |
| `traceelephant_m1_ab` | 16 | 39.5 | 48 | 0 |
| `mp_bench_m1_gaia` | 100 (maj>=2: 88, union: 100) | 32.5 | 43 | 0 |
