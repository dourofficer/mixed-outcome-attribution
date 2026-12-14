# Worklog: `prep_processbench`

## 2026-12-08 — Normalize `Qwen/ProcessBench` into frozen setup `processbench_v1`

```
Run:      Download and normalize Qwen/ProcessBench (GSM8K, MATH, OlympiadBench, Omni-MATH) into unified JSONL for zero-shot OOD evaluation
Command:  bash scripts/experiments/c004_lora_outcome_attribution/prep_processbench/script.sh
Needs:    0 GPUs (CPU), ~10 seconds
Writes:   assets/experiments/c004_lora_outcome_attribution/prep_processbench/{processbench_test.jsonl,stats.json}
Smoke:    passed, 64 traces (16 per subset), 14s, CPU
Resume:   yes, skips if .prepare.done and processbench_test.jsonl exist
Decides:  enables zero-shot OOD localization and official ProcessBench F1 evaluation for C004
```

### What was run
Normalized all four `Qwen/ProcessBench` splits into the repo's unified rollout schema matching `prm800k_splits.jsonl` and `actprm_splits.jsonl`, backed by shared evaluation utilities in `src/utils/processbench_eval.py` (3/3 unit tests passing in `src/experiments/c004_lora_outcome_attribution/prep_processbench/tests/test_processbench.py`).

### Result
Artifact: `assets/experiments/c004_lora_outcome_attribution/prep_processbench/processbench_test.jsonl` (verified 3,400 rows; `stats.json` and `.done` present; `setup/dataset/processbench_v1.yaml` unchanged under `config check`).

| Subset | Total | Erroneous (`label >= 0`) | Correct (`label == -1`) | Mean steps | Max steps |
|---|---:|---:|---:|---:|---:|
| `gsm8k` | 400 | 207 | 193 | 5.21 | 16 |
| `math` | 1,000 | 594 | 406 | 6.51 | 32 |
| `olympiadbench` | 1,000 | 661 | 339 | 8.82 | 47 |
| `omnimath` | 1,000 | 759 | 241 | 8.29 | 35 |
| **Overall** | **3,400** | **2,221** | **1,179** | — | — |

### Insight & what it rules out
Provides a clean, strictly held-out 3,400-trace math CoT OOD benchmark with exact step boundaries and both erroneous and all-correct trajectories. Rules out nothing on its own; unblocks `gen_ab_sft_pilot`.
