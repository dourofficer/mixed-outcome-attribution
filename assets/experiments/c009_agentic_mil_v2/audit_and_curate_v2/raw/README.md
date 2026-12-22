---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- agent-trajectories
- magentic-one
- multi-agent
- qwen3.5
- failure-attribution
- mixed-outcome-mil
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
---

# nguyenthanhdo/trajectories-v2

Benchmark-aligned, reliably-graded (`graders_v2`), leakage-free (0% GAIA / 0% AssistantBench) mixed-outcome Magentic-One trajectory corpus (`magentic_one_te_v5` on local `Qwen3.5-27B`) combining adaptive root rollouts and shared-prefix branched siblings.

## Summary

- **Total trajectories:** `11,092` (`11,092` root + `0` shared-prefix branches) across `2,958` unique tasks (Parquet: `68.9 MB`)
- **Kept genuine-error fails / passes (`graders_v2`):** `1,299` genuine fails (`650` max-rounds timeouts flagged via `fail_timeout`), `5,868` passes
- **Mixed-outcome tasks (`graders_v2`):** `787` (`1,838` pass×fail pairs); **strict mixed:** `732` (`1,678` strict pairs)
- **Branched mixed tasks:** `0` tasks with shared-prefix forks (`0` shared-prefix contrastive pairs)
- **Eval leakage check:** `{'leakage_sources_present': [], 'question_overlaps': {'who_and_when_hc': 0, 'traceelephant_m1_gaia': 0, 'traceelephant_m1_ab': 0, 'mp_bench_m1_gaia': 0}}`

### Breakdown by Source

| Source | Tasks | Trajectories (root/branch) | Passes | Fails kept | Mixed v2 | Strict mixed | Strict pairs | Branched mixed | Shared-prefix pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dabench` | 235 | 1,113 (1113/0) | 877 | 76 | 41 | 41 | 128 | 0 | 0 |
| `dsqa` | 900 | 3,214 (3214/0) | 630 | 508 | 300 | 300 | 609 | 0 | 0 |
| `fanoutqa` | 309 | 1,092 (1092/0) | 201 | 78 | 50 | 50 | 99 | 0 | 0 |
| `frames` | 337 | 1,193 (1193/0) | 841 | 155 | 102 | 102 | 238 | 0 | 0 |
| `math` | 455 | 1,890 (1890/0) | 1,791 | 65 | 43 | 43 | 140 | 0 | 0 |
| `taskcraft` | 475 | 1,571 (1571/0) | 1,026 | 242 | 159 | 104 | 203 | 0 | 0 |
| `webwalkerqa` | 247 | 1,019 (1019/0) | 502 | 175 | 92 | 92 | 261 | 0 | 0 |

### Breakdown by Experiment

| Experiment | Tasks | Trajectories | Passes kept | Fails kept | Branches | Med prompt / comp tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `m1_rollouts_v1_1_mixed250` | 558 | 2,222 | 1,821 | 189 | 0 | 19,607 / 3,433 |
| `m1_rollouts_v1_2_webtopup` | 304 | 1,176 | 784 | 186 | 0 | 76,533 / 4,890 |
| `rollouts_v2_adaptive` | 2373 | 7,694 | 3,263 | 924 | 0 | 262,225 / 8,301 |

## Quick MIL Usage

```python
from datasets import load_dataset

ds = load_dataset("nguyenthanhdo/trajectories-v2", split="train")

# Keep verified passes and genuine-error fails from strict mixed-outcome tasks
mil_strict = ds.filter(lambda x: x["task_is_mixed_strict_v2"] and (x["is_strict_pass"] or x["keep_fail"]))

# Optional: cap or exclude max-rounds timeouts via x['fail_timeout']
mil_non_timeout = mil_strict.filter(lambda x: not x["fail_timeout"])
```

## Quality & Hygiene Guarantees

- **Grading (`graders_v2`):** deterministic fixes (`math_equiv` order-insensitive set matching; `dabench_fields` 2% numeric tolerance + trailing-zero list near-miss drop) plus dual-judge generic cross-check on judge-graded sources (`disputed_fail` and `near_miss` excluded from `keep_fail`).
- **Genuine-error filtering:** fails enter `keep_fail` only when `grade_status == 'graded'`, `has_rollout_error == False`, `judge_parse_ok == True`, cross-check agreed (`not disputed_fail`), not a `near_miss`, and the task has `>= 1` passing sibling (`task_n_pass_v2 > 0`). All rows remain in the Parquet with `drop_reason` populated.
- **Canonical schema:** every row has `messages[0]['source'] == 'user'`, agent vocabulary restricted to `{user, MagenticOneOrchestrator, WebSurfer, FileSurfer, Coder, ComputerTerminal}`, `>= 1` agent step, zero raw base64 images, and zero duplicate `(task_id, messages)` fingerprints.
- **Zero eval leakage:** GAIA and AssistantBench are excluded by construction, and normalized-question overlap against Who&When Hand-Crafted, TraceElephant M1 (GAIA & AssistantBench), and MP-Bench MagenticOne_GAIA is verified to be `0`.
- **Branch metadata:** when shared-prefix branches are present, provenance (`is_branch`, `parent_trajectory_id`, `fork_idx`, `fork_rel_pos`) lives strictly in metadata columns, never in step text or labels.
