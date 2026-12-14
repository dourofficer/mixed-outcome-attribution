# Clean ActPRM K=2 Pool Summary

## Task Filtering Funnel (starting from `198,558` valid `exact_k = 2` tasks)

| Stage | Surviving Tasks | Surviving Traces | Dropped Tasks |
| --- | ---: | ---: | ---: |
| Stage 1 (`3–30` steps, `≤12k` chars, `gold_answer`, `exact_k=2`) | 198,558 | 397,116 | — |
| Filter A (drop MCQ `A–E`, `Yes/No`, `True/False`) | 162,886 | 325,772 | -35,672 |
| Filter B (drop long/prose/array/unparseable `gold_answer`) | 134,987 | 269,974 | -27,899 |
| Filter C (require extractable `\boxed{...}` in last 2 steps) | 133,952 | 267,904 | -1,035 |
| Filter D (drop `outcome_y` vs. `first_error_step` disagreements, both rollouts) | **82,731** | **165,462** | -51,221 |

## Grader Upgrade Impact (on all traces passing Filters A–C, before Filter D)

- Old regex/numeric grader (`splits.py`): disagreement = **28.93%** (`y=0, fe=-1` = `47,557`, `y=1, fe>=0` = `29,949`)
- Upgraded symbolic grader (`math_grader.py`): disagreement = **26.42%** (`y=0, fe=-1` = `36,809`, `y=1, fe>=0` = `33,966`)

## Resulting Clean Pool Splits (strictly task-disjoint from locked `actprm_auto_outcome_k2_v1` `val` & `test`)

| Pool Split | Tasks | Traces | Pass (%) | Fail | Mixed Tasks (%) | All-Pass | All-Fail | Early Fails (%) | Steps Mean/Med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_pool` | **80,710** | **161,420** | 73,815 (45.7%) | 87,605 | **11,659** (14.4%) | 31,078 | 37,973 | 82,230 (93.9%) | 8.9 / 8 |
| `locked_val_clean` | **1,192** | **2,384** | 1,095 (45.9%) | 1,289 | **155** (13.0%) | 470 | 567 | 1,204 (93.4%) | 8.7 / 8 |
| `locked_test_clean` | **829** | **1,658** | 812 (49.0%) | 846 | **108** (13.0%) | 352 | 369 | 800 (94.6%) | 8.8 / 8 |
