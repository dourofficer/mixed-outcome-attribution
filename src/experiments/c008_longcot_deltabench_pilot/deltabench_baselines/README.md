# Experiment 2: `deltabench_baselines`

Benchmarks all C008 baselines on DeltaBench v1 under official Section Macro-F1, `Section@1`, `Section-Hit@1`, Section AUROC, and secondary paragraph-level `Step@1`:
- `heuristics` (CPU: first, last, char length, paragraph count, random)
- `c005_softmin_zeroshot` (C005 winning `Qwen3.5-9B` LoRA Soft-Min MIL checkpoint, zero-shot)
- `qwen25_math_prm_7b` (`Qwen/Qwen2.5-Math-PRM-7B`)
- `skywork_o1_prm_7b` (`Skywork/Skywork-o1-Open-PRM-Qwen-2.5-7B`)
- `qwen35_9b_reasoning` (`Qwen3.5-9B` reasoning mode section critic)
- `qwen35_27b_reasoning` (`Qwen3.5-27B` reasoning mode section critic)

## How to Run
```bash
SMOKE=1 METHODS="heuristics" bash scripts/experiments/c008_longcot_deltabench_pilot/deltabench_baselines/script.sh
METHODS="heuristics c005_softmin_zeroshot" bash scripts/experiments/c008_longcot_deltabench_pilot/deltabench_baselines/script.sh
```
