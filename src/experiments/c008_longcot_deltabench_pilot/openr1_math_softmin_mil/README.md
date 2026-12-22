# Experiment 3: `openr1_math_softmin_mil`

Trains 1 `Qwen3.5-9B` LoRA model with C005's exact Length-Invariant Soft-Min MIL ($\kappa=1$) on the curated 10k `OpenR1-Math-220k` Mixed split (`5k` DeepSeek-R1 pass/fail pairs, `max_seq_len=8192`) and evaluates in-process on DeltaBench v1 (`eval_max_seq_len=16384`).

## How to Run
```bash
SMOKE=1 bash scripts/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil/script.sh
bash scripts/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil/script.sh
```
