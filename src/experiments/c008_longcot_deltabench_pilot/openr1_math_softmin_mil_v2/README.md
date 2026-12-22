# `openr1_math_softmin_mil_v2`

Trains 1 `Qwen3.5-9B` LoRA model using C005's exact Length-Invariant Soft-Min MIL ($\kappa=1$) recipe on the ultra-clean v2 10k think-only DeepSeek-R1 Long-CoT Math split (`openr1_math_clean_10k_v2`) and evaluates on `DeltaBench v1`.

## Fixes over v1

- Trains on `openr1_math_clean_10k_v2` (`~98%+` label purity, think-only format matching DeltaBench directly, zero source/length shortcut, 100% pure-Mixed OpenR1 validation split).
- Groups pairs strictly by unique `pair_id` (supporting both same-problem Mixed pairs and exact-matched Disjoint pairs with an assertion that zero traces are dropped).
- Uses `max_train_tokens: 16384` (~30 GB / 80 GB H100 VRAM) for faster micro-batch packing with mathematically identical gradients over 32 traces per optimizer step.

## Running

```bash
SMOKE=1 bash scripts/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v2/script.sh
bash scripts/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v2/script.sh
```
