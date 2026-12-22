---
id: D009
title: How far C005's standard Soft-Min MIL (Qwen3.5-9B LoRA, kappa=1) transfers to backtracking Long-CoTs when trained on OpenR1-Math-220k and benchmarked on DeltaBench
parents: [D006]
status: open
campaign: docs/campaigns/2026-12-15-C008_longcot_deltabench_pilot
---

## Question

Following D006's finding that single-loss Length-Invariant Soft-Min MIL ($\kappa=1$) on `Qwen3.5-9B` LoRA recovers 87–96% of step-supervised oracles on linear math CoT benchmarks (ActPRM, PRM800K, ProcessBench), this pilot tests how far that exact recipe transfers to complex Long-CoT reasoning with organic backtracking, reflection, and strategy shifts when trained on 10,000 clean mixed-outcome DeepSeek-R1 rollouts (`open-r1/OpenR1-Math-220k`, 5,000 pass/fail pairs) and evaluated on **DeltaBench** (in-domain Math plus OOD Code, PCB, and General Reasoning) against zero-shot C005 short-CoT MIL, `Qwen2.5-Math-PRM-7B`, `Skywork-o1-Open-PRM-7B`, and `Qwen3.5-{9B, 27B}` reasoning critics under official Section Macro-F1, `Section@1`, and secondary paragraph-level `Step@1`. Kill bar: None (diagnostic pilot; multi-domain `SYNTHETIC-1` training, Hard2Verify, and backtracking-aware MIL modifications are deferred pending pilot diagnostics).
