---
id: D009
title: In-domain Long-CoT Soft-Min MIL (OpenR1-Math-220k) fails to match zero-shot short-CoT MIL on DeltaBench (0.205 vs 0.259 F1) and collapses 4x on multi-reflection traces via Recovery Inoculation; zero-shot C005 ranks top across all 14 untruncated baselines, and Long-CoT work is parked
parents: [D006]
status: failed
campaign: docs/campaigns/2026-12-15-C008_longcot_deltabench_pilot
---

## Question

Following D006's finding that single-loss Length-Invariant Soft-Min MIL ($\kappa=1$) on `Qwen3.5-9B` LoRA recovers 87–96% of step-supervised oracles on linear math CoT benchmarks (ActPRM, PRM800K, ProcessBench), this pilot tests how far that exact recipe transfers to complex Long-CoT reasoning with organic backtracking, reflection, and strategy shifts when trained on 10,000 clean mixed-outcome DeepSeek-R1 rollouts (`open-r1/OpenR1-Math-220k`, 5,000 pass/fail pairs) and evaluated on **DeltaBench** (in-domain Math plus OOD Code, PCB, and General Reasoning) against zero-shot C005 short-CoT MIL, `Qwen2.5-Math-PRM-7B`, `Skywork-o1-Open-PRM-7B`, and `Qwen3.5-{9B, 27B}` reasoning critics under official Section Macro-F1, `Section@1`, and secondary paragraph-level `Step@1`. Kill bar: None (diagnostic pilot; multi-domain `SYNTHETIC-1` training, Hard2Verify, and backtracking-aware MIL modifications are deferred pending pilot diagnostics).

## Ruling

Closed as **`failed`** on 2026-12-22 with [RESEARCHER] approval; do not pursue in-domain Long-CoT Soft-Min MIL or further Long-CoT directions for now. Even after 100%-certified-gold think-only curation (`openr1_math_cert_12k_v2`) and decoupled-gradient optimization fixes (`iter1_softmin_opt`, `val_auc 0.651` / `pair_acc 0.672`), in-domain Long-CoT binary-outcome Soft-Min MIL ($\kappa=1$) caps at `0.205` Macro-F1 / `0.154–0.167` Sec@1 / `0.628` Sec-AUROC with `+0.24–0.33` late-position drift and collapses `4×` on multi-reflection traces (`17.8% -> 9.9% -> 4.5%` Sec@1), mirroring MC-value `Skywork-o1-PRM-7B` (`0.174` F1 / `0.142` Sec@1) via Recovery Inoculation / Reflection Reset. By contrast, zero-shot short-CoT `C005` Soft-Min MIL (`sec_min_drop`, `9B`, zero step labels) transfers directly to DeltaBench and ranks **#1 across all 14 evaluated models on every untruncated metric** (`0.259` Err F1, `22.71/25.56` Union F1, `23.2%` Sec@1 flat across `nR=0/1/2+` at `23.3/22.9/22.7%`, `66.2%` Sec-AUROC, bias `+0.017`), outperforming step-supervised `Qwen2.5-Math-PRM-72B` (`23.10` Err F1, `19.0%` Sec@1) and all 6 reproduced open-weight LLM critics (`Qwen2.5-32B-Instruct` `19.31` Err F1, `Llama-3.1-8B-Instruct` `17.93` Err F1). Always report untruncated metrics alongside DeltaBench's official scores, because official `evaluation.py`'s `x <= max(E)` oracle filter discards `43.4%–53.1%` of critic predictions and rewards late-position bias.

Evidence: `assets/experiments/c008_longcot_deltabench_pilot/{data_curation_openr1_math_v2,openr1_math_softmin_mil_v2,openr1_math_softmin_mil_v3,iter1_softmin_opt,iter2_noterm_softmin,deltabench_baselines,deltabench_paper_repro}/summary.md` and worklogs under `docs/campaigns/2026-12-15-C008_longcot_deltabench_pilot/worklogs/`.

## Rules out

- Using raw `OpenR1-Math-220k` `correctness_math_verify == False` (`~60%+` false negatives), uncertified single-rollout `score == 0.0` pools (e.g., `SYNTHETIC-1`, `~75%` corrupted-gold false negatives), or post-`</think>` summaries as `y=0` supervision for DeltaBench Long-CoT training.
- Frozen-backbone `StepValueHead` linear probing on Long-CoTs (`0.565` val AUROC, `0.147` F1) and invoking `set_active_adapter` without explicit `trainable=True` or decoupled LoRA/head gradient clipping.
- Standard in-domain binary-outcome Soft-Min MIL ($\kappa=1$) on backtracking Long-CoTs outperforming zero-shot short-CoT Soft-Min MIL (`0.205` vs `0.259` Macro-F1; `0.154–0.167` vs `0.232` Sec@1; `4×` collapse on multi-reflection traces).
- Hard terminal/`\boxed{}` step masking from step 1 (`iter2_noterm_softmin`) as a fix for Long-CoT late drift (reduced bias `+0.33 -> +0.23` but regressed val AUROC by `-4.0` pts and degraded every DeltaBench readout).
- Evaluating DeltaBench solely under official `x <= max(E)`-filtered metrics without untruncated reporting (`43.4%–53.1%` of critic predictions silently dropped; below-random `Skywork-7B` `43.3%` AUROC inflated to `30.91%` truncated HR@1).

## Left open

- Base-model vintage controls (`Qwen3.5-9B` zero-shot critic and/or `Qwen2.5-7B-Instruct` short-CoT Soft-Min MIL) to separate backbone vintage from training recipe on DeltaBench.
- Controlled synthetic backtracking-injection sweep ($p_{\text{bt}} \in \{0\%, 25\%, 50\%, 100\%\}$) on clean short-CoT for a confounder-free causal proof of Recovery Inoculation.
- Backtracking-/recovery-aware Long-CoT MIL objectives or multi-domain Long-CoT training (`SYNTHETIC-1`, Hard2Verify), currently parked.
