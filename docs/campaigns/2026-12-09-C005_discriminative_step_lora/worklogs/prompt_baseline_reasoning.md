# Worklog: prompt_baseline_reasoning (C005 Reasoning-Mode Prompting Critic)

## Run card

```text
Run:      C005 frozen Qwen3.5-9B zero-shot reasoning-mode prompting critic (enable_thinking=True, max_think_tokens=1536) on stratified PRM800K test, ProcessBench OOD, and ActPRM OOD
Command:  sbatch scripts/experiments/c005_discriminative_step_lora/prompt_baseline_reasoning/job.sbatch  (Slurm 1136476, PA100q node02)
Needs:    4x A100 (PA100q), 01:19:17 wall-clock
Writes:   assets/experiments/c005_discriminative_step_lora/prompt_baseline_reasoning/{scores,results.json,summary.md}
Smoke:    passed, 48 traces (16/split, max_think_tokens=64), 4x A100 (PA100q node03)
Resume:   yes, skips finished trace IDs per shard
Decides:  None (CoT LLM-judge reference bar and accuracy-vs-compute trade-off; kill bar = None)
```

## What was run

Scored frozen `Qwen/Qwen3.5-9B` in `bfloat16` (`setup/model/qwen35_9b_judge_v1.yaml`) with `enable_thinking=True` (`max_think_tokens=1536`, `temperature=0.6`, `top_p=0.95`, `top_k=20`, `gen_batch_size=16` sorted by prompt length) followed by exact prefix-cached candidate log-probability scoring over `"None"` and `"Step 1..T"` (closing `</think>\n\n` automatically if the thinking budget was reached) across stratified `800`-trace evaluation subsets (`seed=20261210`) of `prm800k_test` (`800` labeled failures, `775` early), `processbench_test` (`800` traces = `200` per subset: `507` erroneous, `293` correct), and `actprm_test` (`800` labeled failures, `738` early) — `2,400/2,400` rows verified across 12 shard files, `.done` present.

## Results

Artifact paths: [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/prompt_baseline_reasoning/results.json), [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/prompt_baseline_reasoning/summary.md).

- **PRM800K test (`n=800` stratified labeled failures, `775` early):**
  - Step@1 = **`0.645`** (early **`0.646`**, Step@1±1 `0.739`, MRR `0.744`, AUROC-1st **`0.875`**, offset `-0.52`).
  - Mean thinking tokens = `1,528` (`1.6%` closed naturally before the `1,536`-token cap).
- **ProcessBench OOD (`n=800` stratified = `200`/subset: `507` erroneous, `293` correct):**
  - Localization overall Step@1 = **`0.675`** (Step@1±1 `0.793`, MRR `0.795`, AUROC-1st **`0.885`**, offset `-0.60`) — GSM8K `0.827`, MATH `0.748`, OlympiadBench `0.591`, Omni-MATH `0.586`.
  - Official ProcessBench Native Macro F1 (`"None"` vs. `"Step k"` argmax) = **`0.628`** (micro `0.645`, `acc_err = 0.675`, `acc_cor = 0.618`) — GSM8K **`0.820`** (`acc_cor 0.813`), MATH `0.691` (`acc_cor 0.642`), OlympiadBench `0.515` (`acc_cor 0.456`), Omni-MATH `0.487` (`acc_cor 0.417`).
  - Mean thinking tokens = `1,479` (`7.5%` closed naturally before the `1,536`-token cap).
- **ActPRM test (`n=800` stratified labeled failures, `738` early):**
  - Step@1 = **`0.566`** (early **`0.575`**, Step@1±1 `0.705`, MRR `0.706`, AUROC-1st **`0.833`**, offset `-0.81`).
  - Mean thinking tokens = `1,536` (`0.0%` closed naturally before the `1,536`-token cap).

## Insight & what it rules out

Enabling chain-of-thought reasoning (`enable_thinking=True`) dramatically boosts frozen `Qwen3.5-9B`'s zero-shot localization over direct prompting (`0.431 → 0.645` PRM800K, `0.618 → 0.675` ProcessBench, `0.523 → 0.566` ActPRM), even slightly exceeding single-pass step-supervised LoRA (`step_supervised_lora`) on PRM800K (`0.645` vs. `0.608`, 800-trace subset) and ActPRM (`0.566` vs. `0.539`), while remaining slightly below `step_supervised_lora` on ProcessBench localization (`0.675` vs. `0.688`). However, two critical limitations stand out: (1) on **official ProcessBench Macro F1**, reasoning-mode prompting scores **`0.628`** — still **`1.5` points below** our single-pass outcome-only `divergence_aligned` LoRA (`0.643`) and **`7.6` points below** `step_supervised_lora` (`0.704`), because on harder subsets (OlympiadBench `acc_cor = 0.456`, Omni-MATH `acc_cor = 0.417`) the truncated reasoning critic over-predicts errors on correct solutions; and (2) compute cost is ~200× higher (`79.3` min on 4× A100 for 2,400 traces ≈ `7.9` GPU-s/trace vs. ~`0.04` GPU-s/trace for single-pass discriminative LoRA), even while `92.5%–100%` of traces hit the `1,536`-token cap before closing `</think>`.

## What it means for C005

Sharpens the accuracy-vs-compute positioning of C005's single-pass discriminative LoRA: outcome-only `divergence_aligned` LoRA outperforms frozen `Qwen3.5-9B` direct prompting across PRM800K (`0.457` vs. `0.431`) and ProcessBench Macro F1 (`0.643` vs. `0.594`), and even outperforms 1,536-token reasoning-mode prompting on official ProcessBench Macro F1 (`0.643` vs. `0.628`) at ~200× lower inference cost, while reasoning-mode prompting provides an honest upper-compute localization reference (`0.645` PRM800K / `0.675` PB Loc / `0.566` ActPRM). Next up in the Slurm chain: `gate1b_ablation` (`1136477`, currently running on `node02`) and `gate2_actprm_scaleup` (`1136478`, queued).
