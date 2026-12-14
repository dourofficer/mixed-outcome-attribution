# Worklog: prompt_baseline (C005 Arm 0)

## Run card

```text
Run:      C005 Arm 0: frozen Qwen3.5-9B zero-shot direct prompting judge on PRM800K val/test, ProcessBench OOD, ActPRM OOD
Command:  sbatch scripts/experiments/c005_discriminative_step_lora/prompt_baseline/job.sbatch  (Slurm 1136305, PA100q node03)
Needs:    4x A100 (PA100q), 02:05:00 wall-clock
Writes:   assets/experiments/c005_discriminative_step_lora/prompt_baseline/{scores,results.json,summary.md}
Smoke:    passed, 64 traces (16/split), 1.5m, 4x A100 (unbatched hybrid-cache equivalence verified: diff_none=0.00000, diff_steps=0.10150)
Resume:   yes, skips finished trace IDs per shard
Decides:  None (frozen reference bar for C005 trained arms; kill bar = None)
```

## What was run

Scored frozen `Qwen/Qwen3.5-9B` in `bfloat16` (`setup/model/qwen35_9b_judge_v1.yaml`, `enable_thinking=False`) via single-prefill cache-cloning (`candidate_logprobs_kv_clone` in `src/utils/llm_judge.py`, stepping multi-token candidates 1 token at a time so `Qwen3_5GatedDeltaNet` takes its exact single-token recurrent/conv decode path) across all 4 locked C005 splits (`prm800k_val` `1,637/1,637`, `prm800k_test` `2,595/2,595`, `processbench_test` `3,400/3,400`, `actprm_test` `4,000/4,000`; `11,632` total traces verified, `.done` present, `src.utils.config check` clean). Scored both `direct_neutral` (`"None"` vs. `"Step 1..T"`) on all traces and `direct_error_known` (`"Step"` + `" 1..T"`, matching C003's `qwen3_8b_judge_v1`) on all labeled failures.

## Results

Artifact paths: [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/prompt_baseline/results.json), [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/prompt_baseline/summary.md).

- **PRM800K val (`n=1,637`):** Outcome AUROC (neutral log-odds $\mathrm{logsumexp}_k \log P(\text{"Step } k\text{"}) - \log P(\text{"None"})$) = **`0.848`**.
- **PRM800K test (`n=2,013` labeled failures, `1,957` early):**
  - `direct_error_known`: Step@1 = **`0.431`** (early `0.438`, Step@1±1 `0.594`, MRR `0.599`, AUROC-1st **`0.818`**, offset `+0.16`; `p_hat=0` `0.390`, `mixed` `0.477`).
  - `direct_neutral`: Step@1 = **`0.419`** (early `0.424`, Step@1±1 `0.575`, MRR `0.582`, AUROC-1st `0.798`, offset `+0.47`; `p_hat=0` `0.368`, `mixed` `0.476`).
  - `step_tok_lens`: Step@1 = `0.202` (early `0.201`, AUROC-1st `0.672`).
- **ProcessBench (`n=3,400`: `2,221` erroneous, `1,179` correct):**
  - Localization (`direct_error_known`): overall Step@1 = **`0.618`** (AUROC-1st **`0.873`**, Step@1±1 `0.787`, MRR `0.761`, offset `+0.15`) — GSM8K `0.700`, MATH `0.662`, OlympiadBench `0.607`, Omni-MATH `0.570`.
  - Localization (`direct_neutral`): overall Step@1 = `0.567` (AUROC-1st `0.838`).
  - Official ProcessBench Macro F1 (native `"None"` vs. `"Step k"` argmax, threshold `0.0`): **`0.594`** (micro `0.595`, `acc_err = 0.536`, `acc_cor = 0.669`) — GSM8K `0.670`, MATH `0.614`, OlympiadBench `0.547`, Omni-MATH `0.543`.
  - Official ProcessBench Macro F1 with `prm800k_val` F1-calibrated threshold (`-4.347`): `0.191` (`acc_err = 0.566`, `acc_cor = 0.109`), illustrating that maximizing raw F1 on 90%-failure `prm800k_val` creates a severe class-prior threshold bias when transferred to balanced/easier benchmarks.
- **ActPRM test (`n=1,722` labeled failures, `1,596` early):**
  - `direct_error_known`: Step@1 = **`0.523`** (early `0.523`, Step@1±1 `0.695`, MRR `0.682`, AUROC-1st **`0.835`**, offset `-0.16`; `p_hat=0` `0.521`, `mixed` `0.531`).
  - `direct_neutral`: Step@1 = `0.492` (early `0.492`, AUROC-1st `0.807`).
  - `step_tok_lens`: Step@1 = `0.303` (early `0.292`, AUROC-1st `0.722`).

## Insight & what it rules out

Frozen `Qwen3.5-9B` zero-shot direct prompting (`enable_thinking=False`) is an exceptionally strong math process judge out of the box (`0.431` PRM800K, `0.618` ProcessBench localization / `0.594` Macro F1, `0.523` ActPRM), beating C003's frozen-embedding `Qwen3-8B` champion (`D004`: `0.398` PRM800K / `0.429` ActPRM) on both datasets without any training, and ruling out any hypothesis that `Qwen3.5-9B` lacks intrinsic math error-detection representations (C004's failure was strictly the generative next-token log-ratio objective, not backbone capacity). Methodologically, `f1_val_calibrated` (`0.191` vs. native `0.594`) also rules out naive raw-F1 threshold calibration on 90%-failure PRM800K `val` as a fair ProcessBench F1 transfer protocol; balanced-accuracy / Youden-J calibration on `prm800k_val` should be checked alongside raw-F1 calibration for the trained arms.

## What it means for C005

Establishes the exact reference bar for C005's trained discriminative step-validity LoRA arms (`prm800k_step_lora`, live on `PA100q` Slurm `1136306`): to justify outcome-only fine-tuning on math CoT (and beat both frozen-embedding distillation and zero-shot prompting), Arms 1–3 should decisively surpass `step_tok_lens` (`0.202`/`0.298`/`0.303`), match or beat `D004` (`0.398` PRM800K / `0.429` ActPRM), and approach or exceed frozen `Qwen3.5-9B` direct prompting (`0.431` PRM800K, `0.618` PB loc / `0.594` PB F1, `0.523` ActPRM) at single-pass discriminative inference cost.
