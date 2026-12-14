# Worklog: frozen_emb_heads (C005 Gate-1b Frozen-Backbone Reference)

## Run card

```text
Run:      C005 Gate-1b frozen Qwen3.5-9B step-embedding classifier heads (frozen_linear_surv, frozen_mlp_surv, frozen_mlp_step_oracle; 5 seeds)
Command:  sbatch scripts/experiments/c005_discriminative_step_lora/frozen_emb_heads/job.sbatch  (Slurm 1136474, PA100q node03)
Needs:    4x A100 (PA100q), 00:35:00 wall-clock (11.9m embedding extraction for 19,933 traces + 23m 5-seed training/eval)
Writes:   assets/experiments/c005_discriminative_step_lora/frozen_emb_heads/{embeddings,results.json,summary.md,.done}
Smoke:    passed, 32 train / 16 eval traces, 2 seeds, 4x A100
Resume:   yes, skips existing embedding shards
Decides:  Isolates LoRA backbone adaptation vs. frozen Qwen3.5-9B step-representation quality
```

## What was run

Extracted frozen `Qwen/Qwen3.5-9B` `bf16` prompt-end ($h_0$) and step-end ($h_{t,\text{end}}$) hidden states (backbone only, `lm_head` deleted, identical formatting to `prm800k_step_lora`) across all `19,933` traces (`prm800k_train` `8,301`, `prm800k_val` `1,637`, `prm800k_test` `2,595`, `processbench_test` `3,400`, `actprm_test` `4,000`), standardized channel-wise on `prm800k_train` only, and trained 3 head architectures across 5 seeds (`0..4`) on PRM800K: (1) `frozen_linear_surv` (exact `StepValueHead`, 12,289 params, class-balanced noisy-OR survival BCE), (2) `frozen_mlp_surv` (2-layer `StepLocalHazard` MLP on $[h_t, h_t - h_{t-1}]$, 2.16M params, class-balanced noisy-OR survival BCE), and (3) `frozen_mlp_step_oracle` (same 2.16M MLP trained with PRM800K ground-truth prefix-valid step BCE). Verified `.done` present and `exit 0:0`.

## Results

Artifact paths: [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/frozen_emb_heads/results.json), [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c005_discriminative_step_lora/frozen_emb_heads/summary.md). Primary locked readout: `first_error_post`.

| Arm (all on `Qwen3.5-9B`) | Supervision | Trainable Params | Val AUROC | PRM800K Step@1 (early) | PRM800K AUROC-1st | PB OOD Loc | PB Macro F1 (Youden / raw-F1) | ActPRM OOD Step@1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_linear_surv` (5 seeds) | Binary outcomes | 12,289 | 0.877 | 0.281±0.026 (0.276) | 0.718 | 0.421±0.027 | 0.399±0.051 / 0.162 | 0.324±0.028 |
| `frozen_mlp_surv` (5 seeds) | Binary outcomes | 2,164,481 | 0.881 | 0.316±0.011 (0.316) | 0.742 | 0.437±0.012 | 0.413±0.035 / 0.122 | 0.308±0.017 |
| `frozen_mlp_step_oracle` (5 seeds) | Step labels | 2,164,481 | 0.873 | **0.468±0.013** (0.471) | **0.844** | 0.532±0.018 | 0.514±0.009 / 0.288 | 0.408±0.013 |
| *Ref: C005 `pooled_survival` LoRA* | *Binary outcomes* | *43.29M* | *0.955* | *0.428 (0.421)* | *0.803* | *0.595* | *0.598 / 0.395* | *0.430* |
| *Ref: C005 `divergence_aligned` LoRA* | *Binary outcomes* | *43.29M* | *0.933* | *0.457 (0.453)* | *0.827* | ***0.606*** | ***0.643*** */ 0.453* | ***0.440*** |

## Insight & what it rules out

1. **Rules out "frozen `Qwen3.5-9B` representations did all the work":** Training the exact same 12.3k `StepValueHead` on frozen `Qwen3.5-9B` embeddings gets only `0.281` PRM800K / `0.421` PB Loc / `0.399` PB F1 / `0.324` ActPRM OOD, and upgrading to a 2.16M 2-layer MLP (`frozen_mlp_surv`) reaches only `0.316` / `0.437` / `0.413` / `0.308`. End-to-end LoRA backbone adaptation delivers massive gains of **`+14.1` pts PRM800K**, **`+16.9` pts PB OOD Loc**, **`+23.0` pts PB Macro F1**, and **`+13.2` pts ActPRM OOD** over the 2-layer frozen MLP.
2. **Outcome-only LoRA beats even the *step-label supervised* frozen-embedding MLP oracle zero-shot OOD:** Although `frozen_mlp_step_oracle` reaches `0.468 ± 0.013` in-domain on PRM800K (just `+1.1` pts above outcome-only `divergence_aligned`'s `0.457`), it degrades sharply under OOD transfer, trailing outcome-only `divergence_aligned` LoRA by **`-7.4` pts on ProcessBench Loc** (`0.532` vs. `0.606`), **`-12.9` pts on ProcessBench Macro F1** (`0.514` vs. `0.643`), and **`-3.2` pts on ActPRM OOD** (`0.408` vs. `0.440`). End-to-end LoRA adapts mathematical verification features inside the backbone rather than memorizing dataset-specific surface statistics of frozen embeddings.
