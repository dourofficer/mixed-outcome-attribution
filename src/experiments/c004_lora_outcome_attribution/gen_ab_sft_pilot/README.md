# gen_ab_sft_pilot

Feasibility pilot for the DExperts-style generative two-LoRA Bayes-factor scorer (`Qwen3.5-9B` bf16 LoRA) on ActPRM (`actprm_auto_outcome_k2_v1`), comparing `mixed_within_task` (1,647 pass + 1,647 fail from the same tasks), `pooled_matched` (1,647 pass + 1,647 fail sampled regardless of task), and `pooled_full` (all 9,019 pass + 14,981 fail, matched optimizer budget / val-NLL checkpointing). Evaluates in-domain on ActPRM test and zero-shot OOD on PRM800K test and ProcessBench.
