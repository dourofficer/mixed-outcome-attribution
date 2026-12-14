# step_supervised_lora

Matched-architecture step-level supervised PRM ceiling on `Qwen/Qwen3.5-9B` bf16 (`qwen35_9b_lora_v1`, `lm_head` deleted, 43.28M LoRA + 12.3k float32 `StepValueHead`). Trained on PRM800K `train_mc` (`8,301` traces) using exact prefix-valid per-step binary cross-entropy ($t < t^\star \to 1$, $t^\star \to 0$, $t > t^\star$ masked; all steps $\to 1$ when $t^\star = -1$), checkpointed on `prm800k_val` prefix-valid step NLL, and evaluated across PRM800K test, ProcessBench OOD, and ActPRM OOD.
