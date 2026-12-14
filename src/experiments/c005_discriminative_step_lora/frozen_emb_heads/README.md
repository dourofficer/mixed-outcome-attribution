# frozen_emb_heads

Extracts frozen `Qwen/Qwen3.5-9B` `bf16` prompt-end ($h_0$) and step-end ($h_{t,\text{end}}$) hidden states (backbone only, `lm_head` deleted, exact same formatting as `prm800k_step_lora`) across PRM800K (`train_mc`, `val`, `test`), ProcessBench (`test`), and ActPRM (`test`), then trains 5-seed lightweight classifier heads on PRM800K:
- `frozen_linear_surv`: exact `StepValueHead` (`LayerNorm(4096) -> Linear(4096, 1)`, 12.3k params), outcome-only class-balanced noisy-OR survival BCE.
- `frozen_mlp_surv`: 2-layer `StepLocalHazard` MLP (`[h_t, h_t - h_{t-1}] -> 256 -> 256 -> 1`, 2.16M params), outcome-only class-balanced noisy-OR survival BCE.
- `frozen_mlp_step_oracle`: same 2-layer MLP trained on PRM800K prefix-valid step labels as the frozen-embedding ceiling.
