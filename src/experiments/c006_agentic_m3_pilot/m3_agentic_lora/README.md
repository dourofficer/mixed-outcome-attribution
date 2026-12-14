# m3_agentic_lora

Trains `M3` (`Qwen3.5-9B` bf16 LoRA + `StepValueHead`, length-invariant smooth-min pooling $\kappa=1.0$, class-balanced binary outcome BCE) for 2 epochs on the curated non-GAIA Option A `trajectories-v1.2` split (`1,840` traces), saves `ckpt_ep1` and `ckpt_ep2`, scores both checkpoints across all 4 Magentic-One OOD test suites at `eval_max_seq_len=32768`, and reports `Top-1 / Top-3 / Top-5` hit accuracy across `prob_drop`, `first_error_post`, and `neg_logit`.
