# prompt_baseline_reasoning

Frozen `Qwen/Qwen3.5-9B` (`bf16`) zero-shot **reasoning-mode** prompting judge (`enable_thinking=True`, bounded thinking budget `max_think_tokens=1536`, stopping at `</think>` followed by exact single-prefill `candidate_logprobs_kv_clone` scoring over `"None"` and `"Step 1..T"`). Evaluates threshold-free localization on PRM800K test, ProcessBench test, and ActPRM test plus native official ProcessBench Macro F1 and exact thinking-token compute diagnostics.
