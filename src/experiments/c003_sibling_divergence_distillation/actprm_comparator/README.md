# actprm_comparator

Runs ActPRM Gate 1a (zero-LLM Layer-27 cosine sibling divergence), Gate 1b (Qwen3-8B single vs sibling comparator audit on val mixed failures in direct + 120-trace reasoning mode), Gate 2a (train_mc direct-mode pseudo-labels for `single_direct` and `sibling1_direct`), and a zero-shot `single_direct` text-judge reference on all ActPRM test labeled failures.
