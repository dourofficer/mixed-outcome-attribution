# `openr1_math_softmin_mil_v3`

True bug-fixed baseline of C005's exact Length-Invariant Soft-Min MIL ($\kappa=1$) LoRA recipe on `openr1_math_cert_12k_v2` (3,200 train / 800 pure-Mixed val) evaluated on `deltabench_v1` (1,236 traces).

- Fixes the silent frozen-LoRA bug in `v2` (`set_active_adapter(model, "mil", trainable=True)` + strict non-empty `lora_params` assertion + step-1 `lora_B` weight-movement assertion).
- Matches C005/C007 tokenization (`append_eos=False`), logs separate `grad_norm_lora` and `grad_norm_head`, evaluates pure-Mixed val every 25 steps for `ckpt_best_auroc` selection, and evaluates DeltaBench at Epoch 1 (step 100), `ckpt_best_auroc`, and `ckpt_end` (step 200).
