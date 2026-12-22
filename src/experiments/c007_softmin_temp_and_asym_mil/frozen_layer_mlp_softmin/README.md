# `frozen_layer_mlp_softmin` (C007 Extension)

Layer-wise ablation comparing frozen `Qwen/Qwen3.5-9B` step activations (10 layers spanning depths `L4..L32` and both GatedDeltaNet `linear_attn` and `full_attn` blocks) trained with **Length-Invariant Soft-Min MIL ($\kappa=1.0$)** vs. end-to-end **LoRA Soft-Min MIL** (`C005`) and **Step-Supervised Oracles** (frozen-MLP and LoRA) on `actprm_clean_mixed_10k_v1` (Mixed curation).

Stages:
1. `extract.py`: Single batched forward pass capturing prompt-end and step-end states for all 10 layers simultaneously via lightweight forward hooks.
2. `train_eval.py`: Fast vectorized GPU training of 3 heads × 3 seeds per layer (`frozen_linear_softmin`, `frozen_mlp_softmin`, `frozen_mlp_step_oracle`), writing unified `results.json` and `summary.md`.
