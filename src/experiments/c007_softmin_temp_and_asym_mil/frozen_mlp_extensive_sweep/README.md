# `frozen_mlp_extensive_sweep`

Extensive strictly single-layer frozen-activation MLP sweep on `Qwen/Qwen3.5-9B` `full_attn` layers (`L04, L08, L12, L16, L20, L24, L28, L32`, no `linear_attn` layers, no multi-layer fusion) under fixed Soft-Min MIL ($\kappa=1.0$, clean ActPRM 10k Mixed).

## Layout
- `models.py`: `ConfigurableStepMLP` (Vanilla, Pre-LN Residual, SwiGLU; arbitrary width up to 4096 / ~50M params, depth 1–4, norm/activation/dropout/input-dropout) and vectorized GPU `batched_softmin_lse_pool` / `batched_prefix_valid_step_bce`.
- `sweep.py`: Resumable 3-stage sweep reusing cached frozen embeddings from `frozen_layer_mlp_softmin`:
  - **Stage A (52 runs on `L32`, 40 epochs):** width/depth/block/norm/act, LR/schedule/batch-size, zero-to-heavy regularization + input dropout, input normalization (`zscore/raw/l2/step_ln`), and single-layer features (`h_only/h_dh/h_dh_h0_pos`). Every run trains full epochs without early stopping and evaluates BOTH `best_val` and `last`.
  - **Stage B (24 + 2 runs):** top-3 Stage-A recipes across all 8 uniform `full_attn` layers (`L04..L32`), plus two 100-epoch long-horizon runs (winning recipe + zero-reg) at the best Stage-B layer with full 5-split test evaluation at intermediate epochs `[1, 2, 5, 10, 20, 40, 60, 80, 100]` and `best_val`.
  - **Stage C (6 runs):** 3-seed confirmation on the best Stage-B `(recipe, layer)` under both Soft-Min MIL and Step-Supervised Oracle (`best_val` and `last`).
- `tests/test_frozen_mlp_extensive_sweep.py`: Fast CPU property tests verifying exact equivalence of batched losses vs. `src.utils`, all MLP architectures, zero-leakage train stats, and end-to-end intermediate checkpoint logging.
