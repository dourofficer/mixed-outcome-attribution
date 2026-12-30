# C010 Pillar 1B: Clean Data + Simple Cold-Start Pooling Sweep (`p1b_clean_pooling`)

## Purpose

Resolve the Pillar 1A failure modes before moving to Pillars 2–4: (1) remove the two empirically inverted/format-noisy sources (`tablebench`, `da_code`) from both train and validation, expanding clean `100%` mixed-outcome training data from `N=2,400` to `N=3,200` (`1,600` pass + `1,600` fail per system), (2) revert unvalidated Pillar 1A knobs (`pass_var_weight=0.0`, `logit_l2_weight=0.0`, `max_grad_norm=1.0`, `init_head_bias=0.0`), and (3) compare 4 simple pure cold-start pooling objectives (zero C005 warm-start, zero sibling contrast) across both Magentic-One (`M1`) and CaptainAgent (`Cap`) using `src/utils/fast_mil_engine.py`.

## Arms (`4` pooling objectives × `2` systems = `8` arms)

1. `softmin_k05`: length-invariant Soft-Min MIL with $\kappa = 0.5$ (`bag_bce_weight=1.0`).
2. `softmin_k10`: length-invariant Soft-Min MIL with $\kappa = 1.0$ (`bag_bce_weight=1.0`).
3. `per_prefix_bce`: Per-Prefix Value BCE $\frac{1}{T}\sum_{t=1}^T \mathrm{BCE}(\sigma(z_t), y)$.
4. `hybrid_k05_prefix`: `0.5 * Soft-Min(κ=0.5) + 0.5 * Per-Prefix Value BCE`.

## Files

- `prepare_clean_subsets.py`: CPU subset builder dropping `tablebench` and `da_code`, constructing `clean_mixed_3200` (`100%` mixed tasks, prioritizing exact 1:1 per-task matched pairs first) + `val_clean` and pre-rendering `StandardizeV2` + Captain dual-views.
- `train_p1b.py`: 1-GPU / multi-GPU DDP training & 0.5-epoch evaluation runner backed by `src/utils/fast_mil_engine.py` (`FA2` varlen packing, `FastLoRALinear`, `torch.compile`, physics adaptive GC).
- `analyze_p1b.py`: Cross-arm summary, Pillar 1A / C009 Stage 0 comparison, and outcome-only validation correlation table.
- `tests/test_p1b.py`: Fast CPU unit tests (source filtering, `100%` mixed invariants, objective configs, objective-matched interior val, resume & analysis).
