# `softmin_kappa_sweep` (C007)

Sweeps Soft-Min MIL inverse temperature $\kappa \in \{0.25, 0.5, 2.0, 4.0\}$ across both **Mixed** (`5k` Block A pass/fail pairs) and **Disjoint** (`5k` Block A passes + `5k` Block B fails) curation on `Qwen/Qwen3.5-9B` bf16 LoRA (`10k` clean ActPRM traces, 312 steps, `seed=20261209`, full 6 mid-epoch + init 4-split evaluations preserved). Combined with C005's 6 existing anchors ($\kappa \in \{0, 1.0, \infty\}$ × `{Mixed, Disjoint}`), this produces the complete 7 × 2 Temperature × Curation curve.

## Files
- `arms.py`: 8 arm definitions and locked C005 anchors.
- `run.py`: trains one arm with full mid-epoch evals and scores all 5 splits in-process for `ckpt_end` and `ckpt_best_auroc`.
- `evaluate.py`: aggregates scored shards across arms into `results.json` and `summary.md`.
- `tests/test_softmin_kappa_sweep.py`: registry and split-invariance tests.
