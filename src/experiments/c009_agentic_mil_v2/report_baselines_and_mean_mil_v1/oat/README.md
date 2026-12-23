# C009 Exp 16: Official OAT Baseline Reproduction (`oat`)

Reproduces **OAT** (Yeh et al., 2026, *Tracing Agentic Failure from the Flow of Success*) following the multi-agent protocol in ReCast (Jin et al., 2026, Appendix F.3) on our exact C009 evaluation splits: **WW-HC (`n=58`)** and **TE-M1 (`n=90`: GAIA `n=74` + AB `n=16`)** under both `L0_raw` and `L4_keep_te` (`magentic_align.py`).

## Method

1. **Frozen hidden-state extraction:** Extract final-layer hidden states from frozen `Qwen3.5-27B` (bf16, `torch.inference_mode()`, `lm_head` removed) using mean pooling over prompt tokens (`h_0`) and each scoreable candidate step's token span (`h_1 .. h_M`). Shards are cached under `assets/.../oat/hidden_<backbone>/` for full resume safety.
2. **Per-seed train/val split & PCA-64:** Filter `cur5_max_clean_balanced.jsonl` to passing traces only (`outcome_y == 1`, `n=2,231`). For each seed in `{6, 20, 42}`, randomly split 80/20 into train (`1,784`) and validation (`447`), fit PCA-64 strictly on the 80% training partition, and standardize using training-partition mean and std.
3. **Official OAT Neural CDE (`third_party/OAT/models/oat.py`):** 3-layer MLP vector field (hidden 64), cubic Hermite interpolation, Euler solver, 4-layer control gate (hidden 12), query-conditioned 3-layer initializer and hidden-state bridge (hidden 64), AdamW (`lr=1e-4`, `wd=1e-5`, `batch_size=32`, up to `300` epochs with early stopping `patience=20` on the 20% passing val split).
4. **Evaluation:** Rank candidate steps descending by squared reconstruction error `e_t = ||h_t - h_hat_t||_2^2`, map back to original raw step indices via `orig_maps`, and compute 3-seed mean ± population std for **Top-1, Top-3, Top-5, Within-1, MRR, and per-trace AUROC** (both standard ReCast-protocol OAT and OAT+CORAL).

## Running

```bash
# Smoke test (queued onto node06 via gpu-pool)
SMOKE=1 bash scripts/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/oat/script.sh

# Full 3-seed run (Qwen3.5-27B)
bash scripts/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/oat/script.sh
```
