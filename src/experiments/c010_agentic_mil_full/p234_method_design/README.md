# C010 `p234_method_design`: Pillars 2 + 5 Unified Symmetric `2×2×2` Factorial

## What this experiment tests

Controlled `2 × 2 × 2` (`8`-arm) factorial on locked `StandardizeV2.4` (`prepared_4k_v24/`, `N=4,000` train / `440` val per system, `Qwen/Qwen3.5-9B` LoRA warm-started from C005 math Soft-Min MIL, `24k` train / `48k` eval, `3,072` step cap, `Soft-Min κ = 1.0`, identical `build_balanced_paired_batches` seed `20261228`, `3` epochs):

- **Factor 1 — System:** Magentic-One (`m1`, evaluated on `WW-HC`, `TE-M1`, and `te_m1_ledger_only_diag`) vs. CaptainAgent (`captain`, evaluated on `WW-AG`, `WW-AG recast124`, `TE-Cap`, and `ww_ag_raw_term_diag`).
- **Factor 2 — Pillar 2 Step Representation:** strictly causal `StepValueHead` (`lookahead_window = 0`) vs. `Lookahead-W2` (`lookahead_window = 2`, `rank = 64`, `0.78M` params) defined over ordered valid scoreable steps as `z_t = w^T hbar_t + b + sum_{k in {1,2}, t+k <= M} g(hbar_t)^T W_k hbar_{t+k}` with `g(hbar_t) = tanh(W_q hbar_t) / sqrt(64)` and `W_1 = W_2 = 0` at initialization so `ep0.0` is bit-for-bit identical to the C005 warm-start.
- **Factor 3 — Pillar 5 Shared-Prefix Sibling Contrast:** `lambda_prefix = 0.0` vs. `lambda_prefix = 0.25` adding `BCEWithLogits(S_sm(z^+_{1:H}) - S_sm(z^-_{1:H}), 1)` over same-task `(pass, fail)` pairs in each mini-batch at equal prefix horizon `H = min(M^+, M^-)`, with horizon-isolated lookahead (`t + k <= H`) and RNG-restoring 2-phase `GradCache` varlen backprop.

## Modules

- `heads_p234.py`: `BilinearLookaheadStepHead` and warm-start transfer check (`load_warm_start_into_p234_head`).
- `engine_p234.py`: `P234ArmSpec`, `softmin_lse_1d`, `extract_same_task_pairs`, `compute_p234_batch_loss_from_hidden`, `run_p234_train_step` (single-pass for `λ=0` and exact RNG-restoring 2-phase `GradCache` for `λ>0`), and `score_split_p234` (explicit `valid_mask` + strictly causal prompt anchor `z0`).
- `train_p234.py`: full arm trainer with half-epoch dual-view val and OOD scoring (`ep0.0` through `ep3.0`), per-trace `z_t` / `z0` logging, resume support, and best-val checkpoint saving.
- `analyze_p234.py`: cross-arm factorial analyzer producing `results.json` and `summary.md`, including Top-1/3/5, Within-1, interior vs. tail accuracy, interior terminal hijack rate, `TE-Cap` bounce rate, `val -> OOD` Spearman correlations, and accuracy sliced by the 359-trace observability classes (`intrinsic_at_t`, `delayed_t_plus_1`, `needs_external_or_visual_or_gold`).

## How to run

- Unit tests (on `node21`, CPU only): `uv run --no-sync pytest src/experiments/c010_agentic_mil_full/p234_method_design/tests/ -q`
- Smoke check (on `node06`, `1× H100`): `SMOKE=1 bash scripts/experiments/c010_agentic_mil_full/p234_method_design/script.sh`
- Single arm (on `node06`, `1× H100`): `STAGE=train ARM=m1_v24_lookw2_sm10_pref25 bash scripts/experiments/c010_agentic_mil_full/p234_method_design/script.sh`
- Cross-arm analysis (on `node21`): `STAGE=analyze bash scripts/experiments/c010_agentic_mil_full/p234_method_design/script.sh`
