# Mean-Pooling MIL Baseline (`c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil`)

Trains a strictly fair **Mean-Pooling MIL** (`objective: mean`) baseline matching Recipe A (`cur5_s1`, `cur5_botk_mean_k3_prefix_bt025`) in every single hyperparameter, data split, warm-start checkpoint, and prefix-horizon BT loss except the MIL pooling operator.

## Modules

- `run.py`: builds the `AgenticArmConfig` and runs `run_single_gpu_agentic_arm`, then summarizes results into `summary.md` and `results.json`.
- `eval_canonical.py`: evaluates `ckpt_ep1`, `ckpt_best_val`, `ckpt_ep2`, and `ckpt_ep3` under canonical `L0_raw` and `L4_keep_te` across WW-HC, TE-M1, and MP-Bench.
- `scan_figure_candidates.py`: scans `TE-M1` and `WW-HC` (non-filler steps) across Mean Pooling MIL, Soft-Min MIL, and Bottom-k Mean MIL to surface the clearest trajectories illustrating the three-way pooling comparison.
- `tests/test_mean_mil.py`: fast CPU unit tests verifying `objective="mean"` pooling, masking, permutation symmetry, gradient flow, and config parity with Recipe A.

## How to Run

- Unit tests (on compute node, never head node): `uv run pytest src/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil/tests/test_mean_mil.py`
- Smoke (1 GPU via `gpu-pool` on `node06`): `SMOKE=1 bash scripts/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil/script.sh`
- Full train (1 GPU via `gpu-pool` on `node06`): `bash scripts/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil/script.sh`
- Canonical eval (1 GPU via `gpu-pool` on `node06`): `bash scripts/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/mean_mil/eval_canonical.sh`
