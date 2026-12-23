# SOAP Baseline Reproduction (C009 Exp 16)

Reproduces **SOAP** (Spectral Outlier Attribution with Attention Propagation; Do et al., 2026, `../soap`) using the frozen **`Qwen3.5-9B`** backbone, fitting its uncentered spectral reference space on all `2,162` failed training trajectories (`outcome_y == 0`) from `cur5_max_clean_balanced.jsonl`, and evaluating on `WW-HC` (`n=58`) and `TE-M1` (`n=90`, pooled GAIA + AssistantBench) under both `L0_raw` and `L4_keep_te`.

## Modules

- `extract.py`: Single-pass `Qwen3.5-9B` hidden-state (10 positions: `embed`, 8 full-attention blocks `act/{3,7,11,15,19,23,27,31}`, and `act/31_normed`) and streaming SDPA attention extractor (eval splits only), faithful to `../soap/soap/extract.py` and `../soap/soap/data.py`.
- `sweep.py`: Uncentered SVD reference fit (`n_components=20`) + full hyperparameter sweep over all 11 positions (including `ens-mid3`), 210 contiguous spectral bands `[c_begin, c_end)`, 4 attention bands (`0-2`, `2-4`, `4-6`, `6-8`), `gamma in {0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0}`, and `w in {1, 2, 3, 4, 5, all}`. Reports both canonical 2-stage SOAP selection and full joint sweep, per-benchmark test-selected and single shared hyperparameter across `WW-HC` and `TE-M1`.
- `tests/test_soap_repro.py`: CPU unit tests verifying input builder parity, SVD & rescoring formulas, `omap` raw-index evaluation, and vectorized vs naive sweep exact equivalence.

## Running

```bash
# Smoke test (1 GPU via gpu-pool on node06)
SMOKE=1 bash scripts/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/soap/script.sh

# Full run (1 GPU via gpu-pool on node06)
bash scripts/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/soap/script.sh
```
