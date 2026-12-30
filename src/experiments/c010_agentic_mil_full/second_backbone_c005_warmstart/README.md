# `second_backbone_c005_warmstart` (Campaign C010)

Mirrors `Qwen3.5-9B` C005 `m3_mil_softmin_lse` (`5k` clean mixed ActPRM pairs = `10k` traces, `312` steps, `kappa=1.0`, `seed=20261209`) 1-to-1 on two stronger non-Qwen 8B reasoning backbones (`nvidia/Llama-3.1-Nemotron-Nano-8B-v1` and `mistralai/Ministral-3-8B-Reasoning-2512` text decoder) to select the strongest second model family alongside `Qwen3.5-9B` and `Granite-4.2-8B`.

## Modules
- `prepare_models.py`: Downloads both HuggingFace repos on `node21`, extracts the pure text decoder `Ministral3ForCausalLM` (`Ministral-3-8B-Reasoning-2512-text`) with `0.0` hidden-state/logit parity verification, and verifies `load_c009_ckpt` round-trip compatibility on both real backbones.
- `train.py`: Trains `m3_mil_softmin_lse` for `--backbone {nemotron_nano8b,ministral3_8b}` and writes `ckpt_end.pt` + `ckpt_best_auroc.pt`.
- `score.py`: Resumable per-trace scoring across all 5 locked C005 splits (`actprm_clean_val`, `actprm_clean_test`, `actprm_test`, `prm800k_test`, `processbench_test`).
- `evaluate.py`: Computes all-readout metrics per backbone (`results.json`, `summary.md`) and writes the unified 4-backbone comparison (`comparison_results.json`, `comparison_summary.md`) against `Qwen3.5-9B` and `Granite-4.2-8B`.

## Commands
- Prepare models on `node21`: `uv run --no-sync python -m src.experiments.c010_agentic_mil_full.second_backbone_c005_warmstart.prepare_models`
- Unit tests on `node21`: `uv run --no-sync pytest src/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/tests/`
- Smoke on `node13`: `SMOKE=1 BACKBONE=all bash scripts/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/script.sh`
- Full run per backbone on `node13`: `BACKBONE=nemotron_nano8b bash scripts/experiments/c010_agentic_mil_full/second_backbone_c005_warmstart/script.sh`
