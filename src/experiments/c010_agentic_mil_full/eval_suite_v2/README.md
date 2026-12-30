# `eval_suite_v2` (C010 Foundation & Stage 0 Causal Check)

## Purpose

Builds and freezes the unified lossless **`StandardizeV2`** evaluation suite across all 4 official benchmarks (`WW-HC` 58, `WW-AG` 126 / ReCast 124, `TE-M1` 90 with bundled RapidOCR + env obs diffs, `TE-Cap` 85 with `Computer_terminal` stdout diffs), verifies zero future-LLM leakage and exact token-truncation stats, and optionally runs **Stage 0** (1 GPU, ~10 min): zero-training causal evaluation of C009's `cur5_s1` and `cur6_uniq` checkpoints comparing legacy formatting (`@ 512`) vs. `StandardizeV2` (`@ 1536`, `eval_max_seq_len=48k`) with full per-trace `z_t` curves and health diagnostics (`pred_last_rate`, `bounce_rate`, `max_single_step_rate`, `orch_minus_ws_z`, and `WebSurfer[ToolCall]` recall).

## Layout

- `build_and_eval.py`: Stage A (`--stage prepare`, 0 GPU) exports canonical JSONLs and `eval_manifest.json`; Stage B (`--stage stage0_eval`, 1 GPU) scores C009 checkpoints on legacy vs. `StandardizeV2` and writes `stage0_causal_report.json` + `per_trace_scores/`.
- `tests/test_standardize_v2.py`: Fast CPU property & invariant unit tests covering all 14 `StandardizeV2` rules, zero future-LLM leakage, Captain dual-view rendering, and `z_t` health metrics.
- `scripts/experiments/c010_agentic_mil_full/eval_suite_v2/{config.yaml,script.sh}`: Config-resolved, resumable entry point supporting `SMOKE=1` and `RUN_STAGE0_GPU=0|1`.
