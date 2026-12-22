# Exp 9 (`mil_top5_reranker`): Two-Stage MIL Top-5 Shortlist + Same-Backbone Qwen3.5-9B Reranker

Tests whether pairing our outcome-only MIL failure attributor's Top-5 shortlist (`53–57%` recall on `WW-HC`, `50–54%` on `TE-GAIA`, `93.2%` on `MP-Bench maj≥2`) with the **exact same base `Qwen/Qwen3.5-9B` backbone** (zero-shot, `0` step labels, `0` external APIs, `enable_thinking=False`, greedy decoding) outperforms both single-pass MIL Top-1 and a fair `zeroshot_full_critic` baseline (`Qwen/Qwen3.5-9B` picking from all scoreable steps without the MIL shortlist).

## Key Files

- `rerank.py`: Resumable 1-GPU runner supporting `zeroshot_full_critic` and `mil_top5_rerank` (single-model or z-normalized multi-model ensemble, untouched raw `WW-HC` or pre-stripped `"Next speaker"` `WW-HC`, chronological candidate presentation, strict fallback to MIL Top-1).
- `prestrip_wwhc.py`: Encodes and scores `who_and_when_hc.jsonl` with `"Next speaker ..."` filler steps stripped *before* tokenization & forward pass, mapping logits back to exact original step indices (`n=58` unchanged).
- `ceiling_buckets.py`: Deterministic 4-bucket predictability ceiling-slice evaluator (`explicit_tool_fail`, `visible_reasoning_code`, `hindsight_early_search`, `visual_ocr_external`) over `WW-HC` (`n=58`) and `TE-M1` (`n=90`).
- `tests/test_rerank.py`: Fast CPU unit tests for readout ranking, ensemble z-normalization, `"Next speaker"` index preservation, zero-leakage prompt construction, strict parsing, and ceiling-slice reporting.
