# `curation_ablation` (C009 Exp 2 — Wave 1)

Compares the 4 pure-agentic `nguyenthanhdo/trajectories-v2` training curations produced by Exp 1 (`cur1_strict_mixed`, `cur2_web_aligned_mixed`, `cur3_shortcut_free_mixed`, `cur4_expanded_web_balanced`) side-by-side under fixed C005+C008 Soft-Min MIL ($\kappa=1.0$, `last_token` pooling, C005 math `M3` warm-start, decoupled LoRA/head gradient clipping, exact 50/50 mixed-sibling-paired batches, step-0-aligned schema, `3` epochs with half-epoch `val_mixed` checkpointing).

- Runs as 4 parallel 1-GPU arms on `node07` (`4× H100`) via `ARM_NAME=<arm>`, then `EVAL_ONLY=1` builds the unified `results.json` and `summary.md`.
- Fair evaluation: reports `ckpt_ep0` (zero-shot math `M3` under step-0 alignment), `ckpt_best_val` (selected strictly on held-out `val_mixed`), and `ckpt_end` across all 5 readouts (`prob_drop`, `first_error_post`, `first_thresh_05`, `logit_drop`, `neg_logit`) on `Who&When HC`, `TraceElephant M1` (`GAIA`, `AB`, pooled), and `MP-Bench M1 GAIA` (`maj≥2`, `union`).
