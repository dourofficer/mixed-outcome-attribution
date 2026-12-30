# `granite_c005_math_warmstart`

## Purpose

Train a math warm-start failure attributor for `ibm-granite/granite-4.2-8b` on C005's clean mixed ActPRM dataset (`5,000` mixed tasks = `10,000` traces, `312` optimizer steps = `1` epoch) using length-invariant Smooth-Min MIL (`m3_mil_softmin_lse`, `kappa=1.0`), mirroring `Qwen3.5-9B`'s C005 `m3_mil_softmin_lse` warm-start checkpoint 1-to-1.

## Modules

- `train.py`: Self-contained `m3_mil_softmin_lse` trainer with `build_clean_mixed_pairs`, `load_clean_gate2_eval_datasets`, periodic 4-split diagnostics, label-free validation AUROC checkpointing (`ckpt_best_auroc.pt`), and 1-epoch endpoint checkpointing (`ckpt_end.pt`).
- `score.py`: Resumable sharded evaluator scoring `ckpt_end.pt` and `ckpt_best_auroc.pt` across all 5 locked math splits (`actprm_clean_val`, `actprm_clean_test`, `actprm_test`, `prm800k_test`, `processbench_test`).
- `evaluate.py`: Computes all parameter-free test-time readouts (`neg_logit`, `prob_drop`, `first_error_post`) and ProcessBench F1 calibrated strictly on `actprm_clean_val`, writing `results.json` and `summary.md`.
- `tests/test_granite_c005.py`: Fast CPU unit tests for Smooth-Min parity/gradients, mixed-pair invariants, config resolution/checks, and `load_c009_ckpt(..., strict_head=True)` checkpoint round-trip compatibility.

## Running

```bash
# Smoke test (2 opt steps on 8 pairs) via gpu-pool on node13:
SMOKE=1 bash scripts/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/script.sh

# Full run (1 epoch = 312 opt steps on 5,000 mixed pairs):
bash scripts/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/script.sh
```

## Outputs

- `assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/checkpoints/m3_mil_softmin_lse/ckpt_end.pt`
- `assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/checkpoints/m3_mil_softmin_lse/ckpt_best_auroc.pt`
- `assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/results.json`
- `assets/experiments/c010_agentic_mil_full/granite_c005_math_warmstart/summary.md`
