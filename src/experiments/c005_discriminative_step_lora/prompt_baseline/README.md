# prompt_baseline (C005 Arm 0)

Frozen `Qwen/Qwen3.5-9B` zero-shot direct prompting judge (`enable_thinking=False`, `setup/model/qwen35_9b_judge_v1.yaml`) evaluated across `prm800k_val`, `prm800k_test`, `processbench_test`, and `actprm_test`.

- `score.py`: 4-GPU sharded, resume-safe prefix-cached candidate log-probability scoring (`candidate_logprobs_kv_clone`, safe for Qwen3.5 hybrid GatedDeltaNet caches) in both `direct_neutral` (`"None"` vs `"Step 1..T"`) and `direct_error_known` (`"Step"` + `" 1..T"`) modes.
- `evaluate.py`: computes locked `first_error_step_v1` localization metrics (all/early + `p_hat==0` vs mixed strata), `prm800k_val` outcome AUROC, and official ProcessBench Macro F1 (both native `"None"` argmax and `prm800k_val`-calibrated threshold).
