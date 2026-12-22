# Worklog: `openr1_math_softmin_mil`

## 2026-12-15 — v1 run stopped early after training-data grader audit (`~60%+` false negatives in `y=0`)

```
Run:      Train 1 Qwen3.5-9B LoRA Soft-Min MIL (kappa=1) model on 10k OpenR1-Math-220k Mixed v1 split and evaluate on DeltaBench v1
Command:  bash scripts/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil/script.sh
Needs:    1x H100 (node07, gpu-session 1140497, GPU 2), ~3h
Writes:   assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil/
Smoke:    passed, 8 train pairs / 8 val / 12 DeltaBench, 1.0 min (17s train+eval), 1x H100
Resume:   yes, skips finished stages if ckpt_end.pt and final score JSONLs exist
Decides:  None (diagnostic pilot)
```

### What was run

- Passed 1-GPU Hopper-safe smoke test into [smoke/](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil/smoke/) (`rc=0`, 62.5s wall time; required `patch_triton_hopper_workaround()` from [mil_train_eval.py](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/src/utils/mil_train_eval.py) to bypass Triton 3.2.0 `LinearLayout.cpp:562` on H100 `fla` kernels).
- Enqueued full 312-step run on strictly 1 H100 (`node07`, `gpu-session` item `1797347339073-c008_openr1_math_softmin_mil-e2763c`, `gpus=[2]`).
- While running, a passive quality audit of [openr1_math_mixed_10k_train.jsonl](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math/openr1_math_mixed_10k_train.jsonl) exposed severe false-negative label noise in `y=0` (`50.8%` exact `answers_match_v2` match on the last `\boxed{}` between `y=1` and `y=0`, plus `9.1%` multi-part matches and degree/radian/piecewise equivalents; 8/12 manual spot-check `y=0` traces were actually correct).
- With `[RESEARCHER]` approval, stopped item `1797347339073-c008_openr1_math_softmin_mil-e2763c` cleanly via `SIGTERM` to process group `2964423` at `opt_step 23/312` (`20.8 min`, `rc=-15`) without disturbing GPUs `[0, 1, 3]`.

### Result

- Partial logs preserved at [train_steps.jsonl](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil/checkpoints/train_steps.jsonl) and [eval_history.jsonl](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil/checkpoints/eval_history.jsonl) (`config.resolved.yaml` cites frozen `openr1_math_mixed_10k_v1`).
- **Step-0 untrained `Qwen3.5-9B` + random head baseline on full DeltaBench (`n=1,236` / `1,173` error traces / `1,108` clean step traces):** `val outcome_auroc = 0.496`, `pool_neg_min_z` Overall Macro-F1 `0.136` / Sec@1 `0.105` / Hit@1 `0.129` / Sec-AUROC `0.540` (Math F1 `0.119` / Sec@1 `0.077`), `pool_max_prob_drop` Overall F1 `0.045` / Sec@1 `0.046` / `pred_rel_pos = 0.000` (expected random-init step-0 artifact since `p_{-1}=1.0` and initial `p_0 ~ 0.34`).
- **Steps 1–23 training dynamics (noisy v1 split):** `total_loss` stayed flat at `0.684–0.747` (`train_outcome_acc = 0.47–0.53`, `bag_logit_pos = +0.128` vs `bag_logit_neg = +0.163` at step 23), confirming empirically that `~60%+` false negatives in `y=0` prevented Soft-Min MIL from separating passing and failing bags.

### Insight & what it rules out

- **Rules out trusting `OpenR1-Math-220k`'s raw `correctness_math_verify == False` flag on mixed rows:** Open-R1 only ran `correctness_llama` when every rollout failed `math_verify`, leaving `correctness_llama = None` on mixed `[True, False]` rows, while `95.8%` of `y=0` rollouts had `>1` `\boxed{}` across the trace (breaking Open-R1's old `math_verify`).
- **Also caught two pipeline issues before relaunching on v2:** (1) `OpenR1-Math-220k` occasionally reuses `uuid` across distinct problem texts (causing 7 collisions out of 5,000 in `build_mixed_pair_order`), and (2) `DeltaBench` traces have zero `<think>` / `</think>` tags and no post-`</think>` polished summary—they match DeepSeek-R1's inner `<think>...</think>` trace directly (`98%` of OpenR1 inner `<think>` traces already end with `**Final Answer**\n\boxed{...}` symmetrically on both `y=1` and `y=0`), so keeping the post-`</think>` summary created both a train/eval distribution shift and a summary-tail MIL shortcut risk.

### What it means for C008

- `openr1_math_mixed_10k_v1` is retired and kept frozen for auditability; the clean pilot will proceed under new frozen setup `openr1_math_clean_10k_v2` (`data_curation_openr1_math_v2` → `openr1_math_softmin_mil_v2`) using think-only traces, strict symbolic + Llama + single-boxed verification, and exact source- and length-matched disjoint fill where clean mixed pairs are insufficient.
