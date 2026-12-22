# Worklog: `iter2_noterm_softmin`

## 2026-12-16 — Iteration 2 (symmetric terminal/boxed masking, same 600-step Soft-Min $\kappa=1$) completed; cut late-position bias (`+0.33 -> +0.23`) but regressed val AUROC (`-4.0 pts`) and DeltaBench across all readouts

```
Run:      Iteration 2 of /goal loop: symmetric Terminal/Boxed-Masked Soft-Min (kappa=1, excludes t >= T-2 and \boxed{ steps on both y=1 and y=0 during training, identical 600-step schedule to iter1_softmin_opt) on openr1_math_cert_12k_v2 -> DeltaBench v1
Command:  bash scripts/experiments/c008_longcot_deltabench_pilot/iter2_noterm_softmin/script.sh
Needs:    1x H100 (node07, gpu-session 1140497, GPU 0), ~5.5h
Writes:   assets/experiments/c008_longcot_deltabench_pilot/iter2_noterm_softmin/
Smoke:    passed, 8 train pairs / 8 val / 12 DeltaBench, 0.9 min (55s), 1x H100 (active LoRA B norm 0.013 -> 0.022, exact symmetric masking)
Resume:   yes, skips finished stages if ckpt_end.pt and final score JSONLs exist
Decides:  Tests whether masking terminal answer-summary steps (offset -2, -1) eliminates late-section collapse and improves DeltaBench Sec@1 over iter1_softmin_opt
```

### What was run

- Passed 4/4 unit tests on `node07` (`test_iter2.py`, verifying symmetric `build_interior_pool_mask`, short-trace fallback, `clip_decoupled_grads`, and `compute_sec_min_drop`) and 1-GPU smoke into [smoke/](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/iter2_noterm_softmin/smoke/) (`rc=0`, `55s`, `15.7 GB` VRAM).
- Ran full 3-epoch (`600` opt steps, `batch_pairs=8`, `lr_lora=5e-5`, `lr_head=2e-4`, decoupled `max_grad_norm=1.0`, `kappa=1.0`, `exclude_tail_steps=2`, `mask_boxed=True`, verified symmetric `masked_frac(y1=0.0172, y0=0.0182)`) on 1× H100 (`node07` GPU 0, item `1797404522988-c008_iter2_noterm_softmin-b26bd6`, `rc=0`, `5h38m`, peak VRAM `33.44 GB`).
- Verified all output artifacts: `.train.done`, `.eval.done`, `.done`, [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/iter2_noterm_softmin/results.json), [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/iter2_noterm_softmin/summary.md), and exact row counts (`1,236` DeltaBench and `800` val rows for both `ckpt_best_auroc` @ step 375 and `ckpt_end` @ step 600).

### Result

- **Val trajectory (vs `iter1_softmin_opt`):** Pure-Mixed `val_auc` peaked earlier and **`-4.0 pts` lower** at step 375 (`0.611` interior / `0.611` full vs `iter1` `0.651` full / `0.642` interior) and declined to `0.600` (`0.602` full) by step 600 as Epoch-3 training loss dropped rapidly to `0.46–0.55` (overfitting). `pair_acc` stayed at `0.615–0.618` (vs `iter1` `0.673`, `-5.5 pts`), and passing-trace step FP rate worsened to `0.213` (vs `iter1` `0.139`).
- **DeltaBench v1 (`ckpt_end`, `n=1,173` error traces; vs `iter1_softmin_opt`):**
  - `pool_max_logit_drop`: Overall Macro-F1 `0.190` (`-1.5` vs `iter1` `0.205`) / Sec@1 `0.142` (`-1.2`) / Hit@1 `0.183` (`-2.2`) / Sec-AUROC `0.609` (`-1.9`) / Step@1 `0.042` (`-2.0`); Math F1 `0.155` (`-2.0`) / Sec@1 `0.088` (`-2.0`) / AUC `0.607` (`-2.4`); `rel_pos_bias = +0.210` (improved from `+0.266`).
  - `pool_neg_min_z`: Overall Macro-F1 `0.165` (`-2.7`) / Sec@1 `0.131` (`-2.2`) / Hit@1 `0.167` (`-2.9`) / Sec-AUROC `0.576` (`-3.5`) / Step@1 `0.037` (`-2.7`); Math F1 `0.170` (`-1.8`) / Sec@1 `0.116` (`-1.8`) / AUC `0.600` (`-3.5`); `rel_pos_bias = +0.227` (improved from `+0.333`).
  - `sec_min_drop`: Overall F1 `0.179` (`-2.8`) / Sec@1 `0.152` (`-1.5`) / Hit@1 `0.196` (`-1.7`) / Math AUC `0.608` (`-3.0`); `rel_pos_bias = +0.189` (improved from `+0.24`).

### Insight & what it rules out

- **Rules out hard terminal/boxed step masking from step 1 as a fix for Long-CoT Soft-Min MIL:** Although masking `t >= T-2` and `\boxed{` steps reduced late-position bias by `0.05–0.11` across readouts, it **strictly hurt every localization and outcome metric** (`-4.0` to `-5.5 pts` val AUROC/PairAcc, `-1.5` to `-3.5 pts` DeltaBench Macro-F1/AUROC, `-2.0` to `-2.7 pts` Step@1).
- **Important mechanistic discovery:** Remarkably, `iter1_softmin_opt` (trained on the full trace including `offset -2, -1`) achieved **`0.642` interior-only val AUROC** — **`+3.1` to `+4.2 pts` higher** than `iter2_noterm_softmin` (`0.611 / 0.600`), which was explicitly trained ONLY on the interior! On 140-step causal Long-CoTs with backtracking, the final answer steps (`"Therefore the answer is..."` / `\boxed{}`) act not just as a shortcut, but as the **cleanest supervision anchor** that breaks symmetry and backpropagates outcome signal into the LoRA backbone; removing that anchor from step 1 leaves Soft-Min($\kappa=1$) under-constrained across 136 interior paragraphs and triggers earlier memorization.

### What it means for C008

- Retain `iter1_softmin_opt` (`Val AUROC 0.651`, `DB Macro-F1 0.205`, `Sec@1 0.160`, `Sec-AUROC 0.629`, `Math AUC 0.638`) as our best Long-CoT MIL checkpoint so far. Per `[RESEARCHER]`'s direction to deepen the backtracking/reflection investigation (Evidence #1 + #4), next run `deltabench_baselines` (`heuristics`, zero-shot `c005_softmin_zeroshot`, and Short-CoT PRMs `Qwen2.5-Math-PRM-7B` / `Skywork-o1-Open-PRM-7B`) through the exact same backtracking/reflection forensic to establish the Short-CoT vs. Long-CoT double dissociation.
