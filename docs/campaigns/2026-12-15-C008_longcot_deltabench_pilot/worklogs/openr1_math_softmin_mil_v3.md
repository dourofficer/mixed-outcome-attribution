# Worklog: `openr1_math_softmin_mil_v3`

## 2026-12-16 — True bug-fixed C005 Soft-Min MIL ($\kappa=1$) LoRA baseline completed; diagnosed optimization starvation, terminal `\boxed{}` shortcut, and $\kappa=1$ dilution

```
Run:      Train 1 Qwen3.5-9B LoRA Soft-Min MIL (kappa=1) model (bug-fixed trainable=True, append_eos=False) on 3,200 Certified-Gold 12k OpenR1-Math traces and evaluate on DeltaBench v1
Command:  bash scripts/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v3/script.sh
Needs:    1x H100 (node07, gpu-session 1140497, GPU 2), ~3.8h
Writes:   assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v3/
Smoke:    passed, 8 train pairs / 8 val / 12 DeltaBench, 1.0 min (58.2s), 1x H100 (verified active LoRA B norm 0.013 -> 0.020)
Resume:   yes, skips finished stages if ckpt_end.pt and final score JSONLs exist
Decides:  None (true C005 Soft-Min MIL LoRA baseline for C008 / iterative improvement loop)
```

### What was run

- Passed 3/3 unit tests on `node07` (`test_train_eval_v3.py`, verifying `trainable=True` LoRA gradient flow and boundary-safe readouts) and 1-GPU smoke into [smoke/](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v3/smoke/) (`rc=0`, `58.2s`, `15.7 GB` peak VRAM, `lora_b_norm_mean=0.013 -> 0.020`).
- Ran full 2-epoch (`200` opt steps, `batch_pairs=16`, `lr_lora=5e-5`, `lr_head=5e-4`, `kappa=1.0`, `max_seq_len=12288`) training on 1× H100 (`node07` GPU 2, item `1797369141830-c008_openr1_math_softmin_mil_v3-ffdecb`, `rc=0`, `13,604.4s` = `3h46m`, peak VRAM `27.44 GB`).
- Verified all output artifacts: `.train.done`, `.eval.done`, `.done`, [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v3/results.json), [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v3/summary.md), `1,236` DeltaBench and `800` val scored traces (`ckpt_best_auroc == ckpt_end` at step 200).

### Result

- **Val trajectory (`steps 25 -> 50 -> 75 -> 100 -> 125 -> 150 -> 175 -> 200`):** `val_auc` rose monotonically to the final step (`0.5388 -> 0.5478 -> 0.5699 -> 0.5779 -> 0.5826 -> 0.5726 -> 0.5920 -> 0.5962`), `pair_acc` peaked at `0.6300` (step 125) / `0.6125` (step 200), `val_bce` fell `0.6994 -> 0.6818`, and passing-trace FP rate dropped `0.531 -> 0.259–0.293` (`pos_min_z_mean=-1.98`, `pos_mean_z_mean=+0.44`, `lora_b_norm_mean=0.1475`).
- **DeltaBench v1 (`ckpt_end = ckpt_best_auroc`, step 200, `n=1,236` / `1,173` error traces / `1,108` clean step traces):**
  - `pool_max_logit_drop`: Overall Macro-F1 **`0.177`** / Sec@1 **`0.137`** / Hit@1 **`0.182`** / Sec@3 `0.344` / **Sec-AUROC `0.600`** / Step@1 `0.040` (`rel_pos_bias=+0.291`); Math F1 `0.149` / Sec@1 `0.098` / Hit@1 `0.159` / **AUC `0.598`**; **Code F1 `0.236` / Sec@1 `0.217` / AUC `0.629`**; PCB F1 `0.179` / AUC `0.608`; General F1 `0.124` / AUC `0.527`.
  - `pool_max_prob_drop_no0`: Overall F1 `0.176` / Sec@1 `0.134` / Hit@1 `0.176` / Sec-AUROC `0.591` / Step@1 `0.039` (`bias=+0.252`); `pool_max_prob_drop` remained pinned at step 0 (`Sec@1=0.048`, `bias=-0.421`) due to `p_{-1}=1.0` with low `z_0`.
  - `pool_neg_min_z`: Overall F1 `0.149` / Sec@1 `0.129` / Hit@1 `0.170` / Sec-AUROC `0.563` / **Step@1 `0.049`** (`~7×` chance; Math `0.047`, Code `0.051`, PCB `0.083`), `bias=+0.298`.
  - DeltaBench section logit profile confirms genuine error localization signal: `err_min = -1.306` is lower than both `pre_err_min = -1.020` (`-0.286`) and `post_err_min = -1.141` (`-0.166`), and non-error reflection sections (`refl_ok_min = -1.055`) are NOT penalized relative to normal non-error sections (`nonrefl_ok_min = -1.096`).

### Insight & what it rules out

- **Failure #1 — Optimization starvation & premature cosine LR decay:** Across all 100 steps of Epoch 1, `grad_norm_head` (`1.55–3.99`) was `4–10×` larger than `grad_norm_lora` (`0.35–0.46`), so joint `clip_grad_norm_(lora + head, 1.0)` choked LoRA gradients by `2–4×`. LoRA only broke symmetry at steps 121–160 (`gn_lora` jumped `0.43 -> 1.44`, `train_loss` dropped `0.691 -> 0.637`, `bag_gap` jumped `+0.05 -> +0.36`), right as cosine LR decayed to `1.29e-5 -> 5.47e-6` and froze `lora_b_norm_mean` (`0.1449 -> 0.1475`) while `val_auc` was still climbing monotonically at step 200. Train loss never dropped below `0.637`.
- **Failure #2 — Terminal `\boxed{}` cliff & late-position drift:** On val, `\boxed{...}` steps averaged `z = -1.551` vs `+0.413` for non-boxed steps (`-1.96` logit drop even on `y=1`!). On DeltaBench, `pool_neg_min_z` predicted the literal last section `47.0%` of the time (`pool_max_logit_drop` `26.6%`) vs `16.0%` true last-section error rate, driving `rel_pos_bias = +0.29 to +0.44` (worst on reflection `+0.436`, strategy-shift `+0.439`, and multi-error `+0.439` slices).
- **Failure #3 — Soft-Min ($\kappa=1$) Long-CoT dilution & between-problem variance:** On `mean(T)=133.6` steps, `softmin(kappa=1.0)` has effective sample size `eff_N=53.3` (`max_w=0.091`, `top5_mass=0.278`), whereas `kappa=2.0` (`eff_N=12.9`, `top5_mass=0.598`) already improves val AUROC (`0.6022` vs `0.5962`) without retraining, and `corr(bag_pos, bag_neg)=+0.321` (`std(pair_mean)=0.428` vs within-pair gap `+0.182`).
- **Rules out backtracking-section false positives as the primary failure mode of standard Soft-Min MIL at this stage:** `refl_ok_min` (`-1.055`) is actually slightly higher (more valid) than `nonrefl_ok_min` (`-1.096`), showing the low `has_reflection` Sec@1 (`0.059`) is driven by late-position drift (`bias=+0.436`) rather than reflection cues being flagged as errors.

### What it means for C008

- Standard Soft-Min MIL ($\kappa=1$) LoRA transfers meaningful process-attribution signal to Long-CoT (even zero-shot to Code `AUC 0.629` and PCB `AUC 0.608`), but is severely under-converged due to head-dominated joint gradient clipping and only 200 steps. Iteration 1 (`iter1_softmin_opt`) will isolate and fix optimization convergence first (decoupled LoRA/head grad clipping, calmer `lr_head=2e-4`, `batch_pairs=8`, `3 epochs = 600 steps`) before modifying the MIL objective in Iteration 2.
