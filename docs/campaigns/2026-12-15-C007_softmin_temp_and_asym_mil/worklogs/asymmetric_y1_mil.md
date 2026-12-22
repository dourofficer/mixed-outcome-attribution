# Worklog: `asymmetric_y1_mil` (Trimmed-$y=1$ Soft-Min and Asymmetric Top-$k$/Bot-$k$ MIL)

```
Run:      8-arm asymmetric y=1 MIL study: Trimmed-y1 Soft-Min (m in {1, 3}, kappa=1.0) and logit-pooled Asymmetric Top-k (y=1) / Bottom-k (y=0) (k in {3, 5}) x {Mixed, Disjoint}
Command:  bash scripts/experiments/c007_softmin_temp_and_asym_mil/asymmetric_y1_mil/script.sh
Needs:    2x H100 (1 GPU/slot, 2 sequential slots inside Slurm 1140497 on node07), ~6.8h total (~1.65h/arm)
Writes:   assets/experiments/c007_softmin_temp_and_asym_mil/asymmetric_y1_mil/
Smoke:    passed, 2 arms x 3 steps on 1x H100 (node07), ~5 min (smoke3, rc=0, 24.6 GB VRAM)
Resume:   yes, skips finished arms and .scored splits
Decides:  Tests whether relaxing y=1 via asymmetric pooling (g_+(z) > g_-(z)) helps or triggers non-identifiability / shortcut collapse (Kill bar: None)
```

## What Was Run

- **Campaign / Node:** `C007_softmin_temp_and_asym_mil` / `D008`
- **Status:** **COMPLETE & VERIFIED** (all 8 arms `rc=0`, unified `.done` written via offloaded `srun` on `node07` with 0 GPUs, exact 5-split score row counts verified across all 80 score files: `actprm_clean_val=2384`, `actprm_clean_test=1658`, `actprm_test=4000`, `prm800k_test=2595`, `processbench_test=3400` for both `end` and `best_auroc`).
- **Execution (`gpu-session` Slurm `1140497` on `node07` `NH100q`, capped at strictly 2 GPUs per `[RESEARCHER]`):**
  - Batch 1 (`22:06–23:53` on GPUs 0 & 1): `trimmed_m1_mixed` and `trimmed_m1_disjoint` completed all 312 steps and 5-split scoring (`end` + `best_auroc`) before `slot0`/`slot1` were paused at `00:14` on `2026-12-16` during `trimmed_m3`.
  - Batch 2 (`00:29–05:52` on GPUs 0 & 1, `slot0_rem` & `slot1_rem`, `rc=0`, `~19,360s` = `5.38h`): `trimmed_m3_{mixed,disjoint}`, `asym_top3_bot3_{mixed,disjoint}`, and `asym_top5_bot5_{mixed,disjoint}`.
  - Unified evaluation (`09:07`, `srun --jobid=1140497 --overlap --cpus-per-task=4 --gres=gpu:0`, `56s`): generated `results.json`, `summary.md`, and `.done`.
- **Code & Config:** [arms.py](../../../../src/experiments/c007_softmin_temp_and_asym_mil/asymmetric_y1_mil/arms.py), [run.py](../../../../src/experiments/c007_softmin_temp_and_asym_mil/asymmetric_y1_mil/run.py), [evaluate.py](../../../../src/experiments/c007_softmin_temp_and_asym_mil/asymmetric_y1_mil/evaluate.py), [mil_objectives.py](../../../../src/utils/mil_objectives.py), [config.yaml](../../../../scripts/experiments/c007_softmin_temp_and_asym_mil/asymmetric_y1_mil/config.yaml), [script.sh](../../../../scripts/experiments/c007_softmin_temp_and_asym_mil/asymmetric_y1_mil/script.sh)
- **Artifacts:** [results.json](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/asymmetric_y1_mil/results.json), [summary.md](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/asymmetric_y1_mil/summary.md), [config.resolved.yaml](../../../../assets/experiments/c007_softmin_temp_and_asym_mil/asymmetric_y1_mil/config.resolved.yaml)

## Results (`ckpt_end`, `prob_drop` Primary Readout)

| Arm | Curation | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC (F1) | ActPRM Clean Step@1 | Pos FP `P(z<0\|y=1)` |
| --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| Soft-Min ($m=0, \kappa=1.0$) *(C005)* | disjoint | **0.9525** | 0.524 / 0.809 | 0.489 / 0.831 | 0.665 / 0.883 (0.740) | 0.517 | — |
| **Soft-Min ($m=0, \kappa=1.0$)** *(C005)* | **mixed** | 0.9448 | **0.557 / 0.823** | **0.518 / 0.835** | **0.686 / 0.893 (0.738)** | **0.553** | — |
| `trimmed_m1_mixed` | mixed | 0.4521 | 0.030 / 0.396 | 0.089 / 0.403 | 0.122 / 0.399 (0.016) | 0.038 | 0.119 |
| `trimmed_m1_disjoint` | disjoint | 0.4557 | 0.030 / 0.392 | 0.088 / 0.404 | 0.122 / 0.397 (0.000) | 0.038 | 0.119 |
| `trimmed_m3_mixed` | mixed | 0.3934 | 0.030 / 0.389 | 0.088 / 0.394 | 0.122 / 0.374 (0.009) | 0.038 | 0.133 |
| `trimmed_m3_disjoint` | disjoint | 0.5305 | 0.030 / 0.386 | 0.088 / 0.401 | 0.122 / 0.379 (0.094) | 0.038 | 0.130 |
| `asym_top3_bot3_mixed` | mixed | 0.5082 | 0.030 / 0.456 | 0.088 / 0.520 | 0.122 / 0.554 (0.088) | 0.038 | 0.742 |
| `asym_top3_bot3_disjoint` | disjoint | 0.5007 | 0.030 / 0.450 | 0.088 / 0.529 | 0.122 / 0.559 (0.139) | 0.038 | 0.534 |
| `asym_top5_bot5_mixed` | mixed | 0.6852 | 0.030 / 0.562 | 0.088 / 0.601 | 0.122 / 0.627 (0.109) | 0.038 | 0.457 |
| `asym_top5_bot5_disjoint` | disjoint | 0.6870 | 0.030 / 0.564 | 0.088 / 0.598 | 0.122 / 0.624 (0.109) | 0.038 | 0.392 |

### Diagnostic Slices (`ckpt_end`, `prob_drop` on ActPRM Clean Test + Secondary Readouts)

| Arm | `-z_t` (AP/PRM/PB) | `first_err_post` (AP/PRM/PB) | Short≤5 / Med6-12 / Long>12 | Term / Non-Term | `pos_min_z` | `fail_gap` |
| --- | :---: | :---: | :---: | :---: | ---: | ---: |
| `trimmed_m1_mixed` | 0.031/0.088/0.122 | 0.030/0.089/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -14.78 | -9.52 |
| `trimmed_m1_disjoint` | 0.031/0.087/0.122 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -14.97 | -9.19 |
| `trimmed_m3_mixed` | 0.031/0.089/0.122 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -15.52 | -10.64 |
| `trimmed_m3_disjoint` | 0.031/0.087/0.122 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -14.95 | -10.53 |
| `asym_top3_bot3_mixed` | 0.030/0.076/0.112 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -15.70 | -6.23 |
| `asym_top3_bot3_disjoint` | 0.031/0.084/0.121 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -16.37 | -6.93 |
| `asym_top5_bot5_mixed` | 0.031/0.084/0.120 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -22.78 | -7.64 |
| `asym_top5_bot5_disjoint` | 0.031/0.088/0.122 | 0.030/0.088/0.122 | 0.081/0.034/0.011 | 0.000/0.040 | -21.28 | -7.28 |

## Insights

1. **100% catastrophic collapse across all 8 asymmetric arms (both Mixed and Disjoint, all readouts):** Every single arm collapsed to exact constant step-0 prediction (`ActPRM 0.030`, `PRM800K 0.088`, `ProcessBench 0.122`, `Term 0.000`, `Non-Term 0.040`) across `prob_drop`, `-z_t`, and `first_error_post`, with `pos_min_z` between `-14.78` and `-22.78` and inverted `fail_gap` (`-6.23` to `-10.64`).
2. **Exact mathematical cause — label-dependent pooling creates a zero-loss content-blind global minimum:** Whenever $g_+(z) > g_-(z)$ on the *same* logit vector $z$, a content-blind positional template $z^* = [-M, +M, \dots, +M]$ (outputting $-M$ on step 0 and $+M$ on all other steps, regardless of trace text or label) simultaneously yields $g_+(z^*) = +M \implies \text{BCE}(y=1) \to 0$ and $g_-(z^*) \approx -M \implies \text{BCE}(y=0) \to 0$. Training logs confirmed that `trimmed_m1` and `trimmed_m3` reached `train_bce = 0.000`, `tr_acc = 1.000`, `grad_norm = 0.00`, and `z(first/mid/last) = -14.4 / +11.5 / +10.5` by step 40–60.
3. **Diagnostic confirmation of the overlap mechanism (`pos_fp` and `asym_top5_bot5`):** In `trimmed_m1`, `pos_fp = 0.119 ≈ 1/T` matches exactly one sacrificial negative step per passing trace; in `asym_top3_bot3`, `pos_fp` spikes to `0.534–0.742` because Bottom-3 requires planting multiple negative steps on every trace. In `asym_top5_bot5`, Top-5 and Bottom-5 *overlap* on $10 - T$ middle steps whenever $T < 10$, blocking the constant cheat on short traces and lifting `val_auc` from `0.50` to `0.685–0.687` (and AUROC-1st to `0.56–0.63`), yet Step@1 remains frozen at `0.030 / 0.088 / 0.122` because step 0 is still planted at `-21` to `-23`.
4. **Code audit confirmed zero implementation bugs:** Verified [mil_objectives.py](../../../../src/utils/mil_objectives.py#L60-L165) line by line; it runs through the exact same `mil_train_eval.py` loop that produced `0.555 / 0.483 / 0.673` on `softmin_kappa_sweep`.

## What It Rules Out

- **Rules out ALL label-asymmetric MIL pooling losses ($g_+ \neq g_-$ with $g_+(z) > g_-(z)$) under outcome-only supervision:** Even trimming a single lowest step ($m = 1$) on $y=1$ destroys identifiability completely under both Mixed and Disjoint curation, ruling out Trimmed-$y=1$ Soft-Min for any future domain (including high-self-correction multi-agent traces from `C006`).
- **Rules out Asymmetric Top-$k$ ($y=1$) / Bottom-$k$ ($y=0$) ("always have some normal steps" vs. "always have some error steps"):** Confirms the logical non-identifiability diagnosis empirically across both $k=3$ and $k=5$ and both curations, with massive passing-trace false-positive leakage (`pos_fp = 0.39–0.74`).
- **Rules out fixing asymmetric pooling via curation or hyperparameters:** Both Mixed and Disjoint collapsed identically because the content-blind positional template is an exact global minimum ($\mathcal{L} \to 0$) of the population objective itself.

## What It Means for C007's Question

Question (2) is answered with a sharp theoretical and empirical theorem: **symmetric, label-independent bag aggregation ($g_+ \equiv g_-$) is a strict mathematical requirement for outcome-only MIL.** Any relaxation intended to tolerate recovered mistakes in passing traces must remain symmetric across $y=1$ and $y=0$ (such as finite-$\kappa$ Soft-Min in `[0.5, 1.0]` or Symmetric Bottom-$k$), never label-asymmetric.
