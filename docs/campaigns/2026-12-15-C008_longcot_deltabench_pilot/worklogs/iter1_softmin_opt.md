# Worklog: `iter1_softmin_opt`

## 2026-12-16 — Iteration 1 (optimization convergence fix, same Soft-Min $\kappa=1$) completed; +5.5 pts val AUROC and +2.8 to +4.9 pts DeltaBench gains across all readouts

```
Run:      Iteration 1 of /goal loop: fix v3 optimization starvation & under-convergence (decoupled LoRA/head grad clipping, lr_head=2e-4, batch_pairs=8 x 3 epochs = 600 steps, same Soft-Min kappa=1) on fixed openr1_math_cert_12k_v2 -> DeltaBench v1
Command:  bash scripts/experiments/c008_longcot_deltabench_pilot/iter1_softmin_opt/script.sh
Needs:    1x H100 (node07, gpu-session 1140497, GPU 0), ~5.5h
Writes:   assets/experiments/c008_longcot_deltabench_pilot/iter1_softmin_opt/
Smoke:    passed, 8 train pairs / 8 val / 12 DeltaBench, 1.0 min (60.2s), 1x H100 (active LoRA B norm 0.015, clean step-2 bag logits +0.014 / -0.024)
Resume:   yes, skips finished stages if ckpt_end.pt and final score JSONLs exist
Decides:  None (Iteration 1 of iterative improvement loop)
```

### What was run

- Passed 1/1 unit test on `node07` (`test_iter1.py`, verifying `clip_decoupled_grads` leaves small LoRA grads unscaled when head grad norm is large) and 1-GPU smoke into [smoke/](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/iter1_softmin_opt/smoke/) (`rc=0`, `60.2s`, `15.7 GB` VRAM).
- Ran full 3-epoch (`600` opt steps, `batch_pairs=8`, `lr_lora=5e-5`, `lr_head=2e-4`, decoupled `max_grad_norm=1.0`, `kappa=1.0`, `max_seq_len=12288`) training on 1× H100 (`node07` GPU 0, item `1797383513486-c008_iter1_softmin_opt-0c5fdb`, `rc=0`, `5h32m`, peak VRAM `33.44 GB`).
- Verified all output artifacts: `.train.done`, `.eval.done`, `.done`, [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/iter1_softmin_opt/results.json), [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/iter1_softmin_opt/summary.md), and exact row counts (`1,236` DeltaBench and `800` val rows for both `ckpt_best_auroc` @ step 450 and `ckpt_end` @ step 600).

### Result

- **Training & val trajectory (`steps 75 -> 150 -> 200 -> 225 -> 300 -> 375 -> 400 -> 450 -> 525 -> 600`):** Train loss converged from `0.695 -> 0.490` (`tr_acc 0.536 -> 0.757`, `bag_gap +0.054 -> +1.653`, `lora_b_norm_mean 0.108 -> 0.239`). Pure-Mixed `val_auc` jumped from `v3`'s `0.5962` to **`0.6514`** (`ckpt_best_auroc` @ step 450, `+5.5 pts`) and **`0.6510`** (`ckpt_end` @ step 600); `pair_acc` rose `0.6125 -> 0.6775` peak (`0.6700` @ 450 / `0.6725` @ 600, `+6.0 pts`); passing-trace step FP rate dropped more than half (`0.293 -> 0.139` @ 600, `pos_mean_z = +1.89`). Val BCE reached its minimum at step 400 (`0.6678`) before drifting slightly to `0.7087` at step 600 as logit scale grew.
- **DeltaBench v1 (`n=1,236` / `1,173` error traces / `1,108` clean step traces; vs `v3`):**
  - `pool_max_logit_drop` (`ckpt_end`): Overall Macro-F1 **`0.205`** (`+2.8` vs `v3` `0.177`, now clearly beating longest-section baseline `0.189`) / Sec@1 **`0.154`** (`+1.7`) / Hit@1 **`0.205`** (`+2.3`) / Sec@3 **`0.388`** (`+4.4`) / **Sec-AUROC `0.628`** (`+2.8`, `0.629` @ best) / Step@1 **`0.062`** (`+2.2`); Math F1 **`0.175`** (`+2.6`) / Sec@1 `0.108` / Hit@1 `0.183` / **AUC `0.631`** (`+3.3`) / Math Step@1 `0.051`; Code Sec@1 `0.215` (`0.223` @ best); PCB `0.147`; Gen `0.171`.
  - `pool_neg_min_z` (`ckpt_best_auroc` @ 450 / `ckpt_end` @ 600): Overall F1 `0.189 / 0.192` (`+4.3` vs `v3`) / **Sec@1 `0.160 / 0.153`** (`+3.1`) / Hit@1 `0.204 / 0.196` / Sec-AUROC `0.616 / 0.611` (`+5.3`) / **Step@1 `0.068 / 0.064`** (`~10×` chance); **Math F1 `0.186 / 0.188`** (`+4.9`) / **Math Sec@1 `0.139 / 0.134`** (`+3.3`, `2.3×` chance) / **Math Hit@1 `0.202 / 0.196`** / **Math AUC `0.638 / 0.635`** (`+6.0`) / **Math Step@1 `0.0725`** (`~13×` chance, `Step-AUROC = 0.653`).
  - Diagnostic section-transition readout `sec_min_drop` (`min_z[k-1] - min_z[k]`, `ckpt_end`): Overall F1 **`0.207`** / **Sec@1 `0.167`** / **Hit@1 `0.213`** / Math F1 **`0.194`** / Math Hit@1 **`0.206`** / Math AUC **`0.638`**, cutting section-length bias in half (`lenR +0.43 -> +0.22`).
- **True local error dip amplitude nearly tripled:** On DeltaBench, paragraph-aligned dip at `t*` grew `2.5×` (`-0.207 -> -0.526`: `z(t*-1)=-0.481 -> z(t*)=-1.007 -> z(t*+1)=-0.668`), and section-aligned `pre - err` gap tripled (`+0.286 -> +0.862`: `pre=-1.119, err=-1.981, post=-1.629`).

### Insight & what it rules out

- **Confirms optimization starvation was a major bottleneck in `v3`:** Simply decoupling LoRA/head gradient clipping, calming `lr_head=2e-4`, and training 600 steps (without touching the MIL loss or data) raised `val_auc` by `+5.5 pts`, `pair_acc` by `+6.0 pts`, DeltaBench Macro-F1 by `+2.8–4.9 pts`, Sec-AUROC by `+2.8–6.0 pts`, and Step@1 to `0.068` (`0.0725` Math).
- **Rules out backtracking/reflection false positives even after full convergence:** On converged `iter1`, `refl_ok_min` (`-1.306`) remains *higher* (more valid) than `nonrefl_ok_min` (`-1.437`), and on val `y=1` backtracking paragraphs score `+1.969` vs `+1.885` for normal interior paragraphs.
- **Rules out post-hoc `kappa` as the primary remaining bottleneck:** After convergence, `eff_N(k=1.0)` naturally tightened from `53 -> 16.4`, and post-hoc `k=2.0` adds only `+0.0029` val AUROC (`0.6510 -> 0.6539`).
- **Pinpoints the #1 remaining failure — massive `\boxed{}` / terminal-step shortcut:** On val (`ckpt_end`), interior paragraphs average `+1.885` (`y=1`) / `+1.558` (`y=0`), whereas `\boxed{}` paragraphs plummet to `-0.119` (`y=1`) / `-1.440` (`y=0`) — a `-2.0` to `-3.0` cliff carrying **`4×` the separation** (`+1.32` vs `+0.33`) and pulling Soft-Min weights to the end (`topw_relpos = 0.71–0.73`). On DeltaBench, `LAST section min_z = -2.870` (`z[-1] = -2.427`), still far below `err_min = -1.981`, causing `34.6–37.0%` last-section predictions under `neg_min_z` (`rel_pos_bias = +0.33 to +0.40`, worst on reflection `+0.38–0.41` and strategy-shift `+0.42–0.43`). Crucially, interior steps alone already hold `0.642` val AUROC (`99%` of full `0.651`).
- **Pinpoints the #2 remaining failure — between-problem variance:** `corr(S+, S-) = +0.221` and `std(pair_mean) = 1.010` remains larger than `pair_gap = +0.716`, explaining why `pair_acc` (`0.6725`) still exceeds global `val_auc` (`0.6510`).

### What it means for C008

- Pure optimization fixes moved Soft-Min MIL cleanly past the longest-section baseline and tripled local error dip amplitude, establishing a strong converged $\kappa=1$ baseline (`Val AUROC 0.651`, `DB Macro-F1 0.205`, `Sec@1 0.160`, `Sec-AUROC 0.629`, `Math AUC 0.638`). Iteration 2 (`iter2_noterm_softmin`) will directly target the #1 remaining algorithmic failure—the terminal `\boxed{}` shortcut—by symmetrically masking terminal/boxed answer steps out of the Soft-Min training pool.
