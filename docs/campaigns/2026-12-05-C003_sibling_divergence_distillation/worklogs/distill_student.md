# Worklog: `distill_student`

## 2026-12-05, run 1

```
Run:      Gate 2b single-trace student distillation on frozen Layer-27 embeddings (val sweep: 3 seeds x 8 recipes; locked test: 10 seeds x 3 locked recipes + oracle bounds) from Gate 2a direct-mode pseudo-labels (k1_single vs sibling1)
Command:  srun -p PA100q --gres=gpu:1 -c 4 --mem=48G -J c003_distill bash -c "SMOKE=1 bash scripts/experiments/c003_sibling_divergence_distillation/distill_student/script.sh && bash scripts/experiments/c003_sibling_divergence_distillation/distill_student/script.sh"
Needs:    1 A100 card, ~30 min
Writes:   assets/experiments/c003_sibling_divergence_distillation/distill_student/ (distill_val.json, distill_test.json)
Smoke:    passed, 2 seeds x 5 epochs, <1 min, 1 A100 (plus 2/2 unit tests passed)
Resume:   yes, skips completed val/test stages
Decides:  Gate 2 pass/fail on locked ten-seed test against matched K=1 distillation and D003 outcome-only winners (0.287 VersaPRM early / 0.332 PRM800K)
```

**Ended** 2026-12-06 00:19 after 28 min 55 s on 1 A100 (`PA100q`). `.val.done`, `.test.done`, and `.done` present.

**What was run.** Single-trace student heads (`StepMLP` matching `StepLocalHazard` and 2-layer bidirectional `StepBiTransformer` matching C001's `StepTransformer`) trained on frozen Layer-27 Qwen3-8B embeddings of `train_mc` mixed-task failures (`2,228` VersaPRM, `2,726` PRM800K) using strictly soft/hard cross-entropy against Gate 2a direct-mode pseudo-labels (`k1_single` vs `sibling1`, zero step labels, zero gold-answer text). Early stopping used validation distillation soft CE against Gate 1b `val` pseudo-labels (zero step labels). Locked ten-seed test evaluation ran on ALL labeled failed test traces (`942` VersaPRM / `670` early; `2,013` PRM800K / `1,957` early), also stratified into mixed test tasks ($\hat{p}_i > 0$) and hard always-fail test tasks ($\hat{p}_i = 0$).

**Result — Locked 10-Seed Test** (`assets/experiments/c003_sibling_divergence_distillation/distill_student/distill_test.json`).

### PRM800K (human step labels, n = 2,013; 1,957 early; 963 mixed / 1,050 hard $\hat{p}{=}0$)

| Method (frozen Layer-27, single-trace at test time) | Step@1, all | Step@1, early | AUROC (1st) | Offset | Mixed test | Hard $\hat{p}{=}0$ test |
| --- | --- | --- | --- | --- | --- | --- |
| D003 outcome-only (`factv2_g0.2_bal`, 10 seeds, ref) | 0.332 ± 0.014 | — | 0.767 | -0.40 | — | — |
| C002 zero-shot `Qwen3-8B direct` text judge (ref) | 0.320 | 0.325 | — | +1.06 | — | — |
| `k1_single__StepMLP__T1_soft` ($K=1$) | 0.350 ± 0.010 | 0.358 ± 0.011 | 0.778 | +0.34 | 0.361 | 0.340 |
| `k1_single__StepBiTransformer__T1_soft` ($K=1$) | 0.351 ± 0.008 | 0.358 ± 0.009 | 0.781 | +0.52 | 0.370 | 0.334 |
| `k1_single__StepBiTransformer__T1_soft_cw` ($K=1$) | 0.347 ± 0.016 | 0.354 ± 0.017 | 0.765 | +0.61 | 0.363 | 0.331 |
| `sibling1__StepMLP__T1_soft` ($K>1$) | 0.388 ± 0.010 | 0.396 ± 0.010 | 0.807 | +0.31 | 0.406 | 0.373 |
| `sibling1__StepBiTransformer__T1_soft` ($K>1$) | 0.391 ± 0.010 | 0.399 ± 0.011 | 0.808 | +0.26 | 0.409 | 0.374 |
| **`sibling1__StepBiTransformer__T1_soft_cw` ($K>1$)** | **0.397 ± 0.008** | **0.405 ± 0.009** | **0.813** | **+0.31** | **0.418** | **0.377** |
| `oracle_mixed__StepBiTransformer` (true step labels, mixed train) | 0.434 ± 0.006 | 0.439 ± 0.006 | 0.839 | +0.83 | 0.468 | 0.402 |
| `oracle_all__StepBiTransformer` (true step labels, all train) | 0.462 ± 0.004 | 0.466 ± 0.004 | 0.859 | -0.03 | 0.482 | 0.445 |

### VersaPRM (automatic step labels, n = 942; 670 early; 538 mixed / 404 hard $\hat{p}{=}0$)

| Method (frozen Layer-27, single-trace at test time) | Step@1, all | Step@1, early | AUROC (1st) | Offset | Mixed test | Hard $\hat{p}{=}0$ test |
| --- | --- | --- | --- | --- | --- | --- |
| D003 outcome-only (`c001_value_reldrop`, 10 seeds, ref) | 0.347 ± 0.011 | 0.287 ± 0.016 | — | -0.14 | — | — |
| C002 zero-shot `Qwen3-8B direct` text judge (ref) | 0.254 | 0.354 | — | -2.01 | — | — |
| `k1_single__StepMLP__T1_soft` ($K=1$) | 0.238 ± 0.011 | 0.335 ± 0.016 | 0.478 | -2.31 | 0.211 | 0.275 |
| **`k1_single__StepBiTransformer__T1_soft` ($K=1$)** | **0.241 ± 0.006** | **0.339 ± 0.009** | 0.485 | -2.29 | 0.211 | 0.281 |
| `k1_single__StepBiTransformer__T1_soft_cw` ($K=1$) | 0.239 ± 0.008 | 0.336 ± 0.011 | 0.483 | -2.31 | 0.210 | 0.277 |
| `sibling1__StepMLP__T1_soft` ($K>1$) | 0.191 ± 0.007 | 0.268 ± 0.009 | 0.493 | -2.25 | 0.186 | 0.198 |
| `sibling1__StepBiTransformer__T1_soft` ($K>1$) | 0.206 ± 0.007 | 0.289 ± 0.010 | **0.498** | -2.16 | 0.196 | 0.219 |
| `sibling1__StepBiTransformer__T1_soft_cw` ($K>1$) | 0.203 ± 0.006 | 0.286 ± 0.008 | 0.494 | -2.16 | 0.191 | 0.219 |
| `oracle_mixed__StepBiTransformer` (true step labels, mixed train) | 0.502 ± 0.010 | 0.469 ± 0.031 | 0.818 | +0.21 | 0.484 | 0.527 |
| `oracle_all__StepBiTransformer` (true step labels, all train) | 0.516 ± 0.011 | 0.456 ± 0.034 | 0.826 | +0.30 | 0.506 | 0.528 |

**Insight.**

- **First clean, decisive $K>1$ mixed-outcome win of the project on PRM800K (human labels):** `sibling1__StepBiTransformer__T1_soft_cw` reaches **0.397 ± 0.008** Step@1 (0.405 early, 0.813 AUROC, +0.31 offset), beating matched $K=1$ distillation by **+5.0 pts** (`0.347`, or +4.6 pts over best $K=1$ `0.351`, >5 SD), beating D003 outcome-only (`0.332`) by **+6.5 pts**, beating the zero-shot Qwen3-8B direct text judge (`0.320`) by **+7.7 pts** at a tiny fraction of test-time compute, and closing **64%** of the gap from D003 (`0.332`) to the `oracle_mixed` step-label ceiling (`0.434`).
- **Generalizes beyond mixed training tasks:** on PRM800K's 1,050 hard always-fail ($\hat{p}_i=0$) test traces—which never had a passing sibling in training—`sibling1` still scores **0.377** vs `k1_single` **0.331** (+4.6 pts) and sits within 2.5 pts of `oracle_mixed` (`0.402`).
- **Split verdict — why VersaPRM fails to show a sibling win:** Distillation strictly tracks Stage-1 teacher accuracy. On VersaPRM (14 MMLU-Pro domains), `sibling1_direct` only improved val Step@1 by +0.8 pts (`0.224` → `0.232`, AUROC `0.469` → `0.495`) while becoming substantially sharper/more overconfident on `train_mc` (`norm_H = 0.300`, `max_p = 0.767` vs `single_direct` `norm_H = 0.420`, `max_p = 0.689`; step-1 share drops from 13.7% to 5.1%). Distilling from those overconfident, low-accuracy (`~0.23`) middle-step targets leaves `sibling1` at `0.289` early / `0.206` all (trailing `k1_single` at `0.339` early / `0.241` all, though `sibling1` retains slightly higher AUROC `0.498` vs `0.485`). Meanwhile, `k1_single` direct distillation beats D003 on VersaPRM early errors by +5.2 pts (`0.339` vs `0.287`), while both direct teachers almost never predict the last step (`0.2%–1.3%` on `train_mc`, offset `-2.2`), depressing `all` Step@1 where 29% of VersaPRM automatic labels sit at step $T$.

**What it rules out.**
- That sibling-divergence distillation works blindly regardless of Stage-1 teacher quality: when the same-backbone direct comparator does not improve Stage-1 localization on a domain (VersaPRM direct, +0.8 pts), distilling its sharper distributions hurts Step@1 relative to $K=1$ distillation (`0.289` vs `0.339` early).
- That training strictly on mixed-outcome tasks ($\mathcal{I}_{\mathrm{mix}}$) fails to generalize to hard always-fail test tasks ($\hat{p}_i=0$): on PRM800K, the +4.6 pt sibling gain transfers identically to $\hat{p}_i=0$ test failures (`0.377` vs `0.331`).

**For the campaign's question.** All four C003 experiments are complete and ready for `[RESEARCHER]`'s closing review of D004: decisive win on PRM800K human labels (`0.397` vs `0.347` $K=1$ and `0.332` D003), clear negative on VersaPRM (`0.289` early vs `0.339` $K=1$ and `0.287` D003). The decisive factor is Stage-1 comparator leverage—making interactive/tool-use agent trajectories (where sibling rollouts share actions/states) and stronger/better-prompted Stage-1 comparators (fixing the `sibling1_reasoning` premature-anchoring failure) the exact open leverage points.
