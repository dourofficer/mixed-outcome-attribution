# Worklog: `fixed_budget_distill`

## 2026-12-06, run 1

```
Run:      Fair fixed-rollout-budget comparison of k1_single (all failures + true K=1 rollout budgets: 24k×1 on ActPRM and 1500×1 on PRM800K) vs hybrid (sibling1 on mixed + k1_single on p_hat=0) vs sibling1_mixed across locked 10-seed evaluation on PRM800K (n=2,013) and ActPRM (n=1,716)
Commands:
  srun -p PA100q,NA100q --gres=gpu:4 -c 16 --mem=128G -J c003_fb_pl bash -c "SMOKE=1 bash scripts/experiments/c003_sibling_divergence_distillation/fixed_budget_distill/script.sh && STAGE=prep bash scripts/experiments/c003_sibling_divergence_distillation/fixed_budget_distill/script.sh && STAGE=pseudolabels bash scripts/experiments/c003_sibling_divergence_distillation/fixed_budget_distill/script.sh"
  srun -p PA100q,NA100q,PA10080q --gres=gpu:1 -c 4 --mem=64G -J c003_fb_dist bash -c "STAGE=distill bash scripts/experiments/c003_sibling_divergence_distillation/fixed_budget_distill/script.sh && touch assets/experiments/c003_sibling_divergence_distillation/fixed_budget_distill/.done"
Needs:    4 A100 (1h 43m prep + pseudolabels including smoke) + 1 A100 (2h 39m 10-seed distillation)
Writes:   assets/experiments/c003_sibling_divergence_distillation/fixed_budget_distill/
Smoke:    passed end-to-end (splits, unbatched L27 embed, single_direct pseudolabels, 2-seed distill)
Resume:   yes, per-shard jsonl / npz and stage file checks
Decides:  whether the K>1 sibling-divergence distillation win survives when k1_single is allowed 100% of failed traces in train_mc and when K=1 is given the exact same total rollout budget (N·K) on distinct tasks
```

**Data & budget setup** (`setup/dataset/actprm_k1_budget_24k_v1.yaml`, `setup/model/qwen3_8b_frozen_v1.yaml`, `setup/model/qwen3_8b_sibling_comparator_v1.yaml`; zero step labels, zero gold-answer text).
- **PRM800K:** Full `train_mc` (1,500 tasks, 8,301 rollouts, 7,497 embedded fails = 2,726 mixed + 4,771 $\hat{p}=0$; val = 1,455 fails). Fixed 1,500-rollout sub-budget compares `1,500 tasks × K=1` (1,500 rollouts, 1,295 fails) against `263 tasks × all rollouts` (1,498 rollouts, 1,362 fails, 478 mixed).
- **ActPRM:** Exact 24,000-rollout budget compares `12,000 tasks × K=2` (24,000 rollouts, 14,939 embedded fails = 1,638 mixed + 13,301 $\hat{p}=0$) against `24,000 tasks × K=1` (12,000 original tasks × 1 + 12,000 strictly task-disjoint extra tasks × 1 [pass=4,374, fail=7,626, 7,603 embedded] = 24,000 rollouts, 15,072 embedded fails).

**Locked 10-Seed Test Results (`assets/experiments/c003_sibling_divergence_distillation/fixed_budget_distill/fixed_budget_distill.json`).** All rows below show the locked primary recipe `StepBiTransformer__T1_soft_cw` (plus the best alternative recipe where relevant).

### PRM800K locked test (`n = 2,013`, 963 mixed / 1,050 hard $\hat{p}=0$)

| Regime & Recipe | $n_{\text{train}}$ | Step@1, all | Step@1, early | AUROC (1st) | Offset | Mixed (963) | Hard $\hat{p}{=}0$ (1,050) |
| --- | --: | --: | --: | --: | --: | --: | --: |
| `k1_single_mixed` (`BiTrans_cw`) | 2,726 | 0.353 ± 0.011 | 0.361 | 0.778 | +0.40 | 0.366 | 0.340 |
| `k1_single_all` (`BiTrans_cw`, all `train_mc` fails) | 7,497 | 0.339 ± 0.010 | 0.345 | 0.739 | +0.94 | 0.359 | 0.321 |
| `k1_single_all` (`StepMLP`, best $K=1$ all-fails) | 7,497 | 0.340 ± 0.009 | 0.347 | 0.761 | +0.59 | 0.351 | 0.330 |
| `hybrid_all_w1` (`BiTrans_cw`, equal weight) | 7,497 | 0.386 ± 0.010 | 0.394 | 0.801 | +0.36 | 0.408 | 0.366 |
| `hybrid_all_w2` (`BiTrans_cw`, 2× mixed weight) | 7,497 | 0.387 ± 0.012 | 0.395 | 0.803 | **+0.26** | 0.405 | 0.371 |
| **`sibling1_mixed` (`BiTrans_cw`, mixed only)** | **2,726** | **0.398 ± 0.007** | **0.407** | **0.812** | +0.35 | **0.423** | **0.375** |
| *1,500-rollout budget:* `budget1500_k1_1500x1` (`BiTrans_cw`) | 1,295 | 0.336 ± 0.009 | 0.343 | 0.764 | +0.57 | 0.356 | 0.318 |
| *1,500-rollout budget:* `budget1500_k1_1500x1` (`BiTrans`, best $K=1$) | 1,295 | 0.345 ± 0.011 | 0.352 | 0.781 | +0.42 | 0.360 | 0.331 |
| *1,500-rollout budget:* **`budget1500_hybrid_w1` (`BiTrans_cw`)** | **1,362** | **0.363 ± 0.009** | **0.370** | **0.793** | +0.59 | **0.383** | **0.346** |

### ActPRM locked test (`n = 1,716`, 223 mixed / 1,493 hard $\hat{p}=0$, exact 24,000-rollout budget)

| Regime & Recipe | $n_{\text{train}}$ | Step@1, all | Step@1, early | AUROC (1st) | Offset | Mixed (223) | Hard $\hat{p}{=}0$ (1,493) |
| --- | --: | --: | --: | --: | --: | --: | --: |
| `k1_single_mixed` (`BiTrans_cw`) | 1,638 | 0.389 ± 0.008 | 0.388 | 0.780 | +0.05 | 0.440 | 0.381 |
| `k1_single_12kx2_all` (`BiTrans_cw`, all 12k×2 fails) | 14,939 | 0.381 ± 0.006 | 0.386 | 0.766 | +0.11 | 0.427 | 0.374 |
| `k1_single_24kx1` (`BiTrans_cw`, true 24k×1 budget) | 15,072 | 0.388 ± 0.007 | 0.390 | 0.769 | +0.12 | 0.428 | 0.382 |
| `k1_single_24kx1` (`StepMLP`, best 24k×1 recipe) | 15,072 | 0.393 ± 0.011 | 0.396 | 0.780 | -0.05 | 0.439 | 0.386 |
| `hybrid_12kx2_w1` (`BiTrans_cw`, equal weight) | 14,939 | 0.406 ± 0.013 | 0.407 | 0.793 | +0.06 | 0.452 | 0.399 |
| `hybrid_12kx2_w4` (`BiTrans_cw`, 4× mixed weight) | 14,939 | 0.408 ± 0.016 | 0.411 | 0.794 | -0.09 | 0.448 | 0.403 |
| **`sibling1_mixed` (`BiTrans_cw`, mixed only)** | **1,638** | **0.429 ± 0.007** | **0.430** | **0.816** | **-0.05** | **0.455** | **0.425** |

**Teacher quality diagnostic on `val` (explaining why adding $\hat{p}=0$ traces hurts):**
- **PRM800K:** `single_direct` drops from **0.376** (offset `+0.02`, `norm_H=0.450`) on `val/mixed` (n=567) down to **0.300** (offset `+1.38`, `norm_H=0.570`) on `val/p0` (n=789), while `sibling1_direct` reaches **0.439** on `val/mixed`.
- **ActPRM:** `single_direct` drops from **0.413** (`norm_H=0.600`) on `val/mixed` (n=341) down to **0.394** (`norm_H=0.625`) on `val/p0` (n=2,237), while `sibling1_direct` reaches **0.449** on `val/mixed`.

**Insight.**

- **The fixed-budget fairness objection is completely resolved—in favor of $K>1$:** Giving `k1_single` 100% of failed traces (or a full 24,000 distinct tasks × $K=1$ budget on ActPRM) does *not* close the gap; it actually makes `k1_single` slightly *worse* than mixed-only `k1_single` on both datasets (`0.353 → 0.339` PRM800K; `0.389 → 0.381/0.388` ActPRM) because always-fail ($\hat{p}_i=0$) tasks carry noisier single-trace pseudo-labels with higher entropy and late drift.
- **Double benefit of $K>1$ mixed-outcome rollouts:** Sampling $K>1$ rollouts per task provides (1) a **label-free quality filter** that isolates moderate-difficulty mixed tasks where pseudo-labeling is cleaner, AND (2) **same-task passing siblings** that lift pseudo-label quality further. Using only the mixed-task failures (`sibling1_mixed`), our locked student beats `k1_single_all` by **+5.9 pts (+0.073 AUROC)** on PRM800K (`0.398` vs `0.339`) and beats true fixed-budget `k1_single_24kx1` by **+4.1 pts (+0.047 AUROC)** on ActPRM (`0.429` vs `0.388`; +3.6 pts over best 24k×1 recipe `0.393`) while using **2.7× to 9.1× less teacher pseudo-labeling compute**, and beating every $K=1$ baseline even on hard $\hat{p}=0$ test tasks (`0.375` vs `0.321`–`0.340` PRM800K; `0.425` vs `0.374`–`0.386` ActPRM).
- **Exact fixed sub-budget win on PRM800K too:** At a strict 1,500-rollout budget (`263 tasks × K≈5.7` vs `1,500 tasks × K=1`), `budget1500_hybrid_w1` (`0.363 ± 0.009`) beats `budget1500_k1_1500x1` (`0.336` matched / `0.345` best) by **+1.8 to +2.7 pts**.

**What it rules out.**
- That our Gate 2 sibling-distillation win was an artifact of starving `k1_single` of $\hat{p}_i=0$ training traces or denying $K=1$ additional distinct tasks at equal rollout budget $N \cdot K$.
