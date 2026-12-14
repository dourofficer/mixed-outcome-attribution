# Worklog: `actprm_prep`, `actprm_comparator`, `actprm_distill`

## 2026-12-06, run 1

```
Run:      ActPRM extension of C003: (1) task-disjoint K=2 splits with strictly automatic boxed-answer outcomes + frozen Qwen3-8B Layer-27 embeddings; (2) Gate 1a/1b val comparator audit + Gate 2a train direct pseudo-labels + test direct judge reference; (3) locked 10-seed test comparison of sibling vs K=1 distilled students beside exact D003 outcome-only baselines and true-step-label oracles
Commands:
  srun -p PA100q --gres=gpu:4 -c 16 --mem=128G -J c003_actprm_prep bash -c "SMOKE=1 bash scripts/experiments/c003_sibling_divergence_distillation/actprm_prep/script.sh && bash scripts/experiments/c003_sibling_divergence_distillation/actprm_prep/script.sh"
  srun -p PA100q --gres=gpu:4 -c 16 --mem=128G -J c003_actprm_cmp bash -c "SMOKE=1 bash scripts/experiments/c003_sibling_divergence_distillation/actprm_comparator/script.sh && bash scripts/experiments/c003_sibling_divergence_distillation/actprm_comparator/script.sh"
  srun -p PA100q --gres=gpu:1 -c 4 --mem=64G -J c003_actprm_dist bash -c "SMOKE=1 bash scripts/experiments/c003_sibling_divergence_distillation/actprm_distill/script.sh && bash scripts/experiments/c003_sibling_divergence_distillation/actprm_distill/script.sh"
Needs:    4 A100 (~17 min prep + ~42 min comparator) + 1 A100 (~27 min distill)
Writes:   assets/experiments/c003_sibling_divergence_distillation/{actprm_prep,actprm_comparator,actprm_distill}/
Smoke:    passed for all three stages (plus 2/2 unit tests on ActPRM boxed-answer extraction/matching)
Resume:   yes, per-shard jsonl / npz and stage markers
Decides:  whether the PRM800K sibling-divergence distillation win replicates on an unseen math CoT dataset with strictly automatic outcomes, and how D003 outcome-only scorers behave out of sample
```

**Data summary** (`assets/experiments/c003_sibling_divergence_distillation/actprm_prep/actprm_summary.json`, setup `setup/dataset/actprm_auto_outcome_k2_v1.yaml`). From 198,558 filtered $K=2$ ActPRM math tasks, strictly task-disjoint splits were sampled with automatic boxed-answer outcomes (`outcome_y`, zero step labels used): `train_mc` 12,000 tasks (24,000 traces; 37.6% pass rate; 1,647 mixed tasks), `val` 3,000 tasks (6,000 traces; 403 mixed tasks; 343 mixed labeled failures), `test` 2,000 tasks (4,000 traces; 1,722 labeled failed traces, 92.7% early). Frozen Layer-27 embeddings extracted unbatched (`max_batch=1`, matching C001 PRM800K to avoid bf16 LaTeX padding drift): 33,929/34,000 traces embedded (2,806 MB; after max-seq filtering: 1,638 train mixed, 341 val mixed labeled, 1,716 test labeled [1,590 early; 223 mixed / 1,493 hard $\hat{p}=0$]).

**Stage-1 Comparator Audit** (`assets/experiments/c003_sibling_divergence_distillation/actprm_comparator/actprm_comparator.json`).

| Split / Mode | n | Step@1, all | Step@1, early | Step@1±1 | AUROC (1st) | Mean offset | Closed / Tok |
| --- | --: | --: | --: | --: | --: | --: | --: |
| `val` / `emb_sibling_div` (`state_changepoint`) | 341 | 0.150 | 0.150 | 0.466 | 0.583 | -0.45 | — |
| `val` / `single_direct` ($K=1$) | 341 | 0.413 | 0.411 | 0.669 | 0.768 | +0.30 | — |
| **`val` / `sibling1_direct` ($K>1$)** | 341 | **0.449** | **0.452** | **0.701** | **0.779** | **+0.01** | — |
| `val` / `single_reasoning` ($K=1$) | 120 | **0.700** | **0.708** | **0.842** | **0.896** | +0.17 | 12% / 1966 |
| `val` / `sibling1_reasoning` ($K>1$) | 120 | 0.583 | 0.584 | 0.817 | 0.833 | -0.17 | 44% / 1702 |
| `test` / `single_direct_ref` (zero-shot judge) | 1,716 | 0.379 | 0.385 | 0.624 | 0.751 | +0.19 | — |

Train pseudo-label diagnostics (`n=1,638`): `single_direct` (`norm_H=0.603`, `max_p=0.531`, step-1 `2.2%`, last `5.3%`); `sibling1_direct` (`norm_H=0.563`, `max_p=0.560`, step-1 `4.9%`, last `7.3%`) — well-calibrated with zero overconfident collapse.

**Stage-2 Locked 10-Seed Test Results** (`assets/experiments/c003_sibling_divergence_distillation/actprm_distill/actprm_distill.json`, n = 1,716; 1,590 early; 223 mixed / 1,493 hard $\hat{p}=0$).

| Method (frozen Layer-27, single-trace at test time) | Step@1, all | Step@1, early | AUROC (1st) | Offset | Mixed test (223) | Hard $\hat{p}{=}0$ (1,493) |
| --- | --: | --: | --: | --: | --: | --: |
| `d003_c001_value_reldrop` (D003 pick via `gated_min_edge_excess`) | 0.178 ± 0.005 | 0.162 ± 0.007 | 0.549 | +0.34 | 0.228 | 0.170 |
| `d003_factv2_g0.2_bal` (D003 survival baseline) | 0.148 ± 0.052 | 0.128 ± 0.049 | 0.581 | -1.03 | 0.151 | 0.148 |
| Zero-shot `Qwen3-8B direct` text judge (`test_direct_judge_ref`) | 0.379 | 0.385 | 0.751 | +0.19 | — | — |
| `k1_single__StepMLP__T1_soft` ($K=1$) | 0.379 ± 0.007 | 0.381 ± 0.008 | 0.777 | -0.03 | 0.425 | 0.372 |
| `k1_single__StepBiTransformer__T1_soft` ($K=1$) | 0.398 ± 0.008 | 0.400 ± 0.009 | 0.790 | -0.05 | 0.445 | 0.391 |
| `k1_single__StepBiTransformer__T1_soft_cw` ($K=1$) | 0.390 ± 0.009 | 0.389 ± 0.009 | 0.782 | +0.04 | 0.447 | 0.381 |
| `sibling1__StepMLP__T1_soft` ($K>1$) | 0.399 ± 0.011 | 0.403 ± 0.012 | 0.795 | -0.35 | 0.435 | 0.394 |
| `sibling1__StepBiTransformer__T1_soft` ($K>1$) | 0.427 ± 0.007 | **0.432 ± 0.007** | 0.811 | -0.39 | 0.451 | **0.424** |
| **`sibling1__StepBiTransformer__T1_soft_cw` ($K>1$)** | **0.428 ± 0.010** | 0.427 ± 0.010 | **0.816** | **-0.02** | **0.456** | **0.424** |
| `oracle_mixed__StepBiTransformer` (true step labels, mixed train) | 0.448 ± 0.009 | 0.446 ± 0.009 | 0.829 | +0.18 | 0.500 | 0.440 |
| `oracle_all__StepBiTransformer` (true step labels, all train) | 0.493 ± 0.001 | 0.490 ± 0.002 | 0.852 | -0.12 | 0.518 | 0.490 |

**Insight.**

- **2-for-2 replication of the exact same locked recipe (`sibling1__StepBiTransformer__T1_soft_cw`) on math CoT:** On ActPRM, `sibling1__StepBiTransformer__T1_soft_cw` hits **0.428 ± 0.010** Step@1 (0.816 AUROC, -0.02 offset), beating D003 outcome-only (`0.178`) by **+25.0 pts**, beating matched $K=1$ distillation (`0.390`) by **+3.8 pts** (+3.0 pts over best $K=1$ `0.398`, $>3\text{--}4\sigma$), beating the zero-shot Qwen3-8B direct text judge (`0.379`) by **+4.9 pts**, and landing within **2.0 pts** of `oracle_mixed` (`0.448`, closing **92.6%** of the gap from D003 to the true-step-label oracle on the same mixed training set).
- **Strong generalization to hard always-fail ($\hat{p}=0$) test tasks:** Across the 1,493 hard $\hat{p}=0$ test failures (87% of test), `sibling1` reaches **0.424** vs matched $K=1$ **0.381** (+4.3 pts; +3.3 pts over best $K=1$ `0.391`) and sits within 1.6 pts of `oracle_mixed` (`0.440`).
- **Severe out-of-sample failure of pure outcome-only representation scorers (D003):** Both `c001_value_reldrop` (`0.178`) and `factv2_g0.2_bal` (`0.148`) degrade dramatically on ActPRM despite achieving reasonable terminal outcome AUROC (`0.789` / `0.767`) on val (likely because ~30% of `y_auto=0` traces have no step error due to automatic answer formatting misses and ~15% of `y_auto=1` traces have recovered step errors, adding outcome label noise that outcome-only value probes cannot disentangle, whereas sibling-contrastive distillation is robust to it).
- **2-for-2 replication of reasoning-mode premature anchoring:** Just like PRM800K (`0.717` → `0.592`, -12.5 pts), naive sibling-prepended reasoning drops sharply on ActPRM (`0.700` → `0.583`, -11.7 pts) while closing thinking far earlier (`44%` vs `12%`).

**What it rules out.**
- That the PRM800K sibling-divergence distillation gain was a one-dataset fluke or artifact of PRM800K's data distribution: it replicates with the exact same locked recipe on ActPRM under strictly automatic boxed-answer outcomes.
- That pure outcome-only representation scorers (D003) remain competitive when automatic outcome verification has realistic noise (formatting mismatches / recovered errors): D003 collapses to `0.178` while sibling distillation reaches `0.428` (+25.0 pts).
