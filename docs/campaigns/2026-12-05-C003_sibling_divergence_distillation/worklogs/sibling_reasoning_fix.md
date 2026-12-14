# Worklog: `sibling_reasoning_fix`

## 2026-12-06, run 1

```
Run:      Test three anti-anchoring prompt fixes (fix1_unnumbered_after, fix2_sibling_laststep, token-budget-matched fix3_two_stage_check at 1280+768=2048 tokens) on the exact same 120-trace stratified validation reasoning subsets of PRM800K (comparator_audit) and ActPRM (actprm_comparator), plus direct-mode checks on all mixed validation failures (567 PRM800K, 341 ActPRM)
Command:  srun -p PA10080q --gres=gpu:2 -c 8 --mem=64G -J c003_sibr_fix bash -c "SMOKE=1 bash scripts/experiments/c003_sibling_divergence_distillation/sibling_reasoning_fix/script.sh && bash scripts/experiments/c003_sibling_divergence_distillation/sibling_reasoning_fix/script.sh"
Needs:    2 A100-80G (1h 52m total including smoke)
Writes:   assets/experiments/c003_sibling_divergence_distillation/sibling_reasoning_fix/
Smoke:    passed (4 traces per dataset, 64 thinking tokens, all direct + reasoning modes scored cleanly)
Resume:   yes, per-trace jsonl append
Decides:  whether the -12 pt sibling-reasoning drop in v1 was caused by premature anchoring / dual step numbering, and whether fixing it enables K>1 reasoning to beat K=1 single_reasoning on self-contained math CoT
```

**Setup:** `setup/model/qwen3_8b_sibling_comparator_v2.yaml` (zero step labels, zero gold-answer text). All reasoning modes match `ref_single_reasoning`'s 2,048-token thinking cap (`fix3_two_stage_check` splits the 2,048 budget as 1,280 independent Turn-1 + 768 sibling-conditioned Turn-2).

**Result (`assets/experiments/c003_sibling_divergence_distillation/sibling_reasoning_fix/sibling_reasoning_fix.json`).**

### PRM800K validation (`direct n=567`, `reasoning n=120`)

| Mode / Prompt | Step@1, all | Step@1, early | AUROC (1st) | Mean offset | Closed / Tok |
| --- | --: | --: | --: | --: | --: |
| `[direct]` `ref_single_direct` ($K=1$) | 0.376 | 0.387 | 0.757 | +0.02 | — |
| `[direct]` `ref_sibling1_direct_v1` (sibling before fail) | **0.439** | **0.441** | **0.796** | -0.33 | — |
| `[direct]` `fix1_unnumbered_after` (sibling prose after fail) | 0.358 | 0.374 | 0.756 | -0.40 | — |
| `[direct]` `fix2_sibling_laststep` (sibling last step after fail) | 0.310 | 0.325 | 0.712 | -0.90 | — |
| `[reasoning]` `ref_single_reasoning` ($K=1$, 2048 tok) | **0.717** | **0.746** | **0.892** | -0.24 | 25% / 1918 |
| `[reasoning]` `ref_sibling1_reasoning_v1` (buggy v1) | 0.592 | 0.614 | 0.871 | -0.28 | 53% / 1599 |
| `[reasoning]` `fix1_unnumbered_after` (2048 tok) | 0.675 | 0.702 | 0.882 | -0.24 | 42% / 1771 |
| `[reasoning]` `fix2_sibling_laststep` (2048 tok) | 0.683 | 0.719 | 0.874 | -0.47 | 31% / 1826 |
| `[reasoning]` `fix3_stage1_1280` (Turn 1 independent, 1280 tok) | 0.692 | 0.719 | 0.879 | -0.28 | 10% / 1251 |
| `[reasoning]` `fix3_two_stage_check` (1280+768=2048 tok) | 0.692 | 0.719 | 0.885 | **-0.20** | 51% / 1849 |
| `[reasoning]` `blend_single_fix2_sibling_laststep` (2× compute) | 0.725 | 0.754 | 0.891 | -0.29 | — |

### ActPRM validation (`direct n=341`, `reasoning n=120`)

| Mode / Prompt | Step@1, all | Step@1, early | AUROC (1st) | Mean offset | Closed / Tok |
| --- | --: | --: | --: | --: | --: |
| `[direct]` `ref_single_direct` ($K=1$) | 0.413 | 0.411 | 0.768 | +0.30 | — |
| `[direct]` `ref_sibling1_direct_v1` (sibling before fail) | **0.449** | **0.452** | **0.779** | **+0.01** | — |
| `[direct]` `fix1_unnumbered_after` (sibling prose after fail) | 0.372 | 0.389 | 0.749 | -0.32 | — |
| `[direct]` `fix2_sibling_laststep` (sibling last step after fail) | 0.334 | 0.346 | 0.714 | -0.91 | — |
| `[reasoning]` `ref_single_reasoning` ($K=1$, 2048 tok) | 0.700 | **0.708** | 0.896 | +0.17 | 12% / 1966 |
| `[reasoning]` `ref_sibling1_reasoning_v1` (buggy v1) | 0.583 | 0.584 | 0.833 | -0.17 | 44% / 1702 |
| `[reasoning]` `fix1_unnumbered_after` (2048 tok) | 0.667 | 0.664 | 0.890 | **+0.00** | 26% / 1877 |
| `[reasoning]` `fix2_sibling_laststep` (2048 tok) | 0.675 | 0.681 | 0.880 | -0.22 | 16% / 1964 |
| `[reasoning]` `fix3_stage1_1280` (Turn 1 independent, 1280 tok) | 0.642 | 0.646 | 0.867 | +0.07 | 4% / 1271 |
| `[reasoning]` `fix3_two_stage_check` (1280+768=2048 tok) | **0.708** | 0.699 | **0.898** | +0.15 | 32% / 1933 |
| `[reasoning]` `blend_single_fix1_unnumbered_after` (2× compute) | 0.725 | 0.726 | 0.909 | +0.03 | — |

**Insight.**

- **Premature-anchoring diagnosis confirmed 2-for-2:** Moving the passing sibling after the failed attempt as unnumbered prose (`fix1`) or keeping only its concluding paragraph (`fix2`) cuts early thinking closure sharply (`53% → 31–42%` PRM800K; `44% → 16–26%` ActPRM) and recovers **+8.3 to +9.2 pts** over buggy v1 on both benchmarks. The token-budget-matched two-stage verify-then-compare protocol (`fix3_two_stage_check`) recovers **+10.0 pts** on PRM800K (`0.592 → 0.692`) and **+12.5 pts** on ActPRM (`0.583 → 0.708`, lifting +6.6 pts over its own Turn-1 `0.642` and slightly surpassing `ref_single_reasoning` `0.700`).
- **Direct vs reasoning prompt-ordering inversion (causal attention mechanism):** In direct mode (0 thinking tokens), moving the passing sibling *after* the failed trace completely erases the +3.6 to +6.3 pt direct sibling gain (`0.439 → 0.358` PRM800K; `0.449 → 0.372` ActPRM) because a causal transformer can only cross-attend from failed-trace tokens back to the passing sibling when the sibling precedes the failed trace.
- **Ceiling of sibling conditioning on self-contained math reasoning:** Even after eliminating premature anchoring, budget-matched sibling reasoning (`0.692` PRM800K / `0.708` ActPRM) essentially ties single-trace `ref_single_reasoning` (`0.717` / `0.700`), because on self-contained math problems 2,048 thinking tokens already allow Qwen3-8B to re-derive the solution independently without needing a sibling.

**What it rules out.**
- That the -12 pt sibling-reasoning regression in v1 was unavoidable: anti-anchoring prompting recovers 8–12.5 pts across both benchmarks.
- That sibling-conditioned reasoning can beat $K=1$ `single_reasoning` by a large margin on *self-contained* math CoT at equal thinking-token budget; large reasoning-mode gains from passing siblings require environments where thinking alone cannot reconstruct hidden counterfactual state (e.g., interactive tool-use / multi-agent failure attribution).
