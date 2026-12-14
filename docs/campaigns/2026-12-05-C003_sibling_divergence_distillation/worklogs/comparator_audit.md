# Worklog: `comparator_audit`

## 2026-12-05, run 1

```
Run:      Gate 1b Qwen3-8B single-trace vs same-task sibling comparator audit on mixed-task validation failures (505 VersaPRM + 567 PRM800K direct; 120 + 120 reasoning)
Command:  srun -p PA10080q --gres=gpu:2 -c 8 --mem=96G -J c003_cmp_audit bash scripts/experiments/c003_sibling_divergence_distillation/comparator_audit/script.sh
Needs:    2 A100-80G cards, ~1 hour (direct ~15 min for all 1,072 traces x up to 4 passes; reasoning ~44 min for 240 traces x 2 modes at 2,048-token budget)
Writes:   assets/experiments/c003_sibling_divergence_distillation/comparator_audit/ (<dataset>/*.jsonl, comparator_audit_val.json)
Smoke:    passed, 6 direct + 4 reasoning traces per dataset, 2.9 min, 1 A100 (plus 5/5 unit tests verifying KV-cached candidate_logprobs_kv equivalence)
Resume:   yes, skips completed trace ids per jsonl
Decides:  Gate 1 pass/fail (+5 pts Step@1 over matched single-trace control and above D003 0.287 / 0.332) and selects the Stage-2 teacher mode
```

**Ended** 2026-12-05 23:19 after 59 min 16 s on 2 A100-80G GPUs (`PA10080q`). All row counts verified (505 and 567 direct; 120 and 120 reasoning). `.run.done`, `.score.done`, and `.done` present.

**What was run.** Qwen3-8B (`setup/model/qwen3_8b_sibling_comparator_v1`) scoring every step $k\in\{1,\dots,T\}$ by exact KV-cached candidate log-probability, strictly without step labels or gold-answer text. Direct mode (`enable_thinking=False`) ran on all mixed-task labeled validation failures comparing `single_direct` (`(x, tau-)`) against `sibling1_direct` (top-1 closest passing sibling by Layer-27 cosine similarity) and `sibling_ens_*_direct` (up to 3 passing siblings). Reasoning mode (`enable_thinking=True`, 2,048-token budget, batch 16) ran on a deterministic stratified 120-trace subset per dataset comparing `single_reasoning` against `sibling1_reasoning`.

**Result** (`assets/experiments/c003_sibling_divergence_distillation/comparator_audit/comparator_audit_val.json`).

| Dataset | Mode | n | Step@1, all | Step@1, early | Step@1±1, all | AUROC (1st) | Mean offset | Closed / Tok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VersaPRM | `single_direct` ($K=1$) | 505 | 0.224 | 0.308 | 0.448 | 0.469 | -2.86 | — |
| VersaPRM | `sibling1_direct` ($K>1$) | 505 | 0.232 | 0.316 | 0.463 | 0.495 | -2.70 | — |
| VersaPRM | `sibling_ens_prob_direct` | 505 | 0.226 | 0.311 | 0.481 | 0.494 | -2.81 | — |
| VersaPRM | `single_reasoning` ($K=1$) | 120 | 0.317 | 0.410 | 0.500 | 0.542 | -2.63 | 43% / 1724 |
| VersaPRM | `sibling1_reasoning` ($K>1$) | 120 | 0.308 | 0.410 | 0.508 | 0.546 | -2.82 | 56% / 1464 |
| PRM800K | `single_direct` ($K=1$) | 567 | 0.376 | 0.387 | 0.582 | 0.757 | +0.02 | — |
| PRM800K | `sibling1_direct` ($K>1$) | 567 | **0.439** | **0.441** | **0.654** | **0.796** | -0.33 | — |
| PRM800K | `sibling_ens_logprob_direct` | 567 | 0.437 | 0.439 | 0.654 | 0.796 | -0.31 | — |
| PRM800K | `single_reasoning` ($K=1$) | 120 | **0.717** | **0.746** | **0.825** | **0.892** | -0.24 | 25% / 1918 |
| PRM800K | `sibling1_reasoning` ($K>1$) | 120 | 0.592 | 0.614 | 0.783 | 0.871 | -0.28 | 53% / 1599 |

**Insight.**

- **Gate 1 passes in direct mode on PRM800K:** showing a single same-task passing sibling (`sibling1_direct`, zero gold-answer text, zero thinking) boosts PRM800K Step@1 from `0.376` to `0.439` (**+6.3 pts**), Step@1±1 from `0.582` to `0.654` (+7.2 pts), and AUROC from `0.757` to `0.796` (+3.9 pts)—clearing the +5 pt Gate 1 bar and sitting +10.7 pts above D003 (`0.332`). One sibling matches a 3-sibling ensemble (`0.439` vs `0.437`), so Gate 2a only needs `max_siblings=1`.
- **Direct mode on VersaPRM shows only a small gain:** +0.8 pts Step@1 (`0.224` → `0.232` all; `0.308` → `0.316` early), +1.5 to +3.3 pts Step@1±1, and +2.6 pts AUROC (`0.469` → `0.495`).
- **Crucial negative surprise in reasoning mode:** when Qwen3-8B is allowed to think (`enable_thinking=True`), adding the passing sibling **hurts** PRM800K sharply (`0.717` → `0.592`, **-12.5 pts**!) and is flat on VersaPRM (`0.317` → `0.308` all, `0.410` → `0.410` early). Notice `sibling1_reasoning` closes thinking much earlier (53% vs 25% on PRM800K, 56% vs 43% on VersaPRM; ~300 fewer tokens), indicating premature anchoring/shortcutting against the reference solution (and/or distraction from differing proof strategies and dual `Step k` numbering), whereas `single_reasoning` independently checks every algebraic derivation. Conversely, in direct mode—where the model cannot independently re-derive the math in one forward pass—the passing sibling provides genuine reference signal (+6.3 pts on PRM800K).

**What it rules out.**
- Multi-sibling ensembling (up to 3 siblings) in direct mode adding gains over the single closest passing sibling (`0.437` vs `0.439` on PRM800K; `0.226` vs `0.232` on VersaPRM).
- Naively prepending a full numbered passing sibling into thinking-mode prompts (`sibling1_reasoning`) improving over `single_reasoning` on math CoT (it regresses by 12.5 pts on PRM800K and is flat on VersaPRM).

**For the campaign's question.** Gate 1 passes strictly via `sibling1_direct` on PRM800K (+6.3 pts over `single_direct`, reaching `0.439`). Proceed to Gate 2 (`train_pseudolabels` + `distill_student`) in **direct mode (`max_siblings=1`)** on both datasets to test whether `sibling1_direct` distillation beats both `single_direct` ($K=1$) distillation and D003 outcome-only scorers (`0.287` / `0.332`) on locked ten-seed test.
