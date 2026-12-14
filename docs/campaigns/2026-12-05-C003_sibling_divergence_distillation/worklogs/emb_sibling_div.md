# Worklog: `emb_sibling_div`

## 2026-12-05, run 1

```
Run:      Gate 1a zero-LLM embedding sibling divergence on mixed-task validation failures of VersaPRM (505) and PRM800K (567)
Command:  bash scripts/experiments/c003_sibling_divergence_distillation/emb_sibling_div/script.sh
Needs:    0 GPU (CPU), ~2 min
Writes:   assets/experiments/c003_sibling_divergence_distillation/emb_sibling_div/emb_sibling_div_val.json
Smoke:    passed, 40 mixed failures per dataset, <1 min, CPU (plus 3/3 unit tests passed)
Resume:   yes, skips completed eval stage
Decides:  whether pure embedding cosine divergence suffices as Stage-1 pseudo-labeler on math CoT
```

**What was run.** On cached Layer-27 Qwen3-8B step embeddings standardized strictly on `train_mc`, each mixed-task labeled validation failure was scored against same-task passing siblings (`state_pool`, `state_closest`, `state_pos`, `delta_pool`, `delta_closest`) and against a global 4,000-step passing bank from `train_mc` (`global_pass`), under three readouts (`neg_sim`, `drop`, `changepoint`).

**Result** (`assets/experiments/c003_sibling_divergence_distillation/emb_sibling_div/emb_sibling_div_val.json`).

| Dataset | Method | Step@1, all | Step@1, early | AUROC (1st) | Mean offset |
| --- | --- | --- | --- | --- | --- |
| VersaPRM (505) | `state_closest__neg_sim` (best same-task) | 0.194 | 0.248 | 0.527 | -0.41 |
| VersaPRM (505) | `state_closest__changepoint` | 0.162 | 0.211 | 0.470 | -2.12 |
| VersaPRM (505) | `global_pass__neg_sim` (best global control) | 0.156 | 0.225 | 0.437 | -1.68 |
| PRM800K (567) | `delta_closest__changepoint` (best same-task) | 0.146 | 0.154 | 0.570 | -1.95 |
| PRM800K (567) | `state_pool__changepoint` | 0.138 | 0.141 | 0.569 | -1.02 |
| PRM800K (567) | `global_pass__changepoint` (best global control) | 0.136 | 0.138 | 0.594 | -1.99 |

**Insight.** Same-task sibling cosine similarity beats the global passing bank on VersaPRM (+3.8 pts all, +2.3 pts early, +0.090 AUROC) and slightly on PRM800K (+1.0 pt all, +1.6 pts early), confirming that same-task contrast carries real signal over global OOD scoring. However, absolute Step@1 (0.194 / 0.146) is far below both D003 outcome-only scorers (0.287 / 0.332) and unusable as a distillation teacher on free-form math CoT, where valid sibling rollouts often diverge in proof strategy from Step 1 while subtle arithmetic/sign slips remain high-cosine-similarity in frozen Layer-27 representations.

**What it rules out.** Unsupervised cosine sibling divergence on frozen Layer-27 embeddings (across state/transition similarity and neg_sim/drop/changepoint readouts) as a viable Stage-1 pseudo-labeler for free-form math CoT.

**For the campaign's question.** Gate 1a is closed negative; Gate 1 now hinges on Gate 1b (`comparator_audit`: Qwen3-8B reading both traces as text to handle strategy differences).
