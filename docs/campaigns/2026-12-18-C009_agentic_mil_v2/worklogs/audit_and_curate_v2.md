# Worklog: `audit_and_curate_v2`

## 2026-12-18 — Full quality & benchmark-alignment audit of `nguyenthanhdo/trajectories-v2` and 4 pure-agentic curations completed

```text
Run:      Full quality + benchmark-alignment audit of trajectories-v2 (11,092 rows) vs WW-HC / TE-M1 / MP-Bench, building canonical val_mixed.jsonl, 4 pure-agentic curations, and aligned OOD eval JSONLs
Command:  srun --jobid=1140497 --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:0 bash scripts/experiments/c009_agentic_mil_v2/audit_and_curate_v2/script.sh
Needs:    0 GPUs (compute-node CPU on node07), ~0.01 hours (actual: 57s)
Writes:   assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/{val_mixed.jsonl,curations/*.jsonl,eval/*.jsonl,manifest.json,audit_report.md,summary.md}
Smoke:    passed, 630 train + 8/split eval rows, 0.2 min (12s), 0 GPUs (node07); 6/6 unit tests passed
Resume:   yes (skips via .done marker)
Decides:  Data readiness, strict 0-leakage verification, and final quantitative alignment profile of cur1..cur4 before building & launching Exp 2 (curation_ablation)
```

### What was run

- Downloaded `nguyenthanhdo/trajectories-v2` (`sha: 66c8980274a894fbf3448e451a234c8161874afd`, `11,092` rows, `69 MB`) and ran `curate.py` on `node07` (`rc=0`, `57s`) against `data/attribution` (`Who&When HC`, `TraceElephant M1 GAIA & AB`, `MP-Bench M1 GAIA`), resolving `setup/dataset/agentic_trajectories_v2_curations_v1.yaml` and `setup/dataset/agentic_eval_benchmarks_v1.yaml`.
- Verified `.done` marker, `0` task-ID and normalized-question overlaps across all 4 OOD benchmarks, `0` train/val task overlaps across all 4 curations, and exact JSONL row counts on disk.

### Result

Artifacts: [audit_report.md](../../../../assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/audit_report.md), [manifest.json](../../../../assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/manifest.json), [val_mixed.jsonl](../../../../assets/experiments/c009_agentic_mil_v2/audit_and_curate_v2/val_mixed.jsonl), `curations/{cur1_strict_mixed,cur2_web_aligned_mixed,cur3_shortcut_free_mixed,cur4_expanded_web_balanced}.jsonl`, `eval/{who_and_when_hc,traceelephant_m1_gaia,traceelephant_m1_ab,mp_bench_m1_gaia}.jsonl`.

| Cohort | Traces (Pass/Fail) | Tasks (Mixed) | Pairs | Timeout Fail % | Med Steps (P / F) | Len-Only AUROC | Pair `P(F>P)` / `Med F/P` | Web-Hybrid % |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `val_mixed` | `356` (`168/188`) | `110` (`110`) | `263` | `55.9%` | `20.0 / 43.0` | `0.6733` | `55.9% / 1.075` | `86.0%` |
| `cur1_strict_mixed` | `1,955` (`933/1,022`) | `622` (`622`) | `1,415` | `48.2%` | `23.0 / 38.0` | `0.6239` | `52.4% / 1.048` | `85.9%` |
| `cur2_web_aligned_mixed` | `1,499` (`784/715`) | `549` (`549`) | `983` | `35.0%` | `24.0 / 28.0` | `0.5385` | `49.2% / 1.000` | `91.1%` |
| `cur3_shortcut_free_mixed` | `1,042` (`537/505`) | `369` (`369`) | `707` | `14.8%` | `20.0 / 20.0` | `0.5006` | `41.0% / 1.000` | `77.3%` |
| `cur4_expanded_web_balanced` | `3,201` (`1,635/1,566`) | `1,433` (`549`) | `983` | `22.2%` | `24.0 / 26.0` | `0.5189` | `49.2% / 1.000` | `95.9%` |
| `who_and_when_hc` *(OOD)* | `58` | `58` | — | — | `— / 31.5` | — | — | `100.0%` |
| `traceelephant_m1_gaia` *(OOD)* | `74` | `74` | — | — | `— / 24.5` | — | — | `100.0%` |
| `traceelephant_m1_ab` *(OOD)* | `16` | `16` | — | — | `— / 39.5` | — | — | `100.0%` |
| `mp_bench_m1_gaia` *(OOD)* | `100` (`88` maj≥2 / `100` union) | `100` | — | — | `— / 32.5` | — | — | `100.0%` |

### Insight & what it rules out

- **Quantitative diagnosis of the length/timeout shortcut:** Unfiltered `trajectories-v2` passes (`med 9` steps) vs. kept fails (`med 42` steps) have a `4.7×` length shortcut, and even `cur1_strict_mixed` retains a `0.6239` length-only AUROC due to `48.2%` timeout fails. Our 4 curations cleanly span the shortcut-vs-scale frontier: `cur2_web_aligned_mixed` (`0.5385`), `cur3_shortcut_free_mixed` (`0.5006` — exact chance), and `cur4_expanded_web_balanced` (`3,201` traces, `95.9%` web-hybrid, `0.5189` length-only AUROC).
- **Massive action-vs-tool-output token imbalance on `WebSurfer`:** `WebSurfer` accounts for `55%` of ground-truth mistakes on `WW-HC`, `57%` on `TE-GAIA`, `88%` on `TE-AB`, and `37%` on `MP-Bench`. Yet in `trajectories-v2` (`94%`), `WW-HC` (`98%`), and `MP-Bench` (`90%`), a `WebSurfer` turn is only `55–83` chars of agent action followed by `2,800–3,400` chars of webpage dump—meaning `last_token` pooling reads random webpage-footer tokens rather than the action. Deterministic action/status/tool-output spans are now annotated on every step across all 5 corpora.
- **Step-0 and agent-name schema alignment:** `trajectories-v2`, `WW-HC`, and `MP-Bench` have a leading `user`/`human` step 0 while `TraceElephant` starts directly at `Orchestrator`, and `trajectories-v2` uses `MagenticOneOrchestrator` while `TE-M1` / `WW-HC` use `Orchestrator`. Dropping leading `user`/`human` step 0 into `Task:` and canonicalizing `MagenticOneOrchestrator → Orchestrator` aligns all 5 corpora onto an identical step-0 schema (unit-tested in `src/utils/tests/test_agentic_v2.py`).
- **What it rules out:** Rules out any GAIA / AssistantBench contamination in `trajectories-v2` (`0/58`, `0/74`, `0/16`, `0/100` overlaps) and rules out training on unfiltered `all_clean` `trajectories-v2` without length/timeout balancing (which would hand the model a trivial `4.7×` step-count shortcut).

### What it means for C009

Exp 1 establishes a leakage-free, benchmark-aligned foundation and canonical held-out `val_mixed` split (`356` traces, `110` tasks, `263` pairs) for fair validation-guided config search. Ready to build, smoke, and launch Exp 2 (`curation_ablation`) comparing `cur1..cur4` in parallel on `4× H100` (`node07`).
