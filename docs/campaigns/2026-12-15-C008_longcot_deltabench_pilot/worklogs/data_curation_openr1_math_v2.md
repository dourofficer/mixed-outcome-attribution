# Worklog: `data_curation_openr1_math_v2`

## 2026-12-16 — Ultra-clean 100% Certified-Gold `OpenR1-Math-220k` 12k Think-Only split curated & audited

```
Run:      Curate 100% Certified-Gold think-only OpenR1-Math-220k v2 split (<= 12,288 tok) for C008 Soft-Min MIL
Command:  srun --jobid=1140497 --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:0 bash scripts/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math_v2/script.sh
Needs:    0 GPUs, 4 CPUs on node07 (1140497), ~5 min
Writes:   assets/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math_v2/
Smoke:    passed, 10 train pairs / 4 val pairs, <10s, 0 GPUs (node07); 7/7 unit tests passed
Resume:   yes, skips finished run via .curate_v2.done and .done markers
Decides:  Data readiness for clean C008 Soft-Min MIL training (target <5% label noise, zero length/source/format shortcuts)
```

### What was run

- Replaced v1's raw `correctness_math_verify` split (`~60%+` false negatives in `y=0`) and discarded an intermediate `SYNTHETIC-1` disjoint draft after manual problem-by-problem solving showed `~75%` of uncertified single-rollout `SYNTHETIC-1` `score == 0.0` fails were actually correct DeepSeek-R1 solutions on corrupted/typo'd gold answers (Bayes' theorem effect when DeepSeek-R1 is `~95%` accurate).
- Built [curate.py](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/src/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math_v2/curate.py) citing new frozen setups [openr1_math_cert_12k_v2.yaml](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/setup/dataset/openr1_math_cert_12k_v2.yaml) and [qwen35_9b_lora_longcot_12k_v2.yaml](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/setup/model/qwen35_9b_lora_longcot_12k_v2.yaml), enforcing:
  1. **100% Gold Certification:** every problem has `any(correctness_math_verify == True)` across OpenR1's DeepSeek-R1 rollouts, certifying that `gold` is well-posed and derivable.
  2. **Think-only format matching DeltaBench v1:** extracts inner `<think>...</think>` paragraphs only (stripping `<think>`, `</think>`, and the post-`</think>` polished summary, eliminating train/eval shift and summary-tail MIL shortcuts) while requiring the single post-`</think>` `\boxed{}` to agree with the last inner `\boxed{}`.
  3. **Strict hygiene & anti-equivalence guards:** rejects multi-part prompts (`(1)/(2)`, `(a)/(b)`, `a)/b)`, `Ⅰ/Ⅱ`), MCQs/disguised MCQs, missing-image references, repetition collapse, SymPy power towers, OCR artifacts, and degree/radian/percent/rounding/dummy-variable/exponent-brace (`2^{n-1}`) equivalents.
  4. **Exact source & length matching on disjoint fill:** every certified-gold disjoint fail is matched 1-to-1 with a verified pass from the exact same `source` within `|Δtokens| <= 350` and `|Δsteps| <= 15`.
  5. **Zero leakage:** exact + 13-gram deduplication against all 1,236 DeltaBench v1 prompts AND between `val` and `train`, with guaranteed unique `task_id` and `pair_id` keys.
- Ran 7/7 unit tests, `SMOKE=1`, full 4-worker curation (`4m41s`, `rc=0`), and post-curation audit strictly on compute node `node07` (`1140497`, zero load on `ccdsAAI`).

### Result

- Outputs verified at [openr1_math_cert_12k_train.jsonl](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math_v2/openr1_math_cert_12k_train.jsonl) (`3,200` traces = `1,600` pairs: `1,271` pure Mixed [`79.4%`] + `329` exact-matched Certified-Gold Disjoint [`20.6%`]), [openr1_math_cert_12k_val.jsonl](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math_v2/openr1_math_cert_12k_val.jsonl) (`800` traces = `400` pure Mixed pairs), [curation_summary.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math_v2/curation_summary.json), and [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math_v2/summary.md).
- **Exact invariants:** `pos == gold` `1600/1600` train & `400/400` val; `neg == gold` `0/1600` train & `0/400` val; `0` `<think>`/`</think>` tags; `last_step_boxed` `0.999` vs `0.998` train (`0.998` vs `0.998` val); `125` DeltaBench exact/13-gram overlaps and `1,045` train↔val 13-gram overlaps removed; exact source symmetry (`pos_sources == neg_sources`).
- **Length, backtracking & anti-shortcut symmetry:** train `y=1` p50 `7,054` tok / `116` steps / `39` backtracking cues vs `y=0` p50 `7,313` tok / `119` steps / `43` backtracking cues; anti-shortcut AUROCs near chance (`tokens=0.477`, `steps=0.500`, `prompt_chars=0.480`, `backtrack_cues=0.470`, `avg_step_chars=0.472`, `last_step_chars=0.503`).
- **Manual 30-sample audit:** `10/10` (`100%`) val pairs and `18/20` (`90%`) train fails were unambiguous genuine mathematical errors (the only 2 borderline train cases were 2-variable polynomial constant renames `ax` vs `kx` and `c(x^2+3)` vs `a(x^2+3)`).

### Insight & what it rules out

- **Rules out using uncertified single-rollout `score == 0.0` pools (like `SYNTHETIC-1` `verifiable_math`) as `y=0` supervision for strong reasoning generators:** when the generator is ~95% accurate, single-rollout `score == 0.0` is dominated (~75%) by corrupted/typo'd gold answers rather than genuine reasoning errors.
- **Rules out raw OpenR1 post-`</think>` traces for DeltaBench training:** DeltaBench contains zero `<think>` tags and no post-`</think>` polished summary, whereas inner `<think>` traces match DeltaBench's format and length distribution (`p50 ~7.1k`, `max 12.2k` vs DeltaBench `p50 5.1k`, `max 11.9k`).

### What it means for C008

- Unblocks clean training of `openr1_math_softmin_mil_v2` on 1× H100 (`2` epochs = `200` optimizer steps over `1,600` certified-gold pairs) with an unconfounded pure-Mixed validation split for checkpoint selection.
