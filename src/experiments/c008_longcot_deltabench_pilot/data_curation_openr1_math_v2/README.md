# `data_curation_openr1_math_v2`

Curates an ultra-clean, zero-shortcut 10,000-trace DeepSeek-R1 Long-CoT Math training set (`5,000` balanced pairs) and 1,000-trace pure Mixed validation set (`500` OpenR1-Math pairs) for C008 after the v1 quality audit exposed `~60%+` false-negative grader noise in `openr1_math_mixed_10k_v1`.

## What changed from v1

- **Think-only alignment with DeltaBench:** Extracts only the inner `<think>...</think>` paragraphs (stripping `<think>`, `</think>`, and the post-`</think>` polished summary) while verifying that the final inner `\boxed{}` agrees with the single post-`</think>` `\boxed{}`.
- **Strict symbolic + numeric hygiene:** Rejects multi-part prompts (`(1)/(2)`, `(a)/(b)`, `a)/b)`, `Ⅰ/Ⅱ`), disguised MCQs, missing-image prompts, OCR-corrupted gold answers, rate-unit sign ambiguities, and degree/radian/percent/rounding/dummy-variable equivalents.
- **Exact source- and length-matched disjoint fill:** Uses all certified-gold OpenR1-Math mixed pairs (`500` reserved for pure Mixed val, remainder in train) plus certified-gold OpenR1-Math disjoint fails and `PrimeIntellect/SYNTHETIC-1` pure-numeric `verifiable_math` fails, each matched 1-to-1 with a verified pass from the exact same `(corpus, source)` within `|Δtokens| <= 250` and `|Δsteps| <= 12`.
- **Zero leakage:** Exact + 13-gram deduplication against all 1,236 DeltaBench v1 questions AND between `val` and `train`, with guaranteed unique `task_id` and `pair_id` keys.

## Running

```bash
SMOKE=1 bash scripts/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math_v2/script.sh
bash scripts/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math_v2/script.sh
```
