# Experiment 1: `data_curation_openr1_math`

Curates the standardized DeltaBench v1 evaluation pack (`deltabench_v1_eval.jsonl`) and a clean, deduplicated 10,000-trace Mixed training split (`5,000` pass/fail pairs) plus 1,000-trace Mixed validation split (`500` pairs) from `open-r1/OpenR1-Math-220k` (`default` config).

## Key Safeguards
- **Grader hygiene:** Rejects false-negative `y=0` candidates where `correctness_math_verify == False` but `correctness_llama == True`, and rejects length-truncated rollouts (`finish_reasons == 'length'` or `is_reasoning_complete == False`).
- **Zero-leakage deduplication:** Removes any OpenR1-Math problem matching any of DeltaBench's 1,217 unique questions by exact normalized hash or 13-word n-gram overlap.
- **DeltaBench hygiene:** Uses `sections` (non-truncated) and `reason_error_section_numbers` (immune to column shifts), storing flat `\n\n` paragraphs plus `section_step_ranges` for single-pass step & section scoring.

## How to Run
```bash
SMOKE=1 bash scripts/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math/script.sh
bash scripts/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math/script.sh
```
