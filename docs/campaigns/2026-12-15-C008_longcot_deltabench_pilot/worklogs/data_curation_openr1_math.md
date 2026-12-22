# Worklog: `data_curation_openr1_math`

## 2026-12-15 — Full curation of OpenR1-Math-220k Mixed 10k + DeltaBench v1 eval pack

```
Run:      Curate & deduplicate 10k Mixed OpenR1-Math-220k (5k pass/fail pairs) + 1k val + DeltaBench v1 eval JSONL
Command:  uv run python -m src.experiments.c008_longcot_deltabench_pilot.data_curation_openr1_math.download_openr1 --config all --local-dir data/openr1_math_220k_all && bash scripts/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math/script.sh
Needs:    0 GPUs (CPU), ~5 min (excl. download)
Writes:   assets/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math/{deltabench_v1_eval,openr1_math_mixed_10k_train,openr1_math_mixed_1k_val}.jsonl
Smoke:    passed, 24 DeltaBench + 16 pairs, 0.2 min, CPU
Resume:   yes, per-stage markers (.deltabench.done, .openr1.done)
Decides:  None (data preparation + exact OpenR1-Math \n\n paragraph-count & contamination audit)
```

### What was run
- Downloaded `19/20` parquet shards of `open-r1/OpenR1-Math-220k` (`all` config, 3.8 GB, ~214k problems; the `default` 93.7k split only yielded `3,375` clean mixed pairs after strict grader hygiene + 8k token cap, so `setup/dataset/openr1_math_mixed_10k_v1.yaml` was updated to `source_config: all` before any run cited it).
- Ran `bash scripts/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math/script.sh` (CPU, 4m 16s, `rc=0`, `.done` marker written).

### Verified results
- Artifact paths: `assets/experiments/c008_longcot_deltabench_pilot/data_curation_openr1_math/{deltabench_v1_eval.jsonl,openr1_math_mixed_10k_train.jsonl,openr1_math_mixed_1k_val.jsonl,curation_summary.json,summary.md}`.
- **DeltaBench v1 eval pack (`deltabench_v1_eval.jsonl`):** `1,236` rows (`1,173` with $\ge 1$ error section; `1,108` with clean in-range `error_step`; `0` truncated at `eval_max_seq_len=16384`). Exact `Qwen3.5-9B` tokens: p50=`5,097`, p90=`7,870`, p95=`8,522`, max=`11,920`. Sections: p50=`15`, mean=`16.4`. Paragraphs (`\n\n`): p50=`98`, mean=`146.1`.
- **OpenR1-Math-220k Mixed splits:** `10,000` train traces (`5,000` pass + `5,000` fail; `4,993` unique `uuid`s → `312` exact 16-pair steps) and `1,000` val traces (`500` pass + `500` fail; `0` task overlap with train).
- **Length & step balance (zero length-shortcut confounder):** Train `y=1` has p50=`71` steps (mean `81.4`) and p50=`3,878` tokens (mean `4,090`); Train `y=0` has p50=`69` steps (mean `80.8`) and p50=`3,805` tokens (mean `4,056`).
- **Filtering & deduplication (`141,015` rows scanned):** Dropped `25,402` false-negative `llama_disagree` generations, `4,782` length-truncated generations, `7,561` over-8,192-token generations, `587` duplicate problems, and `120` DeltaBench-contaminated problems (`6` exact + `114` 13-gram matches). Source composition of the 5,500 kept pairs: `cn_k12` (2,526), `olympiads` (2,277), `cn_contest` (406), `aops_forum` (216), `inequalities` (27), `number_theory` (24), `amc_aime` (16), `olympiads_ref` (8).

### Insight & what it rules out
- Rules out using raw `correctness_math_verify == False` from `OpenR1-Math-220k` without the `llama != True` filter: `25,402` generations had `math_verify=False` while `llama=True`, which would have severely poisoned `y=0` labels (mirroring C005 Gate 2's grader-noise collapse).
- Rules out length-shortcut confounding in our curated 10k split: `y=1` and `y=0` traces have virtually identical token lengths (`4,090` vs `4,056` mean) and `\n\n` paragraph counts (`81.4` vs `80.8` mean).
- Confirms `eval_max_seq_len=16384` covers 100% of DeltaBench v1 (`max=11,920` tokens, zero truncation) and that OpenR1-Math's `\n\n` paragraph granularity (`p50=70`) closely mirrors DeltaBench (`p50=98`).

### Meaning for C008
Unblocks `openr1_math_softmin_mil` (Experiment 3) and `deltabench_baselines` (Experiment 2) on clean, zero-leakage Long-CoT data.
