# C008 Data Curation Summary (`OpenR1-Math-220k` Mixed + `DeltaBench v1`)

- Mode: `FULL` | Source: `data/openr1_math_220k_all`
- DeltaBench eval pack: `1236` traces (`1173` w/ error section, `1108` w/ clean error_step, `0` truncated at eval_max_seq_len)
- DeltaBench lengths: sections p50=15, steps p50=98, tokens p50=5097 / p95=8522 / max=11920
- OpenR1-Math train: `5000` mixed pairs (`10000` traces) | val: `500` pairs (`1000` traces)
- OpenR1-Math train `y=1` steps: p50=71, p90=153, mean=81.4 | tokens p50=3878, p90=6913
- OpenR1-Math train `y=0` steps: p50=69, p90=153, mean=80.8 | tokens p50=3805, p90=6995
- Contamination drops: exact=6, ngram=114
- Grader hygiene drops: llama_disagree=25402, truncated=4782, over_max_tokens=7561
