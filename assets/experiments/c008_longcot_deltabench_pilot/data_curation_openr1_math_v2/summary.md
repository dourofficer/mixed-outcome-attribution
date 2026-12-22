# C008 Data Curation v2 Summary (`OpenR1-Math-220k` 100% Certified-Gold Clean Think-Only 12k Long-CoT)

- Mode: `FULL` | Trace format: `think_only` (0 `<think>`/`</think>` tags, no post-`</think>` summary, `<= 12288` tok)
- Gold certification: `100%` of train & val problems have `any(correctness_math_verify == True)` on `OpenR1-Math-220k` (zero uncertified broken-gold pools)
- Train: `3200` traces (`1600` pairs: `{'mixed': 1271, 'disjoint': 329}`)
- Val: `800` traces (`400` pure Mixed OpenR1-Math pairs, zero task or 13-gram overlap with train)
- Train `y=1` tokens: p50=7054, p90=10922, mean=6961.3 | steps p50=116, mean=138.0
- Train `y=0` tokens: p50=7313, p90=11194, mean=7184.6 | steps p50=119, mean=138.2
- Anti-shortcut AUROCs (train, ideal = 0.500): tokens=0.4771, steps=0.4998, prompt_chars=0.4799, backtrack_cues=0.4699
- Backtracking cues median (train): `y=1`=39 vs `y=0`=43
- Source symmetry (`pos_sources == neg_sources`): exact match (`{'openr1:olympiads': 1038, 'openr1:cn_contest': 146, 'openr1:cn_k12': 229, 'openr1:aops_forum': 149, 'openr1:number_theory': 4, 'openr1:amc_aime': 18, 'openr1:inequalities': 11, 'openr1:olympiads_ref': 5}`)
- Pool yields available: OpenR1 mixed=1710, OpenR1 disj matched=378
- Contamination / dedup drops: `{'o1_mixed_dup_qh': 274, 'o1_mixed_deltabench_exact': 1, 'o1_mixed_deltabench_ngram': 9, 'o1_df_dup_qh': 21, 'o1_dp_dup_qh': 24088, 'o1_dp_deltabench_exact': 8, 'o1_dp_deltabench_ngram': 107, 'train_mixed_val_overlap': 39, 'o1_df_val_overlap': 14, 'o1_dp_val_overlap': 992}`
