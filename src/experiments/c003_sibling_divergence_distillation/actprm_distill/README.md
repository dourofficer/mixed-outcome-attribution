# actprm_distill

Locked 10-seed ActPRM evaluation on frozen Qwen3-8B Layer-27 embeddings comparing: (1) D003 outcome-only representation baselines (`c001_value_reldrop`, `factv2_g0.2_bal`, and zero-step-label `gated_min_edge_excess`), (2) matched $K=1$ vs $K>1$ sibling distilled single-trace students (`StepMLP`, `StepBiTransformer`), and (3) true-step-label oracles (`oracle_mixed`, `oracle_all`), stratified across all test failures, early errors, mixed test tasks, and hard ($\hat{p}_i=0$) test tasks.
