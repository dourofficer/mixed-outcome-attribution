# actprm_prep

Prepares strictly task-disjoint $K=2$ ActPRM splits (`train_mc` 12k, `val` 3k, `test` 2k tasks) with strictly automatic boxed-answer outcomes (`outcome_y`, zero step labels used) and extracts frozen causal Qwen3-8B Layer-27 prompt + step embeddings (`actprm_L27.npz`) matching the exact `EmbeddingDataset` schema of C001/C002.
