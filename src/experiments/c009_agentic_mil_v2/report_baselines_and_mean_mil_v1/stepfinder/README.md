# StepFinder Baseline (`c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/stepfinder`)

Faithful reproduction of **StepFinder** (Zhu et al., KDD 2026) using frozen `Qwen3-Embedding-0.6B` (`/export/home3/thanhdo/hub/Qwen/Qwen3-Embedding-0.6B`) last-token pooling (`content_dim=128`, `agent_dim=32`), 2-layer BiLSTM (`hidden_dim=64`/dir, `dropout=0.5`), 2-head Agent-Aware Step Interaction (`head_dim=32`), and Step-Level Error Scoring with multi-scale differencing (`scales=[1,2]`) and linear position bias, evaluated across 3 seeds (`{6, 20, 42}`) on exact `WW-HC` (`n=58`) and `TE-M1` (`n=90`: GAIA `n=74` + AB `n=16`) under both `L0_raw` and `L4_keep_te` (`src/utils/magentic_align.py`).

## Modules

- `model.py`: verbatim StepFinder architecture (`TemporalFeatureExtraction`, `AgentAwareStepInteraction`, `StepLevelErrorScoring`, `StepFinder`, `compute_loss`) and right-padded sequence collator (`SequenceDataset`, `sequence_collate_fn`).
- `datasets.py`: zero-leakage step-labeled training loaders (`wwpro_m1_clean`, `recast_clean`, `tracertraj_clean`, `wwpro_m1_plus_recast_clean`, `pooled_clean`) with multi-tier eval overlap filtering (exact, `task_id`, 35-char prefix, substring, token Jaccard `>= 0.5`) and canonical `L0_raw` / `L4_keep_te` evaluation split loaders with exact `orig_maps` index mapping.
- `encode.py`: frozen `Qwen3-Embedding-0.6B` extractor (`fp16`, `max_length=8192`, left padding, last-token pooling, string memoization, disk `.pt` cache).
- `train_eval.py`: multi-seed training (ReCast Appendix F.3 `alg` preset + StepFinder Table 1 `hc` preset), task-grouped validation checkpoint selection, batch-size-1 scoring (exact Eq. 9 position bias), and Top-1/Top-3/Top-5/Within-1/MRR/AUROC aggregation into `results.json`.
- `tests/test_stepfinder.py`: fast CPU unit tests checking bit-for-bit model parity against `third_party/ReCast/src/baselines/stepfinder/model.py`, leak-filter correctness, `orig_maps` index preservation, and ranking metric invariants.

## How to Run

- Unit tests (on compute node, never head node): `uv run pytest src/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/stepfinder/tests/test_stepfinder.py`
- Smoke (1 GPU via `gpu-pool` on `node06`): `SMOKE=1 bash scripts/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/stepfinder/script.sh`
- Full 3-seed run (1 GPU via `gpu-pool` on `node06`): `bash scripts/experiments/c009_agentic_mil_v2/report_baselines_and_mean_mil_v1/stepfinder/script.sh`
