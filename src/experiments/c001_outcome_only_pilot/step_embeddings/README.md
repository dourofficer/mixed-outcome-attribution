# step_embeddings

**Campaign:** `docs/campaigns/2026-12-03-C001_outcome_only_pilot/` (node D001)

## What it does

Passes every trace of the two split files once through the frozen encoder and stores, per layer, one embedding for the prompt and one per step.

## Setup

Named in `scripts/experiments/c001_outcome_only_pilot/step_embeddings/config.yaml`:

- dataset `versaprm_rollouts_1000x8_v1`: 1,000 training tasks × 8 rollouts, 250 validation and 250 test tasks
- dataset `prm800k_auto_outcome_1500x8_v1`: 1,500 training tasks with up to 8 solutions and automatic outcomes; human first-error labels on the test split
- model `qwen3_8b_frozen_v1`: frozen Qwen3-8B, bf16, FlashAttention-2; layers 18 and 27

## Stages

1. **versaprm** (GPU): layers 18 and 27, batches of up to 16 traces sorted by length, after a parity check of batched against single-trace embeddings.
2. **prm800k** (GPU): layer 27, one trace per batch, because padding moved the embeddings of short LaTeX steps.

One process on the first visible card. Run it inside a Slurm allocation with one GPU.

```bash
SMOKE=1 bash scripts/experiments/c001_outcome_only_pilot/step_embeddings/script.sh   # rehearsal into smoke/
bash scripts/experiments/c001_outcome_only_pilot/step_embeddings/script.sh           # real run
```

Outputs go to `assets/experiments/c001_outcome_only_pilot/step_embeddings/`: one `.npz` per dataset and layer, holding the embeddings and each trace's split, task, outcome and step labels. Results and their meaning are in the campaign worklog `worklogs/step_embeddings.md`.

The result files in the output folder are those of the pilot run of 2026-12-03 and carry `.done` markers, so the script skips them. A real rerun means removing the markers, which needs [RESEARCHER]'s word.

## Tests

None of its own: the token-to-step assignment and pooling are exercised by the smoke run's parity check (batched against single-trace, cosine above 0.9995), and the smoke output was compared bitwise with the pilot's.
