# `p1_data_and_coldstart` (C010 Pillar 1)

Controlled Pillar 1 diagnostic experiment on `Qwen3.5-9B` (`StandardizeV2`, `16k` train / `48k` eval, `obs_max_tokens=1536`, `Bottom-k Mean MIL k=3`, `lambda_prefix=0`) settling four foundational data and initialization questions before `p234_method_design`:

1. **Cold-start vs. C005 math warm-start:** Can pure cold-start match or beat C005 math Soft-Min MIL initialization on both Magentic-One and CaptainAgent?
2. **Strict-Mixed vs. Strict-Disjoint (`N=2,400`):** At matched balanced size (`1,200` pass + `1,200` fail) and shortcut-free source/length/timeout parity, do same-task pass/fail pairs (`100%` mixed) beat zero-task-overlap trajectories (`0%` overlap) even under pure bag-level MIL (`lambda_prefix=0`)?
3. **Outcome-only validation correlation:** Across `6` arms × `10` half-epoch checkpoints (`60` checkpoints), which outcome-only validation metric on `val_mixed_clean` (`val_auroc`, `val_pair_acc`, `val_interior_auroc`) best correlates with downstream OOD failure attribution?
4. **Convergence horizon:** Across `5` full epochs (`0.5`-epoch evaluations), where do cold-start and warm-start peak and begin overfitting?

## Six Arms

- **Magentic-One (`WW-HC` + `TE-M1`):** `m1_cold_mixed`, `m1_warm_mixed`, `m1_cold_disjoint`
- **CaptainAgent (`WW-AG` 126/124 + `TE-Cap`, scheduled per-task 50/50 dual-view flipped each epoch):** `cap_cold_mixed`, `cap_warm_mixed`, `cap_cold_disjoint`

## Usage

- CPU subset curation + dual-view pre-rendering (run on `node21`, never `ccdsAAI`):
  `STAGE=prepare bash scripts/experiments/c010_agentic_mil_full/p1_data_and_coldstart/script.sh`
- Fast smoke check (1 GPU, ~2 min):
  `SMOKE=1 ARM=cap_cold_mixed bash scripts/experiments/c010_agentic_mil_full/p1_data_and_coldstart/script.sh`
- Single arm full run (1 GPU, ~8–9h H100 / ~11–12h A100-80GB):
  `STAGE=train ARM=cap_cold_mixed bash scripts/experiments/c010_agentic_mil_full/p1_data_and_coldstart/script.sh`
- Aggregation & Q1–Q4 correlation report:
  `STAGE=analyze bash scripts/experiments/c010_agentic_mil_full/p1_data_and_coldstart/script.sh`
