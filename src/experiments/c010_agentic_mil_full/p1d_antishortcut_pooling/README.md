# Pillar 1D: Anti-Shortcut Single-Trace MIL Pooling (`p1d_antishortcut_pooling`)

## Motivation (from Pillar 1C Wave 1 Per-Trace Forensics)

Per-trace forensics on Pillar 1C Wave 1 (`{m1,cap}_warm_softmin_{k05,k10}`) uncovered a single unified failure mode across all four benchmarks—the **Final-Answer Synthesis Gradient Monopoly**—rather than temperature mismatch (`κ = 0.5` and `κ = 1.0` both converged to the same late-step attractor):

- **Magentic-One (`WW-HC`, `TE-M1`):** Ground-truth root causes sit near `median relpos = 0.34–0.43`, yet full-trace Soft-Min concentrates gradient on the closing `Orchestrator` final-answer synthesis turn (`fail_min_relpos = 0.85–0.92`, `interior_minus_last_z = +4.85 to +5.18`), leaving early interior root-cause steps starved of gradient.
- **CaptainAgent (`WW-AG`, `TE-Cap`):** In `ww_ag_view_merged` (`step[T-1]`) and `te_cap_view` (`step[T-3..T-1]`), the closing inner-groupchat answer summary is an `Expert_only` prose turn. Depressing that closing summary to `-5..-8` creates a global `-4.6` logit bias against `Expert_only` (`mean_z = -2.67 to -3.31` vs `Expert+CT +1.90`), hijacking `77/85` (`90.6%`) of `TE-Cap` and `95/126` (`75.4%`) of `WW-AG` predictions while leaving interior `Expert+CT` errors flat.

## Objectives Tested (Zero Sibling Contrast, Exact Same Frozen `StandardizeV2.1` Data as P1C)

Both arms reuse `assets/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/prepared/` read-only (`M1 = 3,200` for `3` epochs, `Captain = 2,800` for `4` epochs so both systems synchronize around `~4.8–5.1h` on `node06` without Captain undertraining), C005 math warm-start, `lr_lora = 2e-5`, `lr_head = 1e-4`, and an adaptive tail trim `m(T) = min(3, max(1, floor(0.25 * T)))` for `T >= 4` (`m = 0` for `T <= 3`), leaving `z_int = z[:T - m]` covering `>= 75%` of every trace:

- **`dual_notail_sm05` (`{m1,cap}_warm_dual_notail_sm05`):** Dual-window loss `0.65 * BCE(SoftMin_0.5(z_int), y) + 0.35 * BCE(SoftMin_0.5(z_full), y)` that blocks the closing synthesis block from monopolizing Soft-Min gradient while keeping tail steps calibrated via the `0.35` full-trace branch.
- **`dual_notail_cvar35` (`{m1,cap}_warm_dual_notail_cvar35`):** Replaces the interior branch with a `50/50` blend of `SoftMin_0.5(z_int)` and `BotKFrac_35(z_int)` bounded to `k in [2, 4]` (`min_k = 2, max_k = 4`), capping single-step weight inside `z_int` without diluting long M1 traces (`k=2` on 5-step `WW-AG`, `k=3` on 7-step traces, `k=4` on `>=12`-step `TE-Cap`/M1 traces).

## Inputs and Outputs

- **Inputs:** Read-only `assets/experiments/c010_agentic_mil_full/p1c_warm_pooling_diag/prepared/`, frozen `StandardizeV2` eval splits (`agentic_eval_benchmarks_v2`), C005 warm-start checkpoint, and `scripts/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling/config.yaml`.
- **Outputs:** `assets/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling/{arms/<arm>/,results.json,summary.md}` with half-epoch checkpoints, per-trace `z_t` JSONLs at every `0.5` epoch, all-7-readout eval histories, and Captain `Expert+CT` vs `Expert_only` bias diagnostics.

## Commands

- **Unit tests (on `node21`):** `OMP_NUM_THREADS=1 UV_NO_SYNC=1 uv run pytest src/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling/tests/test_p1d.py -q`
- **Smoke (`1× H100` on `node06`):** `SMOKE=1 STAGE=all bash scripts/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling/script.sh`
- **Single full arm (`1× H100` on `node06`):** `ARM=m1_warm_dual_notail_sm05 bash scripts/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling/launch_wave1.sh`
- **Analyze (`node21`):** `STAGE=analyze bash scripts/experiments/c010_agentic_mil_full/p1d_antishortcut_pooling/script.sh`
