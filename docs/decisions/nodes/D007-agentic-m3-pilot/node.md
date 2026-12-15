---
id: D007
title: Math-trained Soft-Min MIL transfers zero-shot to multi-agent failure attribution (TE-M1 0.189 Top-1, 3.8x chance; MP-Bench maj>=2 0.352); pure trajectories-v1.2 fine-tuning adds signal but drifts late
parents: [D006]
status: worked
campaign: docs/campaigns/2026-12-13-C006_agentic_m3_pilot
---

## Question

Can `M3` (Length-Invariant Soft-Min MIL, $\kappa=1$, single class-balanced binary outcome BCE on `Qwen3.5-9B` bf16 LoRA + `StepValueHead`) transfer from math CoT (`D006`) to multi-agent trajectories when trained strictly on non-GAIA outcome-labeled Magentic-One rollouts (`trajectories-v1.2`, Option A: `90%` web/coding with capped timeout fails + `10%` math keeping all `97` math fails), and localize failure steps zero-shot OOD on `Who&When Hand-Crafted`, `TraceElephant Magentic-One` (`GAIA` + `AssistantBench`), and `MP-Bench MagenticOne_GAIA` (`Top-1 / Top-3 / Top-5`)?

## Ruling

Written at closing on 2026-12-15.

**Zero-shot cross-domain transfer from C005's clean math Soft-Min MIL (`D006`, `ep0`) works out of the box on multi-agent trajectories**, while pure outcome-only fine-tuning on `trajectories-v1.2` (`1,840` non-GAIA traces, `657` fails) adds domain-specific calibration and `Orchestrator` / `Who&When` / `MP-Bench union` signal but introduces late-step cascade drift that currently erodes `ep0`'s `-z_t` Top-1. Evaluated zero-shot with zero agentic training, C005 math `M3` (`-z_t`) reaches **`0.189 / 0.333 / 0.444`** Top-1/3/5 on pooled TraceElephant M1 (`n=90`, `3.8×` uniform chance `0.050 / 0.151 / 0.252`; `0.187 / 0.330 / 0.440` over `n=91`), **`0.352 / 0.545 / 0.693`** on MP-Bench `maj≥2` (`n=88`, `+15.4` pts Top-1 over chance `0.198`), and **`0.580 / 0.790 / 0.900`** on MP-Bench `union` (`n=100`, `+12.9` pts over chance `0.451`), while sitting near chance on `Who&When HC` (`0.052 / 0.121 / 0.207` vs. `0.046 / 0.138 / 0.217`). Warm-starting from C005 math `M3` with exact 50/50 mixed-sibling-paired domain-stratified batches (`m3_agentic_v2_balanced_warmstart`) resolved cold-start Run 1's optimization instability (`ep2` train BCE `0.368`, acc `0.840`), beat Run 1 cleanly across benchmarks, and improved `prob_drop` on Who&When (`0.052 → 0.103` at `ep1`) and `TE-GAIA` Top-3/5 (`0.257 / 0.405 → 0.311 / 0.473`), `TE-GAIA` `Orchestrator` Top-5 (`0.731`), and `MP-Bench union` (`0.620 / 0.820 / 0.930`), but shifted `-z_t` later by `+0.10–0.13` relative position across all splits, lowering `-z_t` Top-1 on `TE-M1` (`0.189 → 0.100`) and `MP-Bench maj≥2` (`0.352 → 0.261`).

Evidence: `assets/experiments/c006_agentic_m3_pilot/{prep_agentic_data,m3_agentic_lora,m3_agentic_v2_balanced_warmstart}`; worklogs in `docs/campaigns/2026-12-13-C006_agentic_m3_pilot/worklogs/`; Table 5 in `notes/reports/2026-12-10-discriminative-step-lora/mil_controlled_report.pdf` and Slide 8 in `mil_slides.pdf`.

## Rules out

- Cold-start `M3` on `1,840` text-only non-GAIA trajectories with noisy `K=4` task-grouped batches (`m3_agentic_lora`): leaves OOD step logits near zero (`z ≈ 0`), collapses `first_error_post` onto step 1, and overfits between `ep1` and `ep2` on Who&When and MP-Bench.
- Batch class imbalance and optimization instability alone as the sole cause of pure agentic fine-tuning trailing zero-shot `ep0` on `-z_t` Top-1: `m3_agentic_v2_balanced_warmstart` achieved smooth convergence (`raw_bce 1.059 → 0.368`, zero spikes, `ep2` monotonically improving over `ep1` on `-z_t`) yet still shifted `-z_t` predictions `+0.10–0.13` relative position later toward failure-cascade symptoms.
- Unaligned TraceElephant evaluation for `first_error_post` without a masked step-0 `user` prompt turn: TraceElephant's omission of step 0 leaves `z_first` negative (`-0.57` to `-1.21`) and pins `first_error_post` to `rel_pos = 0.00`.

## Left open

- Explaining why zero-shot math Soft-Min MIL prefers `-z_t` over `prob_drop` on multi-agent benchmarks (`TE-M1`, `MP-Bench`), the reverse of math CoT (`D006`).
- Mitigating late-step cascade drift during agentic fine-tuning: 0-GPU weight/score interpolation between `ep0` and `ep1`/`ep2`, co-training `trajectories-v1.2` with a 30–50% clean ActPRM math anchor, larger/cleaner agentic failure corpora, and step-0 user-turn alignment on TraceElephant.
- Addressing text-only visual blindspots on screenshot-driven `WebSurfer` turns and step-granularity shift on `Who&When HC` (`Orchestrator (thought)` ledgers).
