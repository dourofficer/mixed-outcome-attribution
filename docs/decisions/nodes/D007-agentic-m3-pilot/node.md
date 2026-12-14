---
id: D007
title: M3 length-invariant soft-min MIL on multi-agent trajectories (trajectories-v1.2 non-GAIA -> OOD Who&When, TraceElephant, MP-Bench)
parents: [D006]
status: open
campaign: docs/campaigns/2026-12-13-C006_agentic_m3_pilot
---

## Question

Can `M3` (Length-Invariant Soft-Min MIL, $\kappa=1$, single class-balanced binary outcome BCE on `Qwen3.5-9B` bf16 LoRA + `StepValueHead`) transfer from math CoT (`D006`) to multi-agent trajectories when trained strictly on non-GAIA outcome-labeled Magentic-One rollouts (`trajectories-v1.2`, Option A: `90%` web/coding with capped timeout fails + `10%` math keeping all `97` math fails), and localize failure steps zero-shot OOD on `Who&When Hand-Crafted`, `TraceElephant Magentic-One` (`GAIA` + `AssistantBench`), and `MP-Bench MagenticOne_GAIA` (`Top-1 / Top-3 / Top-5`)?

## Ruling

Open. Waiting on `prep_agentic_data` and 2-epoch `m3_agentic_lora` run on `2× NA100q`.

## Rules out

Pending C006 results.

## Left open

Pending C006 results; specifically diagnosing readout behavior (`prob_drop` vs `first_error_post` vs `neg_logit`), step-granularity mismatch, timeout shortcutting, error recovery, and visual blindspots.
