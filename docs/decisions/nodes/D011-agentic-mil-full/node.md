---
id: D011
title: Can outcome-only MIL on clean self-generated trajectories outperform zero-step-label and prompting baselines, beat ASCon, and rival or surpass ReCast across full Who&When and TraceElephant on two model families?
parents: [D010]
status: open
campaign: docs/campaigns/2026-12-26-C010_agentic_mil_full
---

## Question

Following D010's Magentic-One baseline on `trajectories-v2` (`29.31%` WW-HC, `23.89%` TE-M1 under C005 warm-start and `~3.2k` clean ceiling, with `TE-M1` observation blindness, `obs_max_tokens=512` clipping, seed-2 collapse, and post-hoc `logit_drop` / `z_0=0` limitations diagnosed), this campaign tests whether outcome-only MIL trained strictly from binary pass/fail outcomes on clean self-generated system-matched trajectories (`trajectories-v3` M1 & Captain, zero step labels) under unified lossless `StandardizeV2` formatting can outperform all controlled zero-step-label and LLM-prompting baselines, beat `ASCon`, and rival or surpass step-supervised `ReCast` across full Who&When (`WW-HC` + `WW-AG`) and full TraceElephant (`TE-M1` + `TE-Cap`) consistently across two model families (`Qwen/Qwen3.5-9B` and `ibm-granite/granite-4.2-8b`), targeting Hit@1 `WW-HC ≥ 32%`, `WW-AG ≥ 45%`, `TE-M1 ≥ 27%`, `TE-Cap ≥ 35%`, and best Hit@3/Hit@5 across the board. Kill bar: None ([RESEARCHER], 2026-12-26).
