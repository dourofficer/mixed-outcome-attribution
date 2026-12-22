---
id: D010
title: Can outcome-only MIL on Qwen3.5-9B LoRA trained on trajectories-v2 reach 40% Top-1 on Who&When HC and TraceElephant M1 via benchmark-aligned curation, action-aware step pooling, symmetric MIL/ABMIL, and mixed-task pair objectives?
parents: [D006, D007, D008, D009]
status: open
campaign: docs/campaigns/2026-12-18-C009_agentic_mil_v2
---

## Question

Following D006's winning Length-Invariant Soft-Min MIL formulation on `Qwen3.5-9B` LoRA, D007's small C006 agentic pilot on `trajectories-v1.2` (`10.3%` Top-1 on `Who&When HC`, `18.9%` zero-shot on `TraceElephant M1`, `35.2%/62.0%` on `MP-Bench`, with late-step cascade drift and TraceElephant step-0 mismatch diagnosed), D008's symmetry and readout rulings, and D009's long-context optimization and data-hygiene lessons, this campaign tests whether pure-agentic outcome-only MIL trained on `nguyenthanhdo/trajectories-v2` (no math-anchored curation) can reach `≥40%` Top-1 on `Who&When Hand-Crafted` and `≥40%` Top-1 on `TraceElephant Magentic-One` (plus strong `MP-Bench M1 GAIA` performance) through a structured held-out-validation-guided search over (1) quality- and benchmark-aligned data curation, (2) step embedding extraction and token pooling (last vs. mean vs. action-selective / tool-output-de-emphasized vs. learned token attention), (3) symmetric MIL aggregators (full Soft-Min, Symmetric Bottom-$k$ Soft-Min / Mean, and Gated ABMIL), and (4) intuitive mixed-task pair exploitation (e.g., same-task pairwise Bradley-Terry sibling loss and prefix/divergence-aware weighting). Kill bar: None (confirmed by [RESEARCHER] on 2026-12-18).
