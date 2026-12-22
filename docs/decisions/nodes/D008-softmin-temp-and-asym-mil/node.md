---
id: D008
title: Full symmetric Soft-Min MIL (kappa=1.0, Mixed) with LoRA and local change-point readout beats temperature/Bottom-k/asymmetric MIL variants and single-layer frozen MLPs (even after an 81-run sweep up to 50.4M params)
parents: [D006]
status: worked
campaign: docs/campaigns/2026-12-15-C007_softmin_temp_and_asym_mil
---

## Question

Following D006's finding that single-loss Length-Invariant Soft-Min MIL ($\kappa=1$) dominates Mean ($\kappa\to 0$), Hard-Min ($\kappa\to\infty$), and ABMIL across both Disjoint and Mixed curation (while Mixed curation helps Soft-Min by `+2.1–3.3` pts but hurts Mean and Hard-Min), this campaign tests two open mechanistic questions on the exact same 10,000-trace clean ActPRM setup (`Qwen/Qwen3.5-9B` LoRA, logit-pooled binary outcome BCE, Mixed vs. Disjoint): (1) does Soft-Min MIL peak in a broad, stable basin across $\kappa \in \{0.25, 0.5, 1, 2, 4\}$ with Mixed consistently outperforming Disjoint, and (2) how do asymmetric relaxations of the strict "all steps normal" pass assumption—Trimmed-$y=1$ Soft-Min ($m \in \{1, 3\}, \kappa=1$) and Asymmetric Top-$k$ ($y=1$) / Bottom-$k$ ($y=0$) ($k \in \{3, 5\}$)—affect earliest-error localization, verifier F1, and passing-trace false-positive leakage $P(z_t < 0 \mid y=1)$? Kill bar: None (complete all 16 runs for full controlled tables).

## Ruling

Lock full symmetric Length-Invariant Soft-Min MIL ($\kappa=1.0$, Mixed) with end-to-end LoRA backbone adaptation and local onset readout (`prob_drop` / `first_error_post`) as the project's default outcome-only method (`0.557 / 0.518 / 0.686` ActPRM/PRM800K/ProcessBench Step@1, PB F1 `0.738`; Mixed beats Disjoint across the entire Soft-Min interior $\kappa \in [0.5, 4.0]$). Outcome-only Soft-Min MIL LoRA creates a sharper probability cliff at the first error ($\Delta p_{t^\star}=0.614$) than even a step-supervised oracle ($\Delta p_{t^\star}=0.438$), which all three parameter-free local onset readouts (`prob_drop` `0.686`, `first_error_post` `0.678`, `first_thresh_05` `0.682`) invert cleanly; never replace this recipe with label-asymmetric MIL, hard-rank Bottom-$k$ pooling, or single-layer frozen-activation MLPs.

## Rules out

- Label-asymmetric pooling ($g_+ \neq g_-$: Trimmed-$y=1$ Soft-Min $m \in \{1, 3\}$ and Asymmetric Top-$k$/Bot-$k$ $k \in \{3, 5\}$ across Mixed and Disjoint): 8/8 arms collapsed identically to constant step-0 prediction (`0.030 / 0.088 / 0.122`, `pos_min_z = -14.8` to `-22.8`) because $g_+(z) > g_-(z)$ admits a content-blind constant global minimum $z^* = [-M, +M, \dots, +M]$.
- Hard-rank symmetric Bottom-$k$ pooling (Bottom-$k$ Mean and Bottom-$k$ Soft-Min for $k \in \{2, 3, 5\}$) beating full Soft-Min: symmetry completely rescues Bottom-$k$ and Soft-Min weighting beats Mean at every $k$, but performance climbs monotonically as truncation relaxes (`PB: 0.273 [k=1] → 0.603 [k=2] → 0.619 [k=3] → 0.654 [k=5] → 0.686 [full T]`).
- Extreme Soft-Min temperatures ($\kappa \le 0.25$ or $\kappa \ge 4.0$) outperforming the $\kappa \in [0.5, 2.0]$ plateau peaking at $\kappa=1.0$.
- Replacing end-to-end LoRA with strictly single-layer frozen-activation probes (linear, Vanilla MLP, Pre-LN ResMLP, SwiGLU, up to `50.4M` params, across all depths `L04..L32`, LRs, regularizations, normalizations, single-layer features, at both early-stopped `best_val` and converged/overfit `last` up to 100 epochs): across 10 depths and an 81-run extensive `full_attn` sweep, even the test-cherry-picked MAX over 78 Soft-Min MLP runs caps at `0.381 / 0.294 / 0.467` (`PB F1 0.528`) at `best_val` and `0.373 / 0.287 / 0.425` at `last` (100-epoch runs show pure monotonic overfitting with zero grokking), and even the tuned single-layer MLP Step-Supervised Oracle (`0.469 / 0.374 / 0.523`, `F1 0.507`) trails outcome-only LoRA by `8.8–16.3` pts.
- `prefix_max_prob_drop` (`0.271` PB) as a substitute for local `prob_drop` (`0.686` PB), and the claim that `prob_drop` is a brittle heuristic.

## Left open

- Second-backbone and multi-seed replication of Length-Invariant Soft-Min MIL ($\kappa=1.0$, Mixed).
- 0-GPU Best-of-$N$ downstream verifier utility evaluation.
- Transfer to backtracking long-CoTs (`C008` / `D009`) and multi-agent trajectories.
- Multi-layer fusion, cross-step sequence heads, or token-level pooling inside steps over frozen activations (untested, though unlikely to close a `~20+` pt gap given the step-supervised single-layer oracle ceiling).
