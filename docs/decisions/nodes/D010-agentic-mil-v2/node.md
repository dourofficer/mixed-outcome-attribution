---
id: D010
title: Outcome-only Bottom-k Mean MIL (k=3) with Shared-Prefix Sibling Contrast and Logit-Drop readout on Qwen3.5-9B LoRA beats all zero-step-label and frontier prompting baselines (29.31% Top-1 / 48.28% Top-3 / 56.90% Top-5 WW-HC, 23.89% / 33.89% / 44.44% TE-M1; clean Recipe B reaches 71.5-73.2% MP-Bench AUROC), below the 40% stretch target under trajectories-v2's ~3k clean ceiling
parents: [D006, D007, D008, D009]
status: worked
campaign: docs/campaigns/2026-12-18-C009_agentic_mil_v2
---

## Question

Following D006's winning Length-Invariant Soft-Min MIL formulation on `Qwen3.5-9B` LoRA, D007's small C006 agentic pilot on `trajectories-v1.2` (`10.3%` Top-1 on `Who&When HC`, `18.9%` zero-shot on `TraceElephant M1`, `35.2%/62.0%` on `MP-Bench`, with late-step cascade drift and TraceElephant step-0 mismatch diagnosed), D008's symmetry and readout rulings, and D009's long-context optimization and data-hygiene lessons, this campaign tests whether pure-agentic outcome-only MIL trained on `nguyenthanhdo/trajectories-v2` (no math-anchored curation) can reach `≥40%` Top-1 on `Who&When Hand-Crafted` and `≥40%` Top-1 on `TraceElephant Magentic-One` (plus strong `MP-Bench M1 GAIA` performance) through a structured held-out-validation-guided search over (1) quality- and benchmark-aligned data curation, (2) step embedding extraction and token pooling (last vs. mean vs. action-selective / tool-output-de-emphasized vs. learned token attention), (3) symmetric MIL aggregators (full Soft-Min, Symmetric Bottom-$k$ Soft-Min / Mean, and Gated ABMIL), and (4) intuitive mixed-task pair exploitation (e.g., same-task pairwise Bradley-Terry sibling loss and prefix/divergence-aware weighting). Kill bar: None (confirmed by [RESEARCHER] on 2026-12-18).

## Ruling

Lock Bottom-$k$ Mean MIL ($k=3$) + Shared-Prefix Sibling Contrast ($\lambda=0.25$) + plain `last_token` pooling + `logit_drop` readout on `Qwen3.5-9B` LoRA (warm-started from C005 math Soft-Min MIL, `16k/32k` context, `L4` Magentic-One v0.4 alignment) as the baseline outcome-only agentic failure attributor, saved in `assets/recipes/c009_agentic_mil_v2.md` and reported in `notes/reports/2026-12-22-agentic-mil-failure-attribution/report.pdf`. Recipe A (`cur5`, `4,393` traces) serves as the high-coverage anchor (`29.31% / 48.28% / 56.90%` WW-HC, `23.89% / 33.89% / 44.44%` TE-M1, beating `OAT†` `8.62% / 8.89%`, `SOAP†` `25.86% / 20.00%`, `Mean MIL` `12.07% / 22.22%`, `Math Warm-Start` `10.34% / 15.56%`, and all LLM prompting baselines on WW-HC, while matching step-supervised `ReCast-9B` `29.89%` WW-HC; matched `s1` ablation confirms `+3.45` WW-HC / `+5.56` TE-M1 from shared-prefix sibling contrast), and Recipe B (`cur5clean` / `cur6_uniq`, `source=0.500`, `prob_drop_med0`/`logit_drop`) serves as the clean calibrated all-rounder (`71.5%–73.2%` rigorous `MP-Bench` AUROC, `27.59%` WW-HC, `24.44%–25.56%` TE-M1). Stop further re-curation of `trajectories-v2` beyond its `~3.2k` clean ceiling; future improvements should come from larger fresh clean trajectories, multimodal inputs, or two-stage reranking.

## Rules out

- `action_plus_step_last` token pooling in end-to-end LoRA decoder MIL (`-5` to `-10.5` pts vs `last_token` under controlled A/B tests and rigorous `MP-Bench`).
- `mask_last_step_in_train_pool=True` during MIL training (consistently degrades localization).
- Mean-pooling MIL on long agentic trajectories (`12.07%` WW-HC Top-1, `-18.96` pts vs matched Bottom-$k$ Mean on identical `cur5` config).
- Synthetic AutoGen v0.2 `"Next speaker"` training-time augmentation (`wwhc_format_align`) and stripping Python `UserWarning` lines on `WW-HC`.
- Heavy `logit_l2 + pass_var` over-regularization (`cur7`) and scaling `trajectories-v2` past its `~3.2k` clean ceiling at the expense of source, timeout, or length balance (`cur7`, `cur5scale`).
- Evaluating `MP-Bench` on uncalibrated `maj≥2` Top-1 alone (`86.4%` trivial last-step baseline; always report rigorous `step_auroc`, `interior_step_auroc`, `interior_top1`, `map_ap`, `per_ann_f1`, and `pred_last_rate`).

## Left open

- Generating fresh, larger (`5k–10k+`) clean balanced multi-agent trajectories to break `trajectories-v2`'s `~3.2k` clean volume ceiling, plus multi-seed confirmation of Recipe B (`cur5clean` / `cur6_uniq`).
- Multimodal / VLM backbones to remove text-only visual blindspots on screenshot-heavy `WebSurfer` failures.
- Reducing seed/initialization variance (`s2` outlier on `cur5`) and closing the remaining TE-M1 gap (`23.89%` vs `ReCast-9B` `28.89%`).
- Two-stage Top-5 reranking over our `56.90%` WW-HC / `44.44%` TE-M1 Top-5 candidate pool (`mil_top5_reranker`, built and tested, paused unlaunched).
- Revisiting `StepBiTransformer`, `learned_token_attn_pool`, `ABMIL`, or full Soft-Min in new data or architecture regimes (outperformed at `~3k` traces here, not permanently ruled out).
