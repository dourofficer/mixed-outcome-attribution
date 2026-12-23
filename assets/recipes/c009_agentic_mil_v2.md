# C009 Saved Pure-MIL Recipes (`agentic_mil_v2`)

Saved reference recipes from Campaign **C009** ([README.md](../../docs/campaigns/2026-12-18-C009_agentic_mil_v2/README.md), node `D010`, Exp 1–15) for **step-level failure attribution learned strictly from binary pass/fail outcomes** (`0` step labels, `0%` val/eval overlap, no reranking).

> **Scope & Validity Regime:** Every recommendation, positive result, and negative result below was established in **this specific regime**: `Qwen/Qwen3.5-9B` bf16 text-only LoRA warm-started from C005 math Soft-Min MIL, trained on `~2.8k–4.4k` Magentic-One v0.4 text trajectories from `nguyenthanhdo/trajectories-v2`, and evaluated OOD on Magentic-One `Who&When Hand-Crafted` (`WW-HC`, `n=58`), `TraceElephant M1` (`TE-M1`, pooled `n=90`: GAIA `74` + AssistantBench `16`), and `MP-Bench M1 GAIA` (`maj≥2 n=88`, `interior n=84`, `union n=100`). Treat these as **strong starting priors for similar regimes**, not universal laws — re-validate when changing backbone family, modality (e.g., VLM screenshots), trajectory scale (`10k+` clean traces), or agent harness.

---

## 1. Shared Core Stack (Used by Both Recipes)

Both saved recipes use the **exact same architecture, pooling, loss, optimizer, speedup stack, and evaluation harness**, differing only in training data curation and primary readout/alignment pairing:

- **Model & Adapter Setup:** [qwen35_9b_lora_longctx_v1.yaml](../../setup/model/qwen35_9b_lora_longctx_v1.yaml) — `Qwen/Qwen3.5-9B` bf16 text-only (`lm_head=Identity()`), hybrid LoRA (`r=16, alpha=32, dropout=0.05` across `q/k/v/o_proj`, `in_proj_qkv/z/a/b`, `out_proj`, `gate/up/down_proj`), float32 linear `StepValueHead` (`init_bias=0.0`).
- **Warm-Start Initialization:** [ckpt_end.pt](../experiments/c005_discriminative_step_lora/mil_pooling_baselines/checkpoints/m3_mil_softmin_lse/ckpt_end.pt) (C005 math outcome-only Length-Invariant Soft-Min MIL `M3`).
- **Dataset & Metric Setups:** [agentic_trajectories_v2_curations_v1.yaml](../../setup/dataset/agentic_trajectories_v2_curations_v1.yaml), [agentic_eval_benchmarks_v1.yaml](../../setup/dataset/agentic_eval_benchmarks_v1.yaml), [agentic_topk_hit_v1.yaml](../../setup/metric/agentic_topk_hit_v1.yaml).
- **Shared Core Code:**
  - Formatting, tokenization & long-context `60/40` head+tail role-aware truncation (`16,384` train / `32,768` eval; `512` tok obs agents, `1,024` tok reasoning agents): [agentic_v2.py](../../src/utils/agentic_v2.py).
  - Outcome-only MIL training & inference engine (`last_token` step-boundary pooling, `sym_botk_mean K=3` + `0.25 × prefix_horizon_bt`, `adaptive_grad_ckpt`, `fused AdamW`, `skip_ep0_ood_eval`): [agentic_mil_engine.py](../../src/utils/agentic_mil_engine.py).
  - LoRA injection & step head: [gen_ab_lora.py](../../src/utils/gen_ab_lora.py), [step_value_lora.py](../../src/utils/step_value_lora.py).
  - Label-free Magentic-One v0.2 → v0.4 alignment (`L4_m1_v04`) & rigorous `MP-Bench` evaluator (`step_auroc`, `interior_step_auroc`, `interior_top1`, `map_ap`, `per_ann_f1`, `pred_last_rate`): [magentic_align.py](../../src/utils/magentic_align.py).
- **Experiment Runner & Canonical Evaluator:** [run.py](../../src/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/run.py), [eval_canonical.py](../../src/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/eval_canonical.py), [config.yaml](../../scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/config.yaml), [script.sh](../../scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/script.sh), [run_canonical_eval.sh](../../scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/run_canonical_eval.sh).
- **Shared Held-Out Validation & OOD Eval Splits:** [val_mixed.jsonl](../experiments/c009_agentic_mil_v2/audit_and_curate_v2/val_mixed.jsonl) and [eval/](../experiments/c009_agentic_mil_v2/audit_and_curate_v2/eval/) (`who_and_when_hc.jsonl`, `traceelephant_m1_gaia.jsonl`, `traceelephant_m1_ab.jsonl`, `mp_bench_m1_gaia.jsonl`).
- **Locked Hyperparameters:** `pooling_mode=last_token`, `objective=sym_botk_mean`, `topk=3`, `pairwise_bt_weight=0.25`, `prefix_horizon_bt=true`, `prefix_horizon_trim_last=false`, `mask_last_step_in_train_pool=false`, `drop_leading_user_step=true`, `drop_final_answer_turn=false`, `use_canonical_agents=true`, `strip_terminate=true`, `num_epochs=3`, `batch_size=16`, `lr_lora=2.0e-5`, `lr_head=1.0e-4`, `weight_decay=0.05`, `warmup_ratio=0.10`, `max_grad_norm=1.0`, `ckpt_ep3` (`~65.6 GB` peak VRAM on `1× H100 80GB`, `~6–8h` per arm).
- **Canonical Results Table (all 24 Exp 15 + anchor checkpoints):** [canonical_all.json](../experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/canonical_all.json), worklog [cur5_last_token_robust_v1.md](../../docs/campaigns/2026-12-18-C009_agentic_mil_v2/worklogs/cur5_last_token_robust_v1.md).

---

## 2. Recipe A — High-Coverage Anchor (`cur5` + `logit_drop`, `L4_keep_te`)

**When to choose Recipe A:** Best when maximizing **`WW-HC` Top-1**, **untouched `L0_raw` robustness**, and **peak `TE-M1`** on text-only `trajectories-v2`, accepting higher seed variance (`s2` initialization drop) and lower `MP-Bench` interior AUROC than Recipe B.

- **Data & Builder:**
  - Dataset (`4,393` traces: `2,231` pass / `2,162` fail across `1,757` tasks, `91.7%` web/hybrid, `146` FileSurfer, `med_steps=22.0/22.0`, `len_only_auroc=0.5164`, `timeout_fail_frac=0.161`, `0` val/eval overlap): [cur5_max_clean_balanced.jsonl](../experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_max_clean_balanced.jsonl), manifest [cur5_manifest.json](../experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_manifest.json).
  - Curation script: [build_cur5.py](../../src/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/build_cur5.py).
  - Training configs: [cur5_scale_and_anticascade/config.yaml](../../scripts/experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/config.yaml) (`s1`), [cur5_last_token_robust_v1/config.yaml](../../scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/config.yaml) (`s2`, `s3`).
- **Saved Checkpoints (`ckpt_ep3`):**
  - Seed 1 (`20261218`, `best_val_composite=0.6828`): [cur5_botk_mean_k3_prefix_bt025/checkpoints/ckpt_ep3.pt](../experiments/c009_agentic_mil_v2/cur5_scale_and_anticascade/cur5_botk_mean_k3_prefix_bt025/checkpoints/ckpt_ep3.pt) (also `ckpt_best_val.pt` for `0.289` `TE-M1 pd0`).
  - Seed 3 (`20261220`, `best_val_composite=0.6899`): [cur5_last_prefbt025_s3/checkpoints/ckpt_ep3.pt](../experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/cur5_last_prefbt025_s3/checkpoints/ckpt_ep3.pt).
  - Seed 2 (`20261219`, `best_val_composite=0.6751`, low-val outlier): [cur5_last_prefbt025_s2/checkpoints/ckpt_ep3.pt](../experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/cur5_last_prefbt025_s2/checkpoints/ckpt_ep3.pt).
- **Verified Results (`ckpt_ep3`, `logit_drop`; analytic random: `WW-HC 0.0459 raw / 0.0551 strip`, `TE-M1 0.050`, `MP-Bench int_T1 0.1711`):**

| Subset | Alignment | WW-HC Top-1 (Top-5) | TE-M1 Pooled Top-1 (Top-5) | MP-Bench Rigorous `auc / iAuc / iT1 / mAP / F1 (last)` |
| --- | --- | :---: | :---: | :---: |
| **Best-2 by Val (`s1, s3`)** | **`L4_keep_te`** | **`0.293 ± 0.024`** `(0.569)` *(noFill `0.284`)* | **`0.239 ± 0.055`** `(0.444)` *(fix `pd0 0.228`, T5 `0.478`)* | **`0.673 ± 0.018 / 0.659 ± 0.023 / 0.327 ± 0.008 / 0.444 / 0.377`** `(0.22)` |
| **Best-2 by Val (`s1, s3`)** | **`L0_raw`** | **`0.267 ± 0.012`** `(0.422)` | `0.211 ± 0.031` `(0.472)` *(`pd0 0.228`)* | `0.638 ± 0.031 / 0.662 ± 0.024 / 0.321 ± 0.000 / 0.392 / 0.333` `(0.03)` |
| All-3 (`s1, s2, s3`) | `L4_keep_te` | `0.270 ± 0.043` `(0.511)` | `0.226 ± 0.045` `(0.430)` | `0.654 ± 0.035 / 0.634 ± 0.046 / 0.317 ± 0.018 / 0.439 / 0.378` `(0.24)` |
| Peak single (`s1` `ep3`) | `L4_keep_te` | **`0.310`** `(0.586)` *(`ep2 0.328`)* | **`0.278`** `(0.467)` *(`best_val pd0 0.289`)* | `0.686 / 0.675 / 0.333 / 0.446 / 0.378` `(0.17)` |

- **Reproduce on 1× H100 (via `gpu-pool` / Slurm compute node):** `ARM_NAME=cur5_last_prefbt025_s3 bash scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/script.sh`

---

## 3. Recipe B — Clean Source-Balanced All-Rounder (`cur5clean` & `cur6_uniq`, `L4_fix_te`)

**When to choose Recipe B:** Best when optimizing **balanced all-3-benchmark performance** and **strong interior step ranking (`MP-Bench` AUROC / `int_T1` / `mAP`)** under clean source/timeout/length debiasing (`source=0.500`, `timeout≈0.50`, `len≈0.50`). Note: both variants currently have `1` seed each (`20261218`) — run 2 extra seeds before claiming final multi-seed variance.

- **Variant B1 — `cur5clean` (`2,982` traces, surgical cleanup of `cur5`):**
  - Dataset (`1,491` pass / `1,491` fail, `1,389` tasks, `505` mixed tasks / `43.5%` mixed, `113` FileSurfer, `source=0.500`, `timeout=0.495`, `len=0.489`, drops `430` stale-2026 `fanoutqa`, `59` give-ups, `43` harness crashes, `23` pass-only math): [cur5clean_balanced.jsonl](../experiments/c009_agentic_mil_v2/consolidated_recipe_v1/cur5clean_balanced.jsonl), manifest [cur5clean_manifest.json](../experiments/c009_agentic_mil_v2/consolidated_recipe_v1/cur5clean_manifest.json).
  - Curation script: [build_cur5clean.py](../../src/experiments/c009_agentic_mil_v2/consolidated_recipe_v1/build_cur5clean.py).
  - Checkpoint (`ckpt_ep3`, `seed=20261218`): [cur5clean_last_prefbt025_s1/checkpoints/ckpt_ep3.pt](../experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/cur5clean_last_prefbt025_s1/checkpoints/ckpt_ep3.pt).
  - Reproduce: `ARM_NAME=cur5clean_last_prefbt025_s1 bash scripts/experiments/c009_agentic_mil_v2/cur5_last_token_robust_v1/script.sh`
- **Variant B2 — `cur6_uniq` (`2,776` traces, clean from-scratch curation):**
  - Dataset (`1,388` pass / `1,388` fail, `1,241` tasks, `450` mixed tasks / `47.9%` mixed, `139` FileSurfer, `43.9%` `≥30` steps, exact `source=0.500`, `timeout=0.500`, `len=0.505`): [cur6_clean_solvable_balanced.jsonl](../experiments/c009_agentic_mil_v2/mil_4knob_push/cur6_clean_solvable_balanced.jsonl), manifest [cur6_manifest.json](../experiments/c009_agentic_mil_v2/mil_4knob_push/cur6_manifest.json).
  - Curation script & config: [build_cur6.py](../../src/experiments/c009_agentic_mil_v2/mil_4knob_push/build_cur6.py), [mil_4knob_push/config.yaml](../../scripts/experiments/c009_agentic_mil_v2/mil_4knob_push/config.yaml).
  - Checkpoint (`ckpt_ep3`, `seed=20261218`): [cur6_uniq_k3_prefbt/checkpoints/ckpt_ep3.pt](../experiments/c009_agentic_mil_v2/mil_4knob_push/cur6_uniq_k3_prefbt/checkpoints/ckpt_ep3.pt) (also `ckpt_best_val.pt` for `0.256` `TE-M1`).
- **Verified Results (`ckpt_ep3`, `L4_fix_te`, single seed):**

| Variant | Readout | WW-HC Top-1 (Top-5) | TE-M1 Pooled Top-1 (`fix_te`) | MP-Bench Rigorous `auc / iAuc / iT1 / mAP / F1 (last)` |
| --- | --- | :---: | :---: | :---: |
| **`cur5clean_s1` (`2,982`)** | **`prob_drop_med0`** | **`0.276`** `(0.534)` | **`0.256`** `(0.400)` | **`0.715 / 0.681 / 0.381 / 0.526 / 0.456`** `(0.49)` |
| `cur5clean_s1` (`2,982`) | `logit_drop` | `0.259` `(0.534)` | `0.211` `(0.378)` | `0.710 / 0.693 / 0.369 / 0.484 / 0.418` `(0.32)` |
| **`cur6_uniq` (`2,776`)** | **`logit_drop`** | **`0.276`** `(0.569)` | `0.200` `(0.367)` | **`0.732 / 0.707 / 0.429 / 0.529 / 0.452`** `(0.38)` |
| `cur6_uniq` (`2,776`) | `prob_drop_med0` | `0.259` `(0.552)` | **`0.244`** *(`best_val 0.256`)* | `0.728 / 0.699 / 0.333 / 0.534 / 0.467` `(0.45)` |

---

## 4. Context-Bound Best Practices (With Explicit Scope Conditions)

Each practice below helped *in C009's regime*; the scope note states when a future campaign should re-test rather than assume it holds:

1. **Symmetric `sym_botk_mean (K=3)` + `0.25 × prefix_horizon_bt`:** *Holds when* trajectories are long (`15–45+` steps), noisy/multi-turn, and contain same-task pass/fail siblings where full Soft-Min gets diluted and unconstrained BT exploits length differences. *Re-test if* moving to short traces (`<10` steps, where full Soft-Min won in C005/C007) or purely disjoint task pools (where sibling BT is absent).
2. **Plain `last_token` pooling + `16k/32k` long-context head+tail truncation:** *Holds when* fine-tuning a decoder-only LM (`Qwen3.5-9B`) end-to-end with LoRA on structured multi-agent turns; causal attention already summarizes the step into its boundary token. *Re-test if* freezing the backbone, using an encoder/VLM backbone, or changing step delimiters.
3. **Shortcut-audit gate before GPU spend (`len≈0.50`, `timeout≈0.50`, `source≈0.50`, strict pass check, manual 80-trace audit):** *Holds broadly* for any binary-outcome MIL pipeline because bag-level losses aggressively exploit any label-correlated surface artifact (catching 3 fatal bugs in `cur5scale` v1 within 15 minutes). *Re-test thresholds* only if a domain naturally has informative length or single-source provenance.
4. **Report both `logit_drop` and `prob_drop_med0`:** *Holds when* logits can saturate across long failure cascades (`logit_drop` favored `WW-HC` and `cur5 L0_raw`; `prob_drop_med0` beat `logit_drop` on `TE-M1` on 5/6 models at `ep3` and lifted `MP-Bench mAP`). *Re-test if* logits are explicitly calibrated/temperature-scaled during training.
5. **Rigorous `MP-Bench` metrics + TF32 parity (`allow_tf32=False` in eval):** *Holds universally for `MP-Bench`* (`maj≥2` Top-1 has an `86.4%` last-step baseline and misled Exp 13 into overrating `action_plus_step_last`), and keeping TF32 flags identical between training eval and standalone eval avoids `std≈0.01` single-cell noise.
6. **Zero-math-change `1.35×` speedup stack (`adaptive_grad_ckpt`, `skip_ep0_ood_eval`, `fused AdamW`, `lm_head=Identity()`):** *Holds broadly* for bf16 LoRA fine-tuning on Hopper (`H100`) GPUs with `8–32k` sequences.

---

## 5. Framework Alignment & Noise Removal — Empirical Impact & Trade-Offs

- **Inference-time framework alignment (`L0_raw → L4_m1_v04` in [magentic_align.py](../../src/utils/magentic_align.py)) — High-ROI win in this cross-version setting:**
  - Because training data (`trajectories-v2`) uses Magentic-One v0.4 while eval benchmarks come from AutoGen v0.2 (`WW-HC`), verbose duplicate `ToolCalls:`/`ToolLogs:` (`TE-M1`), and AutoGenBench footers (`MP-Bench`), label-free `L4` alignment lifted `WW-HC` by **`+5` to `+13.8` pts Top-1** and **`+12` to `+22` pts Top-5** (`cur6_uniq`: `0.155 → 0.276`), `TE-M1` by **`+4.5` to `+11` pts** on `cur5_s1` and all clean curations, and `MP-Bench` by **`+2.2` to `+4.6` pts AUROC** across `6/6` models.
  - *Scope condition:* Only applies when train and eval use different versions/serializers of the same harness; always report `L0_raw` alongside `L4` so alignment gains stay transparent.
- **Training-data noise removal & source debiasing — High-ROI win on ranking/calibration, bounded by `trajectories-v2`'s `~3.2k` clean ceiling:**
  - Removing `~1,150` noisy/stale rows (`fanoutqa` 2025/2026 drift, crashes, give-ups, non-strict passes) and enforcing `source=0.500` jumped rigorous `MP-Bench` by **`+5.6` to `+7.8` pts AUROC** (`0.654 → 0.715–0.732`) and **`+6` to `+11` pts `interior_top1`**, while enabling single-readout (`pd0`) balance (`0.276` WW / `0.256` TE).
  - *Observed trade-off:* Because `trajectories-v2` runs out of clean traces around `~3,242`, dropping noisy rows shrank web-browsing volume by `~30%` (`4,393 → 2,982`), costing `~1.7` pts on `WW-HC` (`0.276` vs `cur5` best-2 `0.293`) and hurting raw `L0` tolerance. Future campaigns generating *fresh* clean rollouts (`5k–10k+`) should not face this volume ceiling.

---

## 6. Two-Tier Record of Negative Results (Strictly Scoped to C009)

- **Tier 1 — Observed to hurt in controlled A/B tests in C009's regime (avoid repeating unless the mechanism changes):**
  - `action_plus_step_last` token pooling (`-5` to `-10.5` pts vs `last_token` on identical `cur5`/`cur6` pairs under rigorous `MP-Bench`; Exp 14 [consolidated_recipe_v1.md](../../docs/campaigns/2026-12-18-C009_agentic_mil_v2/worklogs/consolidated_recipe_v1.md)).
  - `mask_last_step_in_train_pool=True` (consistently degraded localization in Exp 13 [engineering_refinements_v1.md](../../docs/campaigns/2026-12-18-C009_agentic_mil_v2/worklogs/engineering_refinements_v1.md)).
  - Synthetic AutoGen v0.2 `"Next speaker"` training-time augmentation (`wwhc_format_align` Exp 6 [wwhc_format_align.md](../../docs/campaigns/2026-12-18-C009_agentic_mil_v2/worklogs/wwhc_format_align.md)) and stripping Python `UserWarning` lines on `WW-HC` (Exp 14 `wwhc_ablate`).
  - Heavy `logit_l2 + pass_var` over-regularization (`cur7` Exp 11 [wwhc_web_scale_push.md](../../docs/campaigns/2026-12-18-C009_agentic_mil_v2/worklogs/wwhc_web_scale_push.md)).
  - Scaling `trajectories-v2` volume past its `~3k` clean ceiling at the expense of source/shortcut balance (`cur7`, `cur5scale` v1/v2).
- **Tier 2 — Outperformed or unproven in C009's regime (NOT permanent dead ends; legitimate candidates in new regimes):**
  - `full Soft-Min` MIL (won decisively on short math CoTs in C005/C007; trailed `sym_botk_mean K=3` on `15–45` step noisy agent traces here).
  - `StepBiTransformer` (worked in C003 math; untested/deferred here to keep the fixed linear `StepValueHead` recipe simple — worth revisiting if scaling to frozen embeddings or larger clean datasets).
  - `learned_token_attn_pool` and `ABMIL` (trailed `last_token` + `sym_botk_mean K=3` at `~3k` traces in Exp 3–4, but may benefit from larger clean datasets or multimodal token streams).
  - Two-stage Top-5 reranking ([mil_top5_reranker](../../src/experiments/c009_agentic_mil_v2/mil_top5_reranker/) — paused intentionally to finish pure MIL first; still high-potential given our **`51–66%` WW-HC / `47–50%` TE-M1 Top-5** recall).
