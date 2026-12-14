# `gen_ab_shared_contrastive`

Two-stage follow-up under C004 testing whether removing shared-style drift ($\pi_{\text{style}}$ warmup) and adding direct within-task contrastive supervision (GeDi / Implicit PRM DPO with additive vs. PURE soft-min pooling) turns LoRA log-ratio attribution on ActPRM $\mathcal{I}_{\mathrm{mix}}$ into a strong, OOD-generalizing first-error localizer.

## Stages
1. **Stage 1 (`train_stage1.py`)**: Train one shared-style LoRA adapter $\pi_{\text{style}}$ on 10,000 balanced non-mixed ActPRM `train_mc` traces (2,500 all-pass tasks + 2,500 all-fail tasks; strictly task-disjoint from $\mathcal{I}_{\mathrm{mix}}$), selecting best checkpoint by held-out `actprm_val` NLL.
2. **Style Caching (`cache_style.py`)**: Score $\pi_{\text{style}}$ once on (a) all 1,647 $\mathcal{I}_{\mathrm{mix}}$ training pairs + 128 `actprm_val` mixed pairs (frozen reference for `shared_dpo_min`), and (b) all 4 frozen evaluation splits (`actprm_val`, `actprm_test`, `prm800k_test`, `processbench_test`) to serve as both the `pi_style` baseline and `logp_b` for `shared_dpo_min`.
3. **Stage 2 (`train_stage2_sft.py`, `train_stage2_contrastive.py`)**: Branch 4 arms from `pi_style_best.pt` on the exact same 1,647 $\mathcal{I}_{\mathrm{mix}}$ pairs:
   - `shared_gen_ab`: Pure generative SFT branching (LoRA-A on 1,647 wins, LoRA-B on 1,647 losses, val-NLL checkpointing).
   - `shared_gedi_sum`: Two-LoRA GeDi (generative NLL + pairwise Bradley–Terry contrastive loss on $\Delta_{\text{sum}}(\tau) = \sum_t \ell_t$, val mixed-pair contrastive checkpointing).
   - `shared_gedi_min`: Two-LoRA GeDi with scale-preserving PURE soft-min pooling $\Delta_{\text{min}}(\tau) = -\frac{1}{\kappa}\log(\frac{1}{T}\sum_t e^{-\kappa \ell_t})$.
   - `shared_dpo_min`: Single-LoRA Implicit PRM / DPO with frozen reference $\pi_{\text{style}}$, soft-min pooling, and gentle RPO NLL anchor on $\tau^+$.
4. **Scoring & Evaluation (`score.py`, `evaluate.py`)**: Identical evaluation splits, `first_error_step_v1` metrics, ProcessBench F1, and readout suite as `gen_ab_sft_pilot`.
