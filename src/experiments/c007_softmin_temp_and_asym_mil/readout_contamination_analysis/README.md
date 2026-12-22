# `readout_contamination_analysis` (C007 Extension, 0 GPUs)

Compares 6 parameter-free step readouts (`-z_t`, `prob_drop`, `logit_drop`, `first_error_post`, `prefix_max_prob_drop`, `first_thresh_05`) and quantifies error-aligned downstream contamination ($p_{t^\star+\Delta}, z_{t^\star+\Delta}$, $P(\hat{t} > t^\star)$, $\mathbb{E}[\hat{t} - t^\star]$) across saved 5-split score files from C005 (`Mean`, `Soft-Min`, `Hard-Min`, `ABMIL`, `Survival`, `LoRA Step Oracles`) and C007 (`softmin_kappa_sweep`, `asymmetric_y1_mil`, `frozen_layer_mlp_softmin`, `symmetric_bottomk_mil`).

Run off the head node (`node21` or `srun --gres=gpu:0`):

```bash
SMOKE=1 bash scripts/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/script.sh
bash scripts/experiments/c007_softmin_temp_and_asym_mil/readout_contamination_analysis/script.sh
```
