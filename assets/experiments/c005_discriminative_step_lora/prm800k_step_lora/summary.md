# C005 Gate 1: PRM800K Direct Discriminative Step-Validity LoRA Summary

Primary locked readout: `first_error_post` ($\log q_t = \log(1-p_t) + \sum_{u<t}\log p_u$). Diagnostic readout: `neg_logit` ($-z_t$).

| Arm | Val AUROC | PRM800K Step@1 (early) | PRM800K neg_logit | PRM800K AUROC-1st | PB Loc Step@1 | PB Macro F1 (surv / max) | ActPRM Step@1 (early) | PRM z_pre / z_err | PB z_pre / z_err |
| --- | --------- | ---------------------- | ----------------- | ----------------- | ------------- | ------------------------ | --------------------- | ----------------- | ---------------- |
| `pooled_survival` | 0.955 | **0.428** (0.421) | 0.125 | 0.803 | 0.595 | 0.395 / 0.450 | 0.430 (0.424) | +6.74 / +1.60 | +4.00 / -0.60 |
| `within_task_hybrid` | 0.950 | **0.393** (0.383) | 0.110 | 0.787 | 0.573 | 0.349 / 0.340 | 0.434 (0.420) | +7.11 / +1.94 | +4.34 / -0.50 |
| `divergence_aligned` | 0.933 | **0.457** (0.453) | 0.197 | 0.827 | 0.606 | 0.453 / 0.447 | 0.440 (0.435) | +5.64 / +0.85 | +4.26 / -0.60 |
