# C005 Matched-Architecture Step-Level Supervised LoRA Reference

Best val step-NLL @ step `215` (`1.3822`, val outcome AUROC `0.926`).

| Readout | PRM800K Step@1 (early) | PRM800K AUROC-1st | PRM800K Offset | PB OOD Loc | PB Macro F1 (Youden / raw-F1) | ActPRM OOD Step@1 (early) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `first_error_post` | **0.608** (0.609) | 0.899 | -0.48 | **0.688** | **0.704** / 0.477 | **0.539** (0.529) |
| `neg_logit` | 0.457 | 0.830 | +2.20 | 0.421 | — | 0.402 |
