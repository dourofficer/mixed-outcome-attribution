# C005 Clean Gate-2: Clean Mixed ActPRM (5k Tasks = 10k Traces) Summary

| Arm | Ckpt (step) | Clean Val AUROC | ActPRM Clean Step@1 (early) | ActPRM Locked Step@1 (early) | ActPRM Offset | PRM800K OOD (early) | PB OOD Loc | PB Macro F1 (Youden / raw) | Logits `first/mid/last` (ActPRM) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `clean_actprm_pooled_survival` | `end` (312) | 0.944 | **0.418** (0.393) | **0.436** (0.402) | +1.53 | **0.474** (0.467) | **0.524** | **0.631** / 0.631 | `+5.71 / +4.05 / +0.56` |
| `clean_actprm_pooled_survival` | `best_auroc` (208) | 0.946 | **0.253** (0.215) | **0.262** (0.208) | +2.74 | **0.322** (0.307) | **0.323** | **0.473** / 0.456 | `+6.36 / +4.84 / +0.94` |
| `clean_actprm_divergence_aligned` | `end` (312) | 0.937 | **0.461** (0.444) | **0.481** (0.461) | +1.05 | **0.499** (0.496) | **0.590** | **0.689** / 0.661 | `+6.15 / +3.79 / +2.81` |
| `clean_actprm_divergence_aligned` | `best_auroc` (208) | 0.938 | **0.421** (0.398) | **0.447** (0.420) | +1.40 | **0.453** (0.446) | **0.520** | **0.634** / 0.629 | `+6.47 / +4.21 / +2.70` |
| `clean_actprm_match_anchor_only` | `end` (312) | 0.947 | **0.463** (0.444) | **0.481** (0.458) | +1.11 | **0.513** (0.509) | **0.575** | **0.688** / 0.666 | `+6.46 / +4.11 / +1.65` |
| `clean_actprm_match_anchor_only` | `best_auroc` (312) | 0.947 | **0.463** (0.444) | **0.481** (0.458) | +1.11 | **0.513** (0.509) | **0.575** | **0.688** / 0.666 | `+6.46 / +4.11 / +1.65` |
