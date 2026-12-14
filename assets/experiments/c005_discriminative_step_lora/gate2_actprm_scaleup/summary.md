# C005 Gate-2: ActPRM & Combined PRM800K+ActPRM Scale-Up Summary

| Arm | Best Step | Val AUROC (cal) | PRM800K Step@1 (early) | PB OOD Loc | PB Macro F1 (Youden-cal / raw) | ActPRM Step@1 (early) | ActPRM Offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `actprm_pooled_survival` | 500 | 0.836 (actprm_val) | **0.029** (0.002) | **0.041** | **0.078** / 0.084 | **0.073** (0.000) | +3.90 |
| `actprm_divergence_aligned` | 500 | 0.826 (actprm_val) | **0.193** (0.174) | **0.215** | **0.271** / 0.289 | **0.211** (0.160) | +2.61 |
| `combined_pooled_survival` | 1009 | 0.955 (prm800k_val) | **0.326** (0.311) | **0.114** | **0.138** / 0.199 | **0.080** (0.009) | +3.78 |
