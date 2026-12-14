# C005 Gate-1b: Frozen Qwen3.5-9B Embedding Classifier-Head Baselines

Seeds: `[0, 1, 2, 3, 4]` (mean ± std). Primary locked readout: `first_error_post`.

| Arm | Params | Val AUROC | PRM800K Step@1 (early) | PRM800K AUROC-1st | PB OOD Loc | PB Macro F1 (Youden / raw-F1) | ActPRM OOD Step@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_linear_surv` | 12,289 | 0.877 | **0.281±0.026** (0.276) | 0.718 | 0.421±0.027 | 0.399±0.051 / 0.162 | 0.324±0.028 |
| `frozen_mlp_surv` | 2,164,481 | 0.881 | **0.316±0.011** (0.316) | 0.742 | 0.437±0.012 | 0.413±0.035 / 0.122 | 0.308±0.017 |
| `frozen_mlp_step_oracle` | 2,164,481 | 0.873 | **0.468±0.013** (0.471) | 0.844 | 0.532±0.018 | 0.514±0.009 / 0.288 | 0.408±0.013 |
