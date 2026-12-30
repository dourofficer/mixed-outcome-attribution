# Granite-4.2-8B C005 Math Warm-Start (`m3_mil_softmin_lse`)

Trained on Block A Clean ActPRM (`5k` mixed tasks = `10k` traces, `312` steps, `seed=20261209`), mirroring Qwen3.5-9B C005 `m3_mil_softmin_lse` 1-to-1.

| Model / Checkpoint | Readout | Val AUROC | ActPRM Clean Step@1 (early) / AUROC-1st | ActPRM Locked Step@1 / AUROC-1st | Offset | PRM800K Step@1 (early) / AUROC-1st | ProcessBench Step@1 / AUROC-1st | PB F1 (Youden) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Granite-4.2-8B m3_mil_softmin_lse (end@312)` | `neg_logit` | 0.879 | **0.148** (0.100) / 0.638 | 0.166 / 0.662 | +3.23 | **0.125** (0.105) / 0.641 | **0.158** / 0.614 | 0.246 |
| `Granite-4.2-8B m3_mil_softmin_lse (end@312)` | `prob_drop` | 0.879 | **0.437** (0.417) / 0.764 | 0.445 / 0.771 | +1.02 | **0.387** (0.380) / 0.762 | **0.582** / 0.830 | 0.661 |
| `Granite-4.2-8B m3_mil_softmin_lse (end@312)` | `first_error_post` | 0.879 | **0.450** (0.438) / 0.790 | 0.441 / 0.781 | -0.52 | **0.373** (0.377) / 0.750 | **0.594** / 0.840 | 0.655 |
| `Granite-4.2-8B m3_mil_softmin_lse (best_auroc@260)` | `neg_logit` | 0.881 | **0.134** (0.085) / 0.636 | 0.155 / 0.659 | +3.36 | **0.117** (0.096) / 0.638 | **0.146** / 0.609 | 0.236 |
| `Granite-4.2-8B m3_mil_softmin_lse (best_auroc@260)` | `prob_drop` | 0.881 | **0.430** (0.410) / 0.761 | 0.447 / 0.769 | +1.01 | **0.380** (0.373) / 0.757 | **0.570** / 0.825 | 0.656 |
| `Granite-4.2-8B m3_mil_softmin_lse (best_auroc@260)` | `first_error_post` | 0.881 | **0.448** (0.435) / 0.786 | 0.438 / 0.775 | -0.60 | **0.364** (0.367) / 0.743 | **0.589** / 0.834 | 0.653 |
| `Qwen3.5-9B m3_mil_softmin_lse (end@312, ref)` | `neg_logit` | 0.945 | **0.249** (0.212) / 0.673 | 0.270 / 0.704 | +2.65 | **0.200** (0.179) / 0.656 | **0.201** / 0.638 | 0.321 |
| `Qwen3.5-9B m3_mil_softmin_lse (end@312, ref)` | `prob_drop` | 0.945 | **0.553** (0.549) / 0.817 | 0.557 / 0.823 | +0.43 | **0.518** (0.517) / 0.835 | **0.686** / 0.893 | 0.738 |
| `Qwen3.5-9B m3_mil_softmin_lse (end@312, ref)` | `first_error_post` | 0.945 | **0.527** (0.522) / 0.836 | 0.530 / 0.829 | -0.53 | **0.422** (0.429) / 0.770 | **0.678** / 0.887 | 0.731 |
