# C005 Option B Step-Supervised Oracles (10k Failed Traces: Non-First-Error BCE & 1-of-T Softmax)

| Arm (`ckpt_end`) | Readout | `actprm_test` Step@1 / AUROC | `prm800k_test` Step@1 / AUROC | `processbench` Step@1 / AUROC | `actprm_clean` Step@1 / AUROC | `argmin==last` (ActPRM) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `r1_bce_nonfirst` | `neg_logit` | **0.618** / 0.891 | **0.577** / 0.875 | **0.714** / 0.922 | **0.599** / 0.882 | 0.077 |
| `r1_bce_nonfirst` | `prob_drop` | **0.607** / 0.835 | **0.557** / 0.834 | **0.723** / 0.889 | **0.602** / 0.830 | 0.077 |
| `r1_bce_nonfirst` | `first_error_post` | **0.605** / 0.891 | **0.568** / 0.881 | **0.725** / 0.928 | **0.591** / 0.885 | 0.077 |
| `r1_bce_nonfirst (best_val)` | `neg_logit` | **0.612** / 0.890 | **0.572** / 0.874 | **0.722** / 0.925 | **0.596** / 0.883 | 0.060 |
| `r1_bce_nonfirst (best_val)` | `prob_drop` | **0.599** / 0.829 | **0.556** / 0.833 | **0.724** / 0.888 | **0.592** / 0.825 | 0.060 |
| `r1_bce_nonfirst (best_val)` | `first_error_post` | **0.590** / 0.886 | **0.554** / 0.879 | **0.714** / 0.925 | **0.586** / 0.882 | 0.060 |
| `r1_masked_bce_prev` | `neg_logit` | **0.091** / 0.700 | **0.249** / 0.685 | **0.070** / 0.640 | **0.061** / 0.672 | 0.966 |
| `r1_masked_bce_prev` | `prob_drop` | **0.539** / 0.841 | **0.498** / 0.842 | **0.617** / 0.882 | **0.532** / 0.831 | 0.966 |
| `r1_masked_bce_prev` | `first_error_post` | **0.592** / 0.883 | **0.551** / 0.869 | **0.711** / 0.919 | **0.582** / 0.880 | 0.966 |
| `m3_softmin_mixed` | `neg_logit` | **0.270** / 0.704 | **0.200** / 0.656 | **0.201** / 0.638 | **0.249** / 0.673 | 0.480 |
| `m3_softmin_mixed` | `prob_drop` | **0.557** / 0.823 | **0.518** / 0.835 | **0.686** / 0.893 | **0.553** / 0.817 | 0.480 |
| `m3_softmin_mixed` | `first_error_post` | **0.530** / 0.829 | **0.422** / 0.770 | **0.678** / 0.887 | **0.527** / 0.836 | 0.480 |
