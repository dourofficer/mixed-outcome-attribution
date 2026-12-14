# C005 Option B Step-Supervised Oracles (10k Failed Traces: Non-First-Error BCE & 1-of-T Softmax)

| Arm (`ckpt_end`) | Readout | `actprm_test` Step@1 / AUROC | `prm800k_test` Step@1 / AUROC | `processbench` Step@1 / AUROC | `actprm_clean` Step@1 / AUROC | `argmin==last` (ActPRM) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `r1_softmax_1oft` | `neg_logit` | **0.637** / 0.900 | **0.565** / 0.872 | **0.723** / 0.928 | **0.619** / 0.893 | 0.061 |
| `r1_softmax_1oft` | `prob_drop` | **0.459** / 0.795 | **0.458** / 0.808 | **0.568** / 0.842 | **0.459** / 0.794 | 0.061 |
| `r1_softmax_1oft` | `first_error_post` | **0.349** / 0.701 | **0.298** / 0.705 | **0.463** / 0.773 | **0.352** / 0.711 | 0.061 |
| `r1_masked_bce_prev` | `neg_logit` | **0.091** / 0.700 | **0.249** / 0.685 | **0.070** / 0.640 | **0.061** / 0.672 | 0.966 |
| `r1_masked_bce_prev` | `prob_drop` | **0.539** / 0.841 | **0.498** / 0.842 | **0.617** / 0.882 | **0.532** / 0.831 | 0.966 |
| `r1_masked_bce_prev` | `first_error_post` | **0.592** / 0.883 | **0.551** / 0.869 | **0.711** / 0.919 | **0.582** / 0.880 | 0.966 |
| `m3_softmin_mixed` | `neg_logit` | **0.270** / 0.704 | **0.200** / 0.656 | **0.201** / 0.638 | **0.249** / 0.673 | 0.480 |
| `m3_softmin_mixed` | `prob_drop` | **0.557** / 0.823 | **0.518** / 0.835 | **0.686** / 0.893 | **0.553** / 0.817 | 0.480 |
| `m3_softmin_mixed` | `first_error_post` | **0.530** / 0.829 | **0.422** / 0.770 | **0.678** / 0.887 | **0.527** / 0.836 | 0.480 |
