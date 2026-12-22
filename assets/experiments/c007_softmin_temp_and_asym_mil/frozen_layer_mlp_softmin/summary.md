# C007 Frozen-Activation Layer Ablation vs. LoRA & Oracles (`Qwen3.5-9B`, Soft-Min MIL $\kappa=1.0$, Mixed)

## Primary Table (`prob_drop` readout, mean ± std over seeds)

| Model / Layer | Layer Type | Supervision | Val AUROC | ActPRM (`1,722`) Step@1 / AUROC | PRM800K (`2,013`) Step@1 / AUROC | ProcessBench (`2,221`) Step@1 / AUROC (F1) | ActPRM Clean Step@1 | Pos FP `P(z<0\|y=1)` |
| --- | --- | --- | ---: | :---: | :---: | :---: | ---: | ---: |
| **Soft-Min MIL LoRA (k=1.0, Mixed)** *(C005)* | all 32 | Outcome-only (Soft-Min) | 0.9448 | 0.557 / 0.823 | 0.518 / 0.835 | 0.686 / 0.893 (0.738) | 0.553 | — |
| LoRA Step-Supervised Oracle (`r1_bce_nonfirst`) *(C005)* | all 32 | Step labels (BCE) | 0.9498 | 0.618 / 0.858 | 0.577 / 0.869 | 0.714 / 0.916 (0.785) | 0.615 | — |
| LoRA Step-Supervised Oracle (`r1_softmax_1oft`) *(C005)* | all 32 | Step labels (1-of-T) | 0.9370 | 0.637 / 0.857 | 0.565 / 0.858 | 0.723 / 0.915 (0.742) | 0.634 | — |
| `frozen_mlp_softmin` L04 | full_attn | Outcome-only (Soft-Min MLP) | 0.6590 | 0.086±0.062 / 0.525 | 0.084±0.006 / 0.480 | 0.159±0.036 / 0.546 (0.179) | 0.087 | 0.334 |
| `frozen_mlp_softmin` L08 | full_attn | Outcome-only (Soft-Min MLP) | 0.6828 | 0.098±0.029 / 0.503 | 0.073±0.015 / 0.441 | 0.168±0.018 / 0.526 (0.202) | 0.093 | 0.203 |
| `frozen_mlp_softmin` L12 | full_attn | Outcome-only (Soft-Min MLP) | 0.7264 | 0.166±0.056 / 0.535 | 0.093±0.023 / 0.505 | 0.201±0.031 / 0.555 (0.245) | 0.167 | 0.212 |
| `frozen_mlp_softmin` L16 | full_attn | Outcome-only (Soft-Min MLP) | 0.8252 | 0.285±0.043 / 0.626 | 0.161±0.021 / 0.572 | 0.316±0.053 / 0.642 (0.376) | 0.275 | 0.129 |
| `frozen_mlp_softmin` L20 | full_attn | Outcome-only (Soft-Min MLP) | 0.8610 | 0.341±0.013 / 0.689 | 0.245±0.014 / 0.638 | 0.392±0.020 / 0.711 (0.468) | 0.338 | 0.142 |
| `frozen_mlp_softmin` L24 | full_attn | Outcome-only (Soft-Min MLP) | 0.8647 | 0.341±0.011 / 0.689 | 0.266±0.010 / 0.667 | 0.410±0.005 / 0.725 (0.488) | 0.342 | 0.099 |
| `frozen_mlp_softmin` L27 | linear_attn | Outcome-only (Soft-Min MLP) | 0.8615 | 0.340±0.005 / 0.687 | 0.265±0.009 / 0.658 | 0.400±0.006 / 0.721 (0.481) | 0.330 | 0.094 |
| `frozen_mlp_softmin` L28 | full_attn | Outcome-only (Soft-Min MLP) | 0.8594 | 0.334±0.003 / 0.674 | 0.250±0.014 / 0.639 | 0.390±0.006 / 0.713 (0.453) | 0.323 | 0.105 |
| `frozen_mlp_softmin` L31 | linear_attn | Outcome-only (Soft-Min MLP) | 0.8561 | 0.362±0.013 / 0.700 | 0.280±0.008 / 0.660 | 0.444±0.006 / 0.750 (0.480) | 0.359 | 0.109 |
| `frozen_mlp_softmin` L32 | full_attn | Outcome-only (Soft-Min MLP) | 0.8544 | 0.360±0.008 / 0.701 | 0.255±0.002 / 0.648 | 0.444±0.021 / 0.745 (0.476) | 0.364 | 0.096 |
| `frozen_linear_softmin` L04 | full_attn | Outcome-only (Soft-Min Linear) | 0.6566 | 0.099±0.044 / 0.499 | 0.050±0.015 / 0.436 | 0.161±0.022 / 0.514 (0.168) | 0.097 | 0.216 |
| `frozen_linear_softmin` L08 | full_attn | Outcome-only (Soft-Min Linear) | 0.6687 | 0.150±0.018 / 0.530 | 0.092±0.012 / 0.476 | 0.183±0.012 / 0.545 (0.211) | 0.153 | 0.250 |
| `frozen_linear_softmin` L12 | full_attn | Outcome-only (Soft-Min Linear) | 0.7369 | 0.138±0.032 / 0.531 | 0.101±0.003 / 0.505 | 0.194±0.014 / 0.536 (0.233) | 0.143 | 0.216 |
| `frozen_linear_softmin` L16 | full_attn | Outcome-only (Soft-Min Linear) | 0.8278 | 0.281±0.028 / 0.641 | 0.172±0.022 / 0.576 | 0.333±0.022 / 0.658 (0.379) | 0.285 | 0.171 |
| `frozen_linear_softmin` L20 | full_attn | Outcome-only (Soft-Min Linear) | 0.8698 | 0.306±0.050 / 0.676 | 0.216±0.033 / 0.632 | 0.388±0.021 / 0.708 (0.460) | 0.311 | 0.134 |
| `frozen_linear_softmin` L24 | full_attn | Outcome-only (Soft-Min Linear) | 0.8724 | 0.330±0.026 / 0.680 | 0.204±0.007 / 0.631 | 0.407±0.013 / 0.727 (0.452) | 0.328 | 0.119 |
| `frozen_linear_softmin` L27 | linear_attn | Outcome-only (Soft-Min Linear) | 0.8681 | 0.319±0.023 / 0.671 | 0.236±0.023 / 0.642 | 0.400±0.029 / 0.726 (0.458) | 0.314 | 0.119 |
| `frozen_linear_softmin` L28 | full_attn | Outcome-only (Soft-Min Linear) | 0.8640 | 0.338±0.020 / 0.685 | 0.252±0.017 / 0.652 | 0.414±0.025 / 0.730 (0.458) | 0.330 | 0.115 |
| `frozen_linear_softmin` L31 | linear_attn | Outcome-only (Soft-Min Linear) | 0.8610 | 0.339±0.001 / 0.697 | 0.263±0.014 / 0.674 | 0.419±0.006 / 0.744 (0.464) | 0.329 | 0.135 |
| `frozen_linear_softmin` L32 | full_attn | Outcome-only (Soft-Min Linear) | 0.8657 | 0.344±0.006 / 0.700 | 0.259±0.010 / 0.681 | 0.430±0.006 / 0.752 (0.436) | 0.334 | 0.136 |
| `frozen_mlp_step_oracle` L04 | full_attn | Step labels (Frozen MLP Oracle) | 0.6418 | 0.330±0.004 / 0.689 | 0.109±0.030 / 0.570 | 0.317±0.005 / 0.671 (0.293) | 0.327 | 0.008 |
| `frozen_mlp_step_oracle` L08 | full_attn | Step labels (Frozen MLP Oracle) | 0.6403 | 0.356±0.001 / 0.700 | 0.164±0.029 / 0.612 | 0.336±0.010 / 0.687 (0.330) | 0.356 | 0.018 |
| `frozen_mlp_step_oracle` L12 | full_attn | Step labels (Frozen MLP Oracle) | 0.6740 | 0.360±0.012 / 0.704 | 0.238±0.011 / 0.645 | 0.356±0.012 / 0.709 (0.364) | 0.373 | 0.013 |
| `frozen_mlp_step_oracle` L16 | full_attn | Step labels (Frozen MLP Oracle) | 0.7770 | 0.427±0.008 / 0.753 | 0.300±0.002 / 0.695 | 0.458±0.010 / 0.766 (0.479) | 0.433 | 0.016 |
| `frozen_mlp_step_oracle` L20 | full_attn | Step labels (Frozen MLP Oracle) | 0.8163 | 0.460±0.006 / 0.769 | 0.350±0.012 / 0.707 | 0.506±0.007 / 0.790 (0.527) | 0.461 | 0.021 |
| `frozen_mlp_step_oracle` L24 | full_attn | Step labels (Frozen MLP Oracle) | 0.8296 | 0.465±0.010 / 0.772 | 0.367±0.006 / 0.727 | 0.504±0.003 / 0.791 (0.535) | 0.459 | 0.022 |
| `frozen_mlp_step_oracle` L27 | linear_attn | Step labels (Frozen MLP Oracle) | 0.8141 | 0.455±0.008 / 0.763 | 0.349±0.013 / 0.712 | 0.498±0.009 / 0.783 (0.527) | 0.454 | 0.019 |
| `frozen_mlp_step_oracle` L28 | full_attn | Step labels (Frozen MLP Oracle) | 0.8067 | 0.448±0.001 / 0.754 | 0.340±0.010 / 0.706 | 0.500±0.004 / 0.783 (0.523) | 0.448 | 0.020 |
| `frozen_mlp_step_oracle` L31 | linear_attn | Step labels (Frozen MLP Oracle) | 0.8202 | 0.457±0.004 / 0.765 | 0.350±0.018 / 0.721 | 0.508±0.006 / 0.792 (0.510) | 0.461 | 0.017 |
| `frozen_mlp_step_oracle` L32 | full_attn | Step labels (Frozen MLP Oracle) | 0.8168 | 0.451±0.004 / 0.761 | 0.332±0.013 / 0.716 | 0.508±0.005 / 0.791 (0.507) | 0.463 | 0.018 |

## Secondary Readouts (`-z_t` and `first_error_post` Step@1, `frozen_mlp_softmin`)

| Layer | Layer Type | `-z_t` (AP / PRM / PB) | `prob_drop` (AP / PRM / PB) | `first_error_post` (AP / PRM / PB) | `pos_min_z` |
| --- | --- | :---: | :---: | :---: | ---: |
| L04 | full_attn | 0.190/0.059/0.189 | 0.086/0.084/0.159 | 0.036/0.089/0.132 | -0.73 |
| L08 | full_attn | 0.199/0.044/0.186 | 0.098/0.073/0.168 | 0.033/0.088/0.129 | -0.45 |
| L12 | full_attn | 0.211/0.080/0.194 | 0.166/0.093/0.201 | 0.083/0.122/0.179 | -0.65 |
| L16 | full_attn | 0.221/0.131/0.186 | 0.285/0.161/0.316 | 0.246/0.175/0.348 | -0.31 |
| L20 | full_attn | 0.272/0.221/0.244 | 0.341/0.245/0.392 | 0.357/0.269/0.454 | -0.49 |
| L24 | full_attn | 0.301/0.259/0.291 | 0.341/0.266/0.410 | 0.364/0.278/0.473 | -0.28 |
| L27 | linear_attn | 0.298/0.258/0.284 | 0.340/0.265/0.400 | 0.362/0.287/0.464 | -0.26 |
| L28 | full_attn | 0.286/0.227/0.270 | 0.334/0.250/0.390 | 0.345/0.273/0.455 | -0.37 |
| L31 | linear_attn | 0.304/0.262/0.314 | 0.362/0.280/0.444 | 0.368/0.287/0.487 | -0.41 |
| L32 | full_attn | 0.300/0.221/0.314 | 0.360/0.255/0.444 | 0.378/0.261/0.479 | -0.22 |
