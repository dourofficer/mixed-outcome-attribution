# C004 `gen_ab_shared_contrastive` Results

## Primary Readout (`prob_drop`: $\hat{V}_{t-1} - \hat{V}_t$)

| Arm | Val Outcome AUROC (sum / soft-min) | ActPRM Test Step@1 (all / early) | ActPRM AUROC-1st | ActPRM $\hat{p}{=}0$ / mixed | PRM800K OOD Step@1 (all / early) | ProcessBench OOD Step@1 (err) | PB Macro F1 (traj / step) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pi_style` | 0.500 / 0.500 | 0.030 / 0.033 | 0.500 | 0.031 / 0.022 | 0.088 / 0.091 | 0.122 | 0.000 / 0.000 |
| `shared_gen_ab` | 0.543 / 0.546 | 0.221 / 0.220 | 0.556 | 0.216 / 0.254 | 0.169 / 0.171 | 0.227 | 0.144 / 0.149 |
| `shared_gedi_sum` | 0.552 / 0.565 | 0.190 / 0.187 | 0.562 | 0.193 / 0.174 | 0.089 / 0.092 | 0.160 | 0.005 / 0.002 |
| `shared_gedi_min` | 0.559 / 0.576 | 0.232 / 0.227 | 0.609 | 0.230 / 0.250 | 0.090 / 0.092 | 0.157 | 0.001 / 0.001 |
| `shared_dpo_min` | 0.594 / 0.578 | 0.199 / 0.201 | 0.614 | 0.201 / 0.188 | 0.088 / 0.090 | 0.147 | 0.000 / 0.003 |

## Direct Step Contrast (`neg_llr`: $-(\log p_A - \log p_B)$)

| Arm | Val Outcome AUROC (sum / soft-min) | ActPRM Test Step@1 (all / early) | ActPRM AUROC-1st | ActPRM $\hat{p}{=}0$ / mixed | PRM800K OOD Step@1 (all / early) | ProcessBench OOD Step@1 (err) | PB Macro F1 (traj / step) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pi_style` | 0.500 / 0.500 | 0.030 / 0.033 | 0.500 | 0.031 / 0.022 | 0.088 / 0.091 | 0.122 | 0.000 / 0.000 |
| `shared_gen_ab` | 0.543 / 0.546 | 0.250 / 0.245 | 0.558 | 0.244 / 0.290 | 0.178 / 0.180 | 0.242 | 0.147 / 0.136 |
| `shared_gedi_sum` | 0.552 / 0.565 | 0.253 / 0.239 | 0.574 | 0.252 / 0.259 | 0.139 / 0.141 | 0.264 | 0.005 / 0.002 |
| `shared_gedi_min` | 0.559 / 0.576 | 0.310 / 0.299 | 0.624 | 0.309 / 0.317 | 0.116 / 0.118 | 0.285 | 0.001 / 0.004 |
| `shared_dpo_min` | 0.594 / 0.578 | 0.315 / 0.299 | 0.669 | 0.316 / 0.308 | 0.113 / 0.114 | 0.268 | 0.000 / 0.003 |

## Val-Calibrated Drop (`prob_drop_cal`)

| Arm | Val Outcome AUROC (sum / soft-min) | ActPRM Test Step@1 (all / early) | ActPRM AUROC-1st | ActPRM $\hat{p}{=}0$ / mixed | PRM800K OOD Step@1 (all / early) | ProcessBench OOD Step@1 (err) | PB Macro F1 (traj / step) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pi_style` | 0.500 / 0.500 | 0.030 / 0.033 | 0.500 | 0.031 / 0.022 | 0.088 / 0.091 | 0.122 | 0.000 / 0.000 |
| `shared_gen_ab` | 0.543 / 0.546 | 0.251 / 0.246 | 0.558 | 0.245 / 0.290 | 0.178 / 0.180 | 0.243 | 0.147 / 0.136 |
| `shared_gedi_sum` | 0.552 / 0.565 | 0.253 / 0.239 | 0.574 | 0.252 / 0.259 | 0.138 / 0.140 | 0.264 | 0.005 / 0.002 |
| `shared_gedi_min` | 0.559 / 0.576 | 0.310 / 0.298 | 0.624 | 0.308 / 0.317 | 0.116 / 0.118 | 0.278 | 0.001 / 0.004 |
| `shared_dpo_min` | 0.594 / 0.578 | 0.316 / 0.301 | 0.669 | 0.318 / 0.308 | 0.113 / 0.115 | 0.260 | 0.000 / 0.003 |

## Step-Level LLR Signal-to-Noise Diagnostic (pre / $t^\star$ / post, std, SNR)

| Arm | ActPRM Test | PRM800K OOD | ProcessBench OOD |
|---|---|---|---|
| `pi_style` | `+0.000` / **`+0.000`** / `+0.000` (std `0.00`, SNR `0.000`) | `+0.000` / **`+0.000`** / `+0.000` (std `0.00`, SNR `0.000`) | `+0.000` / **`+0.000`** / `+0.000` (std `0.00`, SNR `0.000`) |
| `shared_gen_ab` | `-0.015` / **`-0.235`** / `-0.068` (std `0.78`, SNR `0.300`) | `+0.190` / **`+0.022`** / `+0.104` (std `0.56`, SNR `-0.039`) | `+0.645` / **`+0.192`** / `+0.036` (std `1.18`, SNR `-0.163`) |
| `shared_gedi_sum` | `-0.024` / **`-0.712`** / `-0.244` (std `2.15`, SNR `0.331`) | `-1.009` / **`-1.263`** / `-0.226` (std `1.53`, SNR `0.824`) | `-2.195` / **`-3.093`** / `-1.077` (std `3.12`, SNR `0.990`) |
| `shared_gedi_min` | `-0.073` / **`-1.712`** / `-0.457` (std `2.62`, SNR `0.652`) | `-1.425` / **`-1.698`** / `-0.185` (std `2.38`, SNR `0.713`) | `-4.105` / **`-5.961`** / `-1.768` (std `4.78`, SNR `1.248`) |
| `shared_dpo_min` | `-0.700` / **`-2.330`** / `-0.840` (std `2.06`, SNR `1.133`) | `-1.499` / **`-1.532`** / `-0.341` (std `1.83`, SNR `0.839`) | `-3.715` / **`-5.113`** / `-1.975` (std `3.72`, SNR `1.375`) |

## Full Readout & Single-Adapter Diagnostic Table (Step@1)

| Arm | Readout | ActPRM All | ActPRM Early | ActPRM AUROC-1st | ActPRM Offset | PRM800K All | ProcessBench Err | PB Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pi_style` | `prob_drop` | 0.030 | 0.033 | 0.500 | -4.40 | 0.088 | 0.122 | 0.000 |
| `pi_style` | `prob_drop_cal` | 0.030 | 0.033 | 0.500 | -4.40 | 0.088 | 0.122 | 0.000 |
| `pi_style` | `prob_drop_tok_cal` | 0.030 | 0.033 | 0.500 | -4.40 | 0.088 | 0.122 | 0.000 |
| `pi_style` | `neg_llr` | 0.030 | 0.033 | 0.500 | -4.40 | 0.088 | 0.122 | 0.000 |
| `pi_style` | `neg_llr_per_tok` | 0.030 | 0.033 | 0.500 | -4.40 | 0.088 | 0.122 | 0.000 |
| `pi_style` | `changepoint_llr` | 0.030 | 0.033 | 0.500 | -4.40 | 0.088 | 0.122 | 0.000 |
| `pi_style` | `neg_logp_a` | 0.386 | 0.377 | 0.776 | -0.34 | 0.140 | 0.302 | 0.000 |
| `pi_style` | `neg_logp_a_per_tok` | 0.203 | 0.203 | 0.639 | -0.73 | 0.019 | 0.186 | 0.000 |
| `pi_style` | `neg_logp_b` | 0.386 | 0.377 | 0.776 | -0.34 | 0.140 | 0.302 | 0.000 |
| `pi_style` | `neg_logp_b_per_tok` | 0.203 | 0.203 | 0.639 | -0.73 | 0.019 | 0.186 | 0.000 |
| `shared_gen_ab` | `prob_drop` | 0.221 | 0.220 | 0.556 | -1.24 | 0.169 | 0.227 | 0.144 |
| `shared_gen_ab` | `prob_drop_cal` | 0.251 | 0.246 | 0.558 | -0.47 | 0.178 | 0.243 | 0.147 |
| `shared_gen_ab` | `prob_drop_tok_cal` | 0.148 | 0.143 | 0.538 | -0.35 | 0.117 | 0.192 | 0.134 |
| `shared_gen_ab` | `neg_llr` | 0.250 | 0.245 | 0.558 | -0.43 | 0.178 | 0.242 | 0.147 |
| `shared_gen_ab` | `neg_llr_per_tok` | 0.148 | 0.143 | 0.538 | -0.34 | 0.117 | 0.192 | 0.134 |
| `shared_gen_ab` | `changepoint_llr` | 0.103 | 0.098 | 0.526 | -1.07 | 0.091 | 0.176 | 0.129 |
| `shared_gen_ab` | `neg_logp_a` | 0.383 | 0.375 | 0.776 | -0.34 | 0.133 | 0.299 | 0.155 |
| `shared_gen_ab` | `neg_logp_a_per_tok` | 0.205 | 0.204 | 0.641 | -0.74 | 0.019 | 0.185 | 0.132 |
| `shared_gen_ab` | `neg_logp_b` | 0.377 | 0.367 | 0.772 | -0.37 | 0.134 | 0.293 | 0.155 |
| `shared_gen_ab` | `neg_logp_b_per_tok` | 0.198 | 0.199 | 0.637 | -0.73 | 0.020 | 0.186 | 0.131 |
| `shared_gedi_sum` | `prob_drop` | 0.190 | 0.187 | 0.562 | -1.61 | 0.089 | 0.160 | 0.005 |
| `shared_gedi_sum` | `prob_drop_cal` | 0.253 | 0.239 | 0.574 | -0.30 | 0.138 | 0.264 | 0.005 |
| `shared_gedi_sum` | `prob_drop_tok_cal` | 0.156 | 0.138 | 0.563 | -0.12 | 0.048 | 0.193 | 0.005 |
| `shared_gedi_sum` | `neg_llr` | 0.253 | 0.239 | 0.574 | -0.29 | 0.139 | 0.264 | 0.005 |
| `shared_gedi_sum` | `neg_llr_per_tok` | 0.156 | 0.138 | 0.563 | -0.12 | 0.048 | 0.191 | 0.005 |
| `shared_gedi_sum` | `changepoint_llr` | 0.123 | 0.112 | 0.555 | -0.78 | 0.090 | 0.139 | 0.005 |
| `shared_gedi_sum` | `neg_logp_a` | 0.386 | 0.378 | 0.779 | -0.38 | 0.139 | 0.297 | 0.005 |
| `shared_gedi_sum` | `neg_logp_a_per_tok` | 0.209 | 0.207 | 0.645 | -0.66 | 0.020 | 0.192 | 0.005 |
| `shared_gedi_sum` | `neg_logp_b` | 0.376 | 0.368 | 0.770 | -0.36 | 0.143 | 0.300 | 0.005 |
| `shared_gedi_sum` | `neg_logp_b_per_tok` | 0.202 | 0.202 | 0.636 | -0.81 | 0.019 | 0.190 | 0.005 |
| `shared_gedi_min` | `prob_drop` | 0.232 | 0.227 | 0.609 | -1.53 | 0.090 | 0.157 | 0.001 |
| `shared_gedi_min` | `prob_drop_cal` | 0.310 | 0.298 | 0.624 | -0.11 | 0.116 | 0.278 | 0.001 |
| `shared_gedi_min` | `prob_drop_tok_cal` | 0.193 | 0.176 | 0.608 | +0.08 | 0.048 | 0.196 | 0.001 |
| `shared_gedi_min` | `neg_llr` | 0.310 | 0.299 | 0.624 | -0.09 | 0.116 | 0.285 | 0.001 |
| `shared_gedi_min` | `neg_llr_per_tok` | 0.194 | 0.177 | 0.608 | +0.11 | 0.046 | 0.196 | 0.001 |
| `shared_gedi_min` | `changepoint_llr` | 0.168 | 0.155 | 0.579 | -0.92 | 0.084 | 0.144 | 0.001 |
| `shared_gedi_min` | `neg_logp_a` | 0.397 | 0.387 | 0.783 | -0.30 | 0.134 | 0.300 | 0.001 |
| `shared_gedi_min` | `neg_logp_a_per_tok` | 0.220 | 0.217 | 0.654 | -0.59 | 0.020 | 0.192 | 0.001 |
| `shared_gedi_min` | `neg_logp_b` | 0.373 | 0.365 | 0.769 | -0.40 | 0.145 | 0.304 | 0.001 |
| `shared_gedi_min` | `neg_logp_b_per_tok` | 0.199 | 0.200 | 0.629 | -0.82 | 0.019 | 0.188 | 0.001 |
| `shared_dpo_min` | `prob_drop` | 0.199 | 0.201 | 0.614 | -2.48 | 0.088 | 0.147 | 0.000 |
| `shared_dpo_min` | `prob_drop_cal` | 0.316 | 0.301 | 0.669 | -0.43 | 0.113 | 0.260 | 0.000 |
| `shared_dpo_min` | `prob_drop_tok_cal` | 0.182 | 0.161 | 0.609 | -0.21 | 0.046 | 0.175 | 0.000 |
| `shared_dpo_min` | `neg_llr` | 0.315 | 0.299 | 0.669 | -0.38 | 0.113 | 0.268 | 0.000 |
| `shared_dpo_min` | `neg_llr_per_tok` | 0.182 | 0.161 | 0.609 | -0.20 | 0.045 | 0.172 | 0.000 |
| `shared_dpo_min` | `changepoint_llr` | 0.113 | 0.115 | 0.547 | -2.95 | 0.088 | 0.135 | 0.000 |
| `shared_dpo_min` | `neg_logp_a` | 0.397 | 0.388 | 0.781 | -0.34 | 0.134 | 0.294 | 0.000 |
| `shared_dpo_min` | `neg_logp_a_per_tok` | 0.209 | 0.207 | 0.648 | -0.68 | 0.019 | 0.188 | 0.000 |
| `shared_dpo_min` | `neg_logp_b` | 0.386 | 0.377 | 0.776 | -0.34 | 0.140 | 0.302 | 0.000 |
| `shared_dpo_min` | `neg_logp_b_per_tok` | 0.203 | 0.203 | 0.639 | -0.73 | 0.019 | 0.186 | 0.000 |
