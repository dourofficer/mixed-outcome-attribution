# C004 ActPRM Generative Two-LoRA Feasibility Pilot Results

## Primary Readout (`prob_drop`: $\hat{V}_{t-1} - \hat{V}_t$)

| Arm | Val Outcome AUROC (raw/tok) | ActPRM Test Step@1 (all / early) | ActPRM Test AUROC-1st | ActPRM $\hat{p}{=}0$ / mixed | PRM800K OOD Step@1 (all / early) | ProcessBench OOD Step@1 (err) | ProcessBench Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mixed_within_task` | 0.547 / 0.542 | 0.189 / 0.192 | 0.534 | 0.183 / 0.228 | 0.158 / 0.162 | 0.211 | 0.047 |
| `pooled_matched` | 0.581 / 0.575 | 0.188 / 0.183 | 0.549 | 0.192 / 0.165 | 0.053 / 0.034 | 0.182 | 0.079 |
| `pooled_full` | 0.636 / 0.621 | 0.200 / 0.198 | 0.579 | 0.198 / 0.214 | 0.114 / 0.112 | 0.173 | 0.089 |

## Diagnostic & Single-Adapter Ablation Table (ActPRM Test / PRM800K OOD / ProcessBench OOD Step@1)

| Arm | Readout | ActPRM All | ActPRM Early | ActPRM AUROC-1st | ActPRM Offset | PRM800K All | ProcessBench Err | PB Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `mixed_within_task` | `prob_drop` | 0.189 | 0.192 | 0.534 | -1.72 | 0.158 | 0.211 | 0.047 |
| `mixed_within_task` | `prob_drop_cal` | 0.231 | 0.224 | 0.544 | -0.61 | 0.175 | 0.240 | 0.048 |
| `mixed_within_task` | `prob_drop_tok_cal` | 0.132 | 0.129 | 0.524 | -0.46 | 0.123 | 0.189 | 0.046 |
| `mixed_within_task` | `neg_llr` | 0.231 | 0.225 | 0.545 | -0.61 | 0.176 | 0.241 | 0.048 |
| `mixed_within_task` | `neg_llr_per_tok` | 0.131 | 0.128 | 0.524 | -0.46 | 0.122 | 0.188 | 0.046 |
| `mixed_within_task` | `changepoint_llr` | 0.107 | 0.096 | 0.523 | -0.94 | 0.107 | 0.153 | 0.045 |
| `mixed_within_task` | `neg_logp_a` | 0.379 | 0.372 | 0.772 | -0.39 | 0.137 | 0.312 | 0.049 |
| `mixed_within_task` | `neg_logp_a_per_tok` | 0.202 | 0.203 | 0.635 | -0.76 | 0.020 | 0.195 | 0.046 |
| `mixed_within_task` | `neg_logp_b` | 0.368 | 0.358 | 0.768 | -0.46 | 0.139 | 0.301 | 0.049 |
| `mixed_within_task` | `neg_logp_b_per_tok` | 0.202 | 0.202 | 0.632 | -0.77 | 0.019 | 0.194 | 0.046 |
| `pooled_matched` | `prob_drop` | 0.188 | 0.183 | 0.549 | -1.81 | 0.053 | 0.182 | 0.079 |
| `pooled_matched` | `prob_drop_cal` | 0.246 | 0.239 | 0.560 | -0.61 | 0.036 | 0.200 | 0.082 |
| `pooled_matched` | `prob_drop_tok_cal` | 0.142 | 0.133 | 0.535 | -0.61 | 0.025 | 0.147 | 0.073 |
| `pooled_matched` | `neg_llr` | 0.244 | 0.237 | 0.560 | -0.57 | 0.036 | 0.200 | 0.082 |
| `pooled_matched` | `neg_llr_per_tok` | 0.141 | 0.133 | 0.535 | -0.59 | 0.025 | 0.147 | 0.073 |
| `pooled_matched` | `changepoint_llr` | 0.111 | 0.102 | 0.525 | -1.55 | 0.084 | 0.144 | 0.073 |
| `pooled_matched` | `neg_logp_a` | 0.386 | 0.377 | 0.775 | -0.41 | 0.146 | 0.309 | 0.091 |
| `pooled_matched` | `neg_logp_a_per_tok` | 0.207 | 0.207 | 0.638 | -0.75 | 0.020 | 0.199 | 0.081 |
| `pooled_matched` | `neg_logp_b` | 0.370 | 0.362 | 0.772 | -0.41 | 0.145 | 0.305 | 0.090 |
| `pooled_matched` | `neg_logp_b_per_tok` | 0.196 | 0.194 | 0.635 | -0.74 | 0.022 | 0.196 | 0.081 |
| `pooled_full` | `prob_drop` | 0.200 | 0.198 | 0.579 | -1.72 | 0.114 | 0.173 | 0.089 |
| `pooled_full` | `prob_drop_cal` | 0.246 | 0.236 | 0.596 | -0.61 | 0.120 | 0.226 | 0.098 |
| `pooled_full` | `prob_drop_tok_cal` | 0.148 | 0.139 | 0.564 | -0.55 | 0.056 | 0.167 | 0.088 |
| `pooled_full` | `neg_llr` | 0.249 | 0.239 | 0.596 | -0.50 | 0.120 | 0.226 | 0.099 |
| `pooled_full` | `neg_llr_per_tok` | 0.148 | 0.139 | 0.563 | -0.51 | 0.054 | 0.166 | 0.088 |
| `pooled_full` | `changepoint_llr` | 0.118 | 0.113 | 0.538 | -1.80 | 0.095 | 0.130 | 0.081 |
| `pooled_full` | `neg_logp_a` | 0.382 | 0.373 | 0.776 | -0.33 | 0.136 | 0.300 | 0.108 |
| `pooled_full` | `neg_logp_a_per_tok` | 0.206 | 0.205 | 0.645 | -0.69 | 0.019 | 0.188 | 0.095 |
| `pooled_full` | `neg_logp_b` | 0.388 | 0.381 | 0.777 | -0.32 | 0.140 | 0.296 | 0.108 |
| `pooled_full` | `neg_logp_b_per_tok` | 0.205 | 0.205 | 0.642 | -0.73 | 0.021 | 0.185 | 0.094 |
