# gate1b_ablation

Rigorous Gate-1b step-matched, multi-seed, and component ablation on PRM800K (`8,301` train traces, `2,851` mixed pairs, 1-epoch cosine schedule = 259 steps, matched checkpoints saved at steps `129`, `258`, and label-free `best_val`):
- **Core 3-seed step-matched comparison (`20261209`, `20261210`, `20261211`):** `pooled_survival` vs. `divergence_aligned`.
- **Component ablation (seed `20261209`):** `match_anchor_only` ($\gamma_{\text{div}}=0, \lambda_{\text{anchor}}=0.25$) vs. `div_steer_only` ($\gamma_{\text{div}}=1.5, \lambda_{\text{anchor}}=0.0$).
