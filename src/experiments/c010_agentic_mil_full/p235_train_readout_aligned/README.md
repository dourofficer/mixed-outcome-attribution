# C010 `p235_train_readout_aligned` — Train–Readout Aligned Single-Stage MIL

Addresses the two quantified bottlenecks diagnosed in `p234_method_design` (`StepAUC = 0.895` TE-Cap / `0.760` WW-AG yet `Top-1 = 24–30%`) under a strictly unified, single-stage, strictly causal `StepValueHead` regime (`0` step labels, unconstrained $z_t$ with zero hard monotonicity assumptions):

1. **Bounded-Depth Soft-Min (`logit_cap=3.0`):** pools $\tilde{z}_t = c\tanh(z_t / c)$ inside Soft-Min ($\kappa=1.0$) so a concluding turn cannot explode to `-6.0` and monopolize `>95%` of Soft-Min gradient.
2. **Interior-Trimmed Shared-Prefix Sibling Contrast (`prefix_fail_trim=1`, `lambda_prefix=0.75`):** crops same-task `(pass, fail)` pairs to $H_{\text{int}} = \max(1, \min(M^+, M^- - 1))$, closing the `~60%` loophole where $M^- \le M^+$ kept the failing trace's concluding turn inside `L_prefix`.
3. **Train–Readout Aligned Drop-MIL (`lambda_drop=0.50`, `lambda_pref_drop=0.50`):** aligns training directly with local probability-drop onset detection via $\hat{D}(\tau) = \sum_t \mathrm{softmax}(\beta d)_t d_t \in (0, 1)$ ($d_t = \max(0, p_{t-1} - p_t)$, $p_{-1} = 1.0$) on both full traces and interior sibling prefixes $[:H_{\text{int}}]$, suppressing false drops on passing traces while sharpening a single decisive onset drop on failing prefixes.

## Arms (Unified across Captain V2.5 and M1 V2.4)

- `cap_intpref_cap_sm10` / `m1_intpref_cap_sm10`: Bounded-Depth Soft-Min (`c=3.0`) + Interior-Trimmed Prefix Contrast (`H_int`, `λ_pref=0.75`).
- `cap_drop_intpref_cap_sm10` / `m1_drop_intpref_cap_sm10`: Same + Train–Readout Aligned Drop-MIL (`λ_drop=0.50` full + `λ_pref_drop=0.50` interior).
