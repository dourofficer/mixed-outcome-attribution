# `factorised_v2`

Tests the fixed factorised survival and progress model (`V_t = S_t * R_t` with `R_T = 1`) on the validation splits of VersaPRM and PRM800K, addressing the implementation flaws found in the audit of `factorised_survival`:

- **Prompt anchoring (`anchor_prompt=True`):** includes `t = 0` (`V_0 = R_0 = sigmoid(z_0)`) in the prefix NLL average so `R_0` cannot collapse to zero and let the progress head absorb prefix supervision without firing hazard.
- **Outcome-level class balancing (`balance_outcomes`, ablated `false` vs `true`):** inverse-frequency outcome weights computed strictly from `train_mc` binary outcomes `y` (normalised to mean 1) so PRM800K's 90.3% failure imbalance does not depress `R_0` and starve early hazard.
- **Hazard sparsity (`lam_sparse = 0.05`):** restores the regulariser of C001's `M3-StepMLP` and sweeps prefix weights up to `0.8` and `1.0`.
- **Common terminal NLL and full reference diagnostics:** every setting (including two plain-PS balanced ablations and both retrained C001 references) logs a population-calibrated `val_terminal_nll` and `label_free` diagnostics for `label_free_selection`.

Run with `bash scripts/experiments/c002_single_survival_scorer/factorised_v2/script.sh` (or `SMOKE=1` for a quick rehearsal into `smoke/`).
