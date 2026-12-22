# `iter2_noterm_softmin`

Iteration 2 of the C008 `/goal` improvement loop on fixed `openr1_math_cert_12k_v2` $\to$ `deltabench_v1`.

## Hypothesis & Targeted Change

Post-convergence diagnosis of `iter1_softmin_opt` showed that although fixing optimization raised `val_auc` to `0.651` and tripled the local DeltaBench error dip, the final two answer-summary paragraphs (`offset -2`: `"Therefore, the answer is..."` and `offset -1`: `**Final Answer**\n\boxed{...}`) still created a `-1.6` to `-3.0` logit cliff (`4x` larger separation than interior reasoning steps), pulling DeltaBench `LAST section min_z` to `-2.87` (`34.6-37.0%` last-section predictions vs `11.5%` true).

`iter2_noterm_softmin` keeps the exact converged optimization recipe from `iter1_softmin_opt` and applies **one symmetric algorithmic change**: during training, exclude `t >= T - 2` and any step containing `\boxed{` from the Soft-Min MIL bag pool on both `y=1` and `y=0` traces, forcing BCE gradients into the interior reasoning steps. DeltaBench evaluation scores all steps without masking.
