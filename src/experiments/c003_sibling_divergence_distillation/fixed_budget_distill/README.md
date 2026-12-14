# `fixed_budget_distill`

Fair fixed-rollout-budget comparison of `k1_single` (all failures + true `K=1` budgets) vs `hybrid` (`sibling1` on mixed tasks + `k1_single` on always-fail $\hat{p}_i=0$ tasks) on PRM800K and ActPRM, including the exact `24k×1` vs `12k×2` (24,000 rollouts) ActPRM test and `1500×1` vs `~270×5.5` (1,500 rollouts) PRM800K test.
