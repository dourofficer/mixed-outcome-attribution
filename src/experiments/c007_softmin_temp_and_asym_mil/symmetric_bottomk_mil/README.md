# `symmetric_bottomk_mil` (C007 Extension)

Trains 6 symmetric Bottom-$k$ MIL arms (Mixed curation only, `Qwen/Qwen3.5-9B` bf16 LoRA on `10,000` clean ActPRM traces, `seed=20261209`):

- **Symmetric Bottom-$k$ Mean** ($k \in \{2, 3, 5\}$): averages the $k_{\text{eff}} = \min(k, T)$ lowest step logits identically for $y=1$, $y=0$, and test-time evaluation.
- **Symmetric Bottom-$k$ Soft-Min ($\kappa=1.0$)** ($k \in \{2, 3, 5\}$): applies length-invariant Soft-Min ($\kappa=1.0$) over the $k_{\text{eff}} = \min(k, T)$ lowest step logits identically for $y=1$, $y=0$, and test-time evaluation.

Run:

```bash
SMOKE=1 bash scripts/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/script.sh
bash scripts/experiments/c007_softmin_temp_and_asym_mil/symmetric_bottomk_mil/script.sh
```
