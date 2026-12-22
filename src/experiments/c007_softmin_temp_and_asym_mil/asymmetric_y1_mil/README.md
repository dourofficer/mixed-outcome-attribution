# `asymmetric_y1_mil` (C007)

Tests asymmetric relaxations of the strict "all steps normal" passing-trajectory assumption on `Qwen/Qwen3.5-9B` bf16 LoRA (`10k` clean ActPRM traces, 312 steps, `seed=20261209`, logit-pooled BCE, full 6 mid-epoch + init 4-split evaluations preserved) across both **Mixed** and **Disjoint** curation:

- **Trimmed-$y=1$ Soft-Min ($m \in \{1, 3\}, \kappa=1$):** drops the $m_{\text{eff}} = \min(m, T-1)$ lowest logits on $y=1$ before Soft-Min; standard Soft-Min on $y=0$.
- **Asymmetric Top-$k$ ($y=1$) / Bottom-$k$ ($y=0$) ($k \in \{3, 5\}$):** mean of the $k_{\text{eff}} = \min(k, T)$ highest logits on $y=1$ and lowest logits on $y=0$.

Logs full `first_error_step_v1` metrics alongside passing-trace false-positive rate $P(z_t < 0 \mid y=1)$ and length/terminal error slices.
