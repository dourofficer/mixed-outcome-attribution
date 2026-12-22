# `mil_aggregator_and_mixed_sweep` (C009 Exp 4 — Wave 3)

Holding the winning pure-agentic data curation (Exp 2) and winning step embedding / token pooling strategy (Exp 3) fixed, ablates:

1. **Symmetric MIL Aggregators & ABMIL:**
   - Full Length-Invariant Soft-Min ($\kappa \in \{0.5, 2.0\}$, compared against $\kappa = 1.0$ anchor from Exp 3)
   - Symmetric Bottom-$k$ Soft-Min ($k \in \{3, 5\}$, $\kappa = 1.0$)
   - Symmetric Bottom-$k$ Mean ($k = 3$)
   - Gated ABMIL (`abmil_gated`, Ilse et al. 2018, trained end-to-end with LoRA; evaluates both additive step logits $z_t$ and attention readouts `abmil_attn` / `abmil_attn_err`)
2. **Intuitive Mixed-Task Sibling Pair Objectives:**
   - Same-task Pairwise Bradley-Terry sibling loss $\mathcal{L}_{\text{BCE}} + \lambda\,\mathrm{BCE}(S(x^+) - S(x^-), 1)$ for $\lambda \in \{0.5, 1.0\}$ (cancels between-task difficulty variance directly on mixed-outcome tasks).

Runs as two 4×1-H100 parallel waves on `node07` (`ARM_NAME=<arm>`), then `EVAL_ONLY=1` builds unified fair `results.json` and `summary.md`.
