# `iter1_softmin_opt`

Iteration 1 of the C008 `/goal` improvement loop on fixed `openr1_math_cert_12k_v2` train/val and `deltabench_v1` test.

- Isolates Failure #1 of `openr1_math_softmin_mil_v3` (optimization starvation & under-convergence) while keeping the exact same Length-Invariant Soft-Min MIL ($\kappa=1$) objective:
  1. Decoupled gradient clipping (`clip_grad_norm_` independently on `lora_params` and `head_params`) so `StepValueHead`'s `4–10×` larger grad norm never chokes LoRA.
  2. Calmer `lr_head=2e-4` (keeping `lr_lora=5e-5`) to damp early global bias oscillation.
  3. `batch_pairs=8` × `num_epochs=3` = `600` optimizer steps (`3×` updates vs `v3`'s 200 steps) so training actually converges before cosine LR decays.
