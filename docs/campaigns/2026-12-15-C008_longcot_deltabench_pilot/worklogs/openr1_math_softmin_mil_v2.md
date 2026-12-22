# Worklog: `openr1_math_softmin_mil_v2`

## 2026-12-16 — Completed 2-epoch run; post-run weight audit caught frozen-LoRA bug (`set_active_adapter` defaulted to `trainable=False`)

```
Run:      Train 1 Qwen3.5-9B LoRA Soft-Min MIL (kappa=1) model on 3,200 100%-Certified-Gold think-only 12k OpenR1-Math traces and evaluate on DeltaBench v1
Command:  bash scripts/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v2/script.sh
Needs:    1x H100 (node07, gpu-session 1140497, GPU 2), ~4.4h
Writes:   assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v2/
Smoke:    passed, 8 train pairs / 8 val / 12 DeltaBench, 1.1 min (66.3s), 1x H100
Resume:   yes, skips finished stages if ckpt_end.pt and final score JSONLs exist
Decides:  None (diagnostic pilot baseline)
```

### What was run

- Passed 1-GPU smoke into [smoke/](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v2/smoke/) (`rc=0`, `66.3s`, item `1797352376617-c008_openr1_math_softmin_mil_v2-smoke-348a21`).
- Ran full 2-epoch (`200` opt steps, `batch_pairs=16`, `lr_lora=5e-5`, `lr_head=5e-4`, `kappa=1.0`, `max_seq_len=12288`) training + 9 evals on 1× H100 (`node07` GPU 2, item `1797352481944-c008_openr1_math_softmin_mil_v2-971e3f`, `rc=0`, `15,988.6s` = `4h26m`, peak VRAM `25.21 GB`).
- Verified all output artifacts: `.train.done`, `.eval.done`, `.done`, [results.json](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v2/results.json), [summary.md](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/assets/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v2/summary.md), `1,236` scored DeltaBench traces and `800` scored pure-Mixed val traces for both `ckpt_best_auroc` (step 100) and `ckpt_end` (step 200).

### Result (actually a frozen-backbone `StepValueHead` linear probe due to `trainable=False` bug)

- **Critical implementation bug discovered during post-run checkpoint audit:** [train_and_eval.py](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/src/experiments/c008_longcot_deltabench_pilot/openr1_math_softmin_mil_v2/train_and_eval.py#L320) called `set_active_adapter(model, "mil")` without `trainable=True`. Because `set_active_adapter` in [gen_ab_lora.py](file:///export/home3/thanhdo/workspace/mixed-outcome-attribution/src/utils/gen_ab_lora.py#L257-L275) defaults to `trainable: bool = False`, every single one of the `496` LoRA tensors had `requires_grad=False`, `lora_params` was empty (`[]`), and all `248` `lora_B` matrices in `ckpt_end.pt` remained identically `0.0000` (vs C007's `softmin_k050_mixed` `lora_B` mean norm `0.1813`). Only `StepValueHead` (`LayerNorm + Linear(4096, 1)`) trained on the frozen `Qwen3.5-9B` backbone.
- **Training & validation dynamics (linear probe only):** `train_loss` stagnated at `0.668–0.692` (`bag_logit_pos=+0.06` vs `bag_logit_neg=-0.08` in Epoch 2); pure-Mixed val (`n=800`) peaked at step 100 (`val_auc=0.5666`, `val_bce=0.6867`, `pos_p=0.499`, `neg_p=0.482`, `pos_step_fp_rate_micro=0.395`) and ended at step 200 (`val_auc=0.5651`, `val_bce=0.6856`, `pos_step_fp_rate_micro=0.356`).
- **DeltaBench v1 (`ckpt_end`, `n=1,236` / `1,173` error traces / `1,108` clean step traces):** `pool_neg_min_z` Overall Macro-F1 `0.147` / Sec@1 `0.118` / Hit@1 `0.146` / Sec-AUROC `0.553` / Step@1 `0.038` (`rel_pos_bias=+0.187`), Math F1 `0.146` / Sec@1 `0.104` / Hit@1 `0.138` / Sec-AUROC `0.579` (vs step-0 random head Math `0.119 / 0.077 / 0.108 / 0.541`, Step@1 `0.013`). Code Sec@1 `0.136`, PCB Sec@1 `0.120`, General Sec@1 `0.116`.
- **Additional failure diagnostics on `val_ckpt_end.jsonl` and `deltabench_ckpt_end.jsonl`:** (1) `prob_drop[0] = 1 - sigmoid(z_0)` averaged `0.730` vs max interior drop `0.321`, winning `99.5%` of traces and collapsing `pool_max_prob_drop` to `Sec@1=0.046` (`bias=-0.426`); dropping step 0 (`pool_max_prob_drop_no0`) or using `pool_max_logit_drop` immediately jumped to Overall F1 `0.169` / Sec@1 `0.129` / Hit@1 `0.168` / Sec-AUROC `0.581–0.583`. (2) At `mean(T)=133.6` steps, `softmin(kappa=1.0)` had `max_w=0.048`, `top5_mass=0.176`, and effective sample size `eff_N=88.4` (nearly uniform mean pooling), whereas `kappa=4.0` gave `eff_N=7.8` and `top5_mass=0.700`. (3) Between-problem correlation `corr(bag_pos, bag_neg)` on the same val problem was `+0.453` (`between-problem std=0.266` vs within-pair gap `+0.079`).

### Insight & what it rules out

- **Rules out frozen-backbone `StepValueHead` linear probing as sufficient for Long-CoT failure attribution:** with LoRA accidentally frozen, a 4,096-dim linear probe barely separates DeepSeek-R1 olympiad passes from fails (`val_auc=0.567`) and drifts late (`corr(z, rel_pos)=-0.222`, penalizing `\boxed{...}` steps by `-0.89` logits).
- **Exposes a silent default-arg footgun in `set_active_adapter(..., trainable=False)`:** every training script MUST pass `trainable=True` explicitly, assert `len(lora_params) > 0`, log `grad_norm_lora` and `grad_norm_head` separately, and verify `lora_B norm > 0` in unit tests and smoke checkpoints.

### What it means for C008

- Do not modify MIL objectives yet before measuring the **true** bug-fixed C005 Soft-Min MIL ($\kappa=1$) LoRA baseline (`openr1_math_softmin_mil_v3`, fixing `trainable=True` and `append_eos=False` only, while keeping the exact same frozen datasets/model/hyperparameters). Once the true LoRA baseline finishes, diagnose its actual failure modes (testing our $\kappa$/$T$-dilution, pairwise-variance, and optimization hypotheses against real LoRA behavior) and iterate cleanly.
