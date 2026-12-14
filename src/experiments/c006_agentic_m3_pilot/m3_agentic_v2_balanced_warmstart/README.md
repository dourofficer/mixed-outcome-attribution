# C006 `m3_agentic_v2_balanced_warmstart`: Warm-Started Balanced-Batch M3 on Multi-Agent Trajectories

Tests whether fixing the three optimization and initialization bottlenecks diagnosed in Run 1 (`m3_agentic_lora`)—warm-starting from C005 math `M3` (`ckpt_end.pt`), enforcing exact 50/50 pass/fail mixed-sibling-paired domain-stratified batches (`8 pass + 8 fail`, `w_pos=w_neg=1.0`), and calmer regularization (`lr_lora=2e-5`, `lr_head=1e-4`, `weight_decay=0.05`, `warmup_ratio=0.10`)—fixes `z≈0` logit collapse (`first_error_post`) and improves zero-shot OOD Top-1 / Top-3 / Top-5 failure localization across `ep0` (zero-shot math M3), `ep1`, and `ep2`.

## Pipeline

1. `train.py`: Loads `Qwen/Qwen3.5-9B` bf16 (`lm_head` dropped, gradient checkpointing, LoRA `r=16, alpha=32` across 12 hybrid modules) + `StepValueHead`, warm-starts weights from C005 math `M3` (`assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/checkpoints/m3_mil_softmin_lse/ckpt_end.pt`), saves `ckpt_ep0.pt`, and trains `2` full epochs (`148` exact `8 pass + 8 fail` steps/epoch = `296` steps) saving `ckpt_ep1.pt` and `ckpt_ep2.pt`.
2. `score.py`: Scores `ckpt_ep0.pt`, `ckpt_ep1.pt`, and `ckpt_ep2.pt` sharded across GPUs on all 4 OOD benchmarks (`eval_max_seq_len=32768`).
3. `evaluate.py`: Computes Top-1 / Top-3 / Top-5 accuracy (`Hit@k` any-hit on MP-Bench) across `prob_drop`, `first_error_post`, and `neg_logit` for `ep0`, `ep1`, and `ep2`, plus logit-profile and per-mistake-agent diagnostics.

## Run

```bash
SMOKE=1 bash scripts/experiments/c006_agentic_m3_pilot/m3_agentic_v2_balanced_warmstart/script.sh
sbatch scripts/experiments/c006_agentic_m3_pilot/m3_agentic_v2_balanced_warmstart/submit_pa100q.sbatch
```
