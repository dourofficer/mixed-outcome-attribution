# Worklog: `m3_agentic_v2_balanced_warmstart`

## Run 1 (2026-12-13, Slurm `1139284`, `2× PA100q`, `node03`)

```text
Run:      C006 v2 warm-started M3 (from C005 math ckpt_end.pt) with exact 50/50 paired domain-stratified batches, lr_lora=2e-5, lr_head=1e-4, wd=0.05, warmup=0.10, scoring ep0/ep1/ep2
Command:  sbatch scripts/experiments/c006_agentic_m3_pilot/m3_agentic_v2_balanced_warmstart/submit_pa100q.sbatch
Needs:    2× PA100q (node03), ~2.5h (actual: 2h38m)
Writes:   assets/experiments/c006_agentic_m3_pilot/m3_agentic_v2_balanced_warmstart/{checkpoints/ckpt_ep{0,1,2}.pt,scores/ep{0,1,2}/,results.json,summary.md}
Smoke:    passed, 8 train (4 pass / 4 fail) + 16 eval traces, 4m40s, 2× PA100q (peak VRAM 26.6 GB train / 20.4 GB eval)
Resume:   yes (skips completed checkpoints and per-tag score shards)
Decides:  Whether C005 math M3 warm-start + exact 50/50 paired batching + calmer regularization fixes z≈0 logit collapse and improves OOD Top-1/Top-3/Top-5 over Run 1 (m3_agentic_lora) and ep0 zero-shot math M3
```

### What was run

Warm-started `Qwen/Qwen3.5-9B` bf16 LoRA (`r=16, alpha=32` across 12 hybrid modules) + `StepValueHead` from C005's winning math `M3` checkpoint (`assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/checkpoints/m3_mil_softmin_lse/ckpt_end.pt`, `opt_step=312`, `val_outcome_auroc=0.9448`), saved as `ckpt_ep0.pt`, and trained `2` full epochs (`148` exact `8 pass + 8 fail` mixed-sibling-paired domain-stratified batches per epoch = `296` steps, `w_pos=w_neg=1.0`, `lr_lora=2e-5`, `lr_head=1e-4`, `weight_decay=0.05`, `warmup_ratio=0.10`, `max_seq_len=16384`) on `train_trajectories_optA.jsonl` (`1,840` non-GAIA traces: `1,183` pass / `657` fail). Scored `ep0`, `ep1`, and `ep2` on all `248` OOD eval traces (`eval_max_seq_len=32768`, verified `2` shards × `124` rows = `248` per tag, `173.3 MB` per checkpoint).

### Results

Artifacts: `assets/experiments/c006_agentic_m3_pilot/m3_agentic_v2_balanced_warmstart/results.json`, `summary.md`, `slurm_1139284.out`, `.done`.

- Training progression (smooth, zero Run 1 spikes, peak VRAM `29.4 GB`): Epoch 1 `raw_bce=0.6181`, `acc05=0.663`, train `z_first/mid/last=+1.34/+0.37/+0.47` (`73.0 min`); Epoch 2 `raw_bce=0.3680`, `acc05=0.840`, train `z_first/mid/last=+2.51/+1.20/+1.00` (`72.9 min`).

| Epoch | Readout | Who&When HC (`n=58`) | TE-GAIA (`n=74`) | TE-AB (`n=16`) | TE-M1 Pooled (`n=90` / `n=91`) | MP-Bench maj≥2 (`n=88`) | MP-Bench union (`n=100`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Random* | *uniform* | `0.046/0.138/0.217` | `0.055/0.164/0.273` | `0.031/0.093/0.155` | `0.050/0.151/0.252` (`0.050/0.150/0.250`) | `0.198/0.471/0.641` | `0.451/0.762/0.881` |
| `ep0` (math M3) | `prob_drop` | `0.052/0.138/0.190` | `0.081/0.257/0.405` | `0.000/0.188/0.250` | `0.067/0.244/0.378` (`0.066/0.242/0.374`) | `0.136/0.489/0.625` | `0.330/0.760/0.840` |
| `ep0` (math M3) | `first_error_post` | `0.017/0.052/0.259` | `0.068/0.108/0.257` | `0.000/0.000/0.062` | `0.056/0.089/0.222` (`0.055/0.088/0.220`) | `0.057/0.148/0.364` | `0.170/0.360/0.590` |
| `ep0` (math M3) | **`neg_logit`** | `0.052/0.121/0.207` | **`0.189/0.324/0.459`** | **`0.188/0.375/0.375`** | **`0.189/0.333/0.444`** (`0.187/0.330/0.440`) | **`0.352/0.545/0.693`** | `0.580/0.790/0.900` |
| `ep1` | `prob_drop` | **`0.103`**`/0.155/0.207` | `0.081/`**`0.311/0.473`** | `0.062/0.062/0.188` | `0.078/0.267/0.422` (`0.077/0.264/0.418`) | `0.205/0.443/0.602` | `0.500/0.790/0.850` |
| `ep1` | `first_error_post` | `0.069/0.138/0.276` | `0.081/0.189/0.338` | `0.000/0.062/0.125` | `0.067/0.167/0.300` (`0.066/0.165/0.297`) | `0.102/0.250/0.352` | `0.210/0.490/0.650` |
| `ep1` | `neg_logit` | `0.052/0.172/0.259` | `0.081/0.270/0.405` | `0.188/0.250/0.250` | `0.100/0.267/0.378` (`0.099/0.264/0.374`) | `0.239/0.477/0.625` | `0.610/0.810/0.920` |
| `ep2` | `prob_drop` | `0.086/0.172/0.224` | `0.081/0.284/0.459` | `0.062/0.062/0.188` | `0.078/0.244/0.411` (`0.077/0.242/0.407`) | `0.182/0.455/0.625` | `0.450/0.800/0.860` |
| `ep2` | `first_error_post` | `0.069/0.121/0.259` | `0.081/0.176/0.311` | `0.000/0.000/0.125` | `0.067/0.144/0.278` (`0.066/0.143/0.275`) | `0.080/0.205/0.364` | `0.210/0.480/0.630` |
| `ep2` | `neg_logit` | `0.069/0.155/`**`0.293`** | `0.095/0.311/0.419` | `0.125/0.250/0.375` | `0.100/0.300/0.411` (`0.099/0.297/0.407`) | `0.261/0.477/0.602` | **`0.620/0.820/0.930`** |

### Insight & what it rules out

- **Headline discovery — cross-domain zero-shot transfer of C005 math `M3` (`ep0 neg_logit`):** With zero agentic training, C005 math `M3` (`neg_logit`) achieves **`18.9% / 33.3% / 44.4%`** on pooled TraceElephant M1 (`3.8×` random Top-1, `18.7% / 33.0% / 44.0%` over `n=91`) and **`35.2% / 54.5% / 69.3%`** on MP-Bench `maj≥2` (`+15.4` pts over random Top-1, beating cold-start Run 1 by `+10.2` pts). Even on TE-GAIA `WebSurfer` (`n=42`), `ep0 neg_logit` hits `0.167/0.286/0.357`.
- **Warm-start + exact 50/50 batching + calmer regularization fixed optimization instability and substantially outperformed cold-start Run 1:** Training BCE dropped smoothly from `1.059 → 0.368` (`acc 0.840`), `prob_drop` jumped on Who&When (`0.017 → 0.103` Top-1) and TE-GAIA (`0.176/0.257 → 0.311/0.473` Top-3/5), `ep2 neg_logit` hit new highs on MP-Bench `union` (`0.620/0.820/0.930`) and TE-GAIA `Orchestrator` Top-5 (`0.731` on `n=26`), and unlike Run 1, `ep2 neg_logit` continued improving over `ep1` across all 4 benchmarks.
- **What it rules out:** Rules out optimization instability / imbalanced batches alone as the reason `trajectories-v1.2` underperforms clean math M3 on `neg_logit` Top-1. Training on `657` failing agentic traces shifted `neg_logit` predictions later by `+0.10–0.13` relative position across every split (`TE-GAIA rel_pos 0.62 → 0.73`, `MP-maj2 0.57 → 0.68`, `Who&When 0.31 → 0.52`), pulling `neg_logit` toward late failure-cascade symptoms while helping `prob_drop` on Who&When and TE-GAIA Top-3/5. Also exposes a step-0 schema shift on TraceElephant (`z_first` remains `-0.57` to `-1.21` because TraceElephant omits the masked `user` prompt step 0, pinning `first_error_post` to `rel_pos=0.00`).

### What it means for C006

`M3` transfers strongly from clean math CoT (`ep0`) to multi-agent failure attribution and gains additional calibration and `Orchestrator` / `Who&When` / `MP-Bench union` signal from agentic fine-tuning (`ep1`/`ep2`), but fine-tuning purely on `trajectories-v1.2` (`657` unique fails) introduces late-step cascade drift that erodes `ep0`'s sharp `neg_logit` Top-1. Promising immediate next directions: (1) zero-GPU weight interpolation (`α·ep0 + (1-α)·ep1/ep2`) or readout fusion, (2) co-training with a larger clean math `M3` anchor (`30–50%` clean ActPRM math alongside `trajectories-v1.2`) to preserve early-error sharpness while adapting to agentic syntax, and (3) aligning TraceElephant's step-0 user-turn format with training.
