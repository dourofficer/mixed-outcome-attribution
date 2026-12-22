---
name: gpu-pool
description: >-
  Simplified Slurm GPU pool manager for CCDS holding named persistent GPU sessions with dynamic K<=N slot packing, continuous afterany standby chaining, non-hardcoded quota checks, and a built-in PyTorch fallback worker. Use when the user asks to reserve, monitor, rotate, or stop GPUs or queue experiments onto held Slurm GPUs using the simplified gpu-pool skill.
---

# GPU Pool (Simplified Slurm Manager)

Manages named persistent Slurm GPU sessions under `~/.cache/gpu-pool/sessions/<name>/`. Each session holds `N` GPUs (default `5-00:00:00`), automatically chains a paired pending standby job (`--dependency=afterany:<job_id>`), packs arbitrary `K <= N` GPU experiment scripts onto disjoint cards with unique `MASTER_PORT` values, and runs a built-in silent 1-GPU PyTorch training fallback on every idle GPU.

Files in this skill:
- [gpu_pool.py](./scripts/gpu_pool.py) — single CLI and compute-node controller.
- [runner.sbatch](./scripts/runner.sbatch) — Slurm batch entrypoint (snapshotted into each session dir on `start`).
- [fallback_train.py](./scripts/fallback_train.py) — built-in 1-GPU synthetic `bf16` PyTorch training fallback (zero downloads, zero disk writes, clean `SIGTERM` exit).

## Prerequisites

Load the Slurm module on the CCDS login node before Slurm commands:

```bash
source /etc/profile.d/modules.sh
module load slurm/slurm/24.11
```

## 1. Set your GPU quota (not hardcoded)

Quota is resolved in order: `--max-quota N` > `GPU_QUOTA` env var > `~/.cache/gpu-pool/config.json` > Slurm `sacctmgr` auto-detection. Set or update your policy cap anytime with one command (takes effect immediately across all sessions):

```bash
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py config --max-gpus 8
```

## 2. Start (or reuse) one or more named sessions

Built-in silent PyTorch fallback and continuous standby chaining (`A -> B -> C`) are enabled by default. Multiple concurrent sessions work natively via `--name` without clobbering each other:

```bash
# Dry-run check first (no Slurm call)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name h100 --gpus 4 --model H100 --dry-run

# Hold 4x H100 (5 days + auto-chained standby + built-in PyTorch fallback)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name h100 --gpus 4 --model H100

# Hold a second concurrent session on another partition/node (stays within configured quota)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name h100_b --gpus 4 --partition PH100q,NH100q

# Quick 1x A100 40G job without a standby
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name eval1 --gpus 1 --partition NA10040q --days 1 --no-standby
```

## 3. Queue `K <= N` GPU experiments

Only the `K` fallback workers on the assigned GPUs are preempted via `SIGTERM`; leftover `N - K` GPUs stay uninterrupted. For campaign runs (not smoke tests), present run cards and wait for researcher approval per `AGENTS.md` before queuing.

```bash
# Queue a 2-GPU run onto session "h100"
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py add \
  --name h100 --gpus 2 --label "c009-exp13" \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/scripts/experiments/<campaign>/<name>/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution

# Queue a 1-GPU smoke check without interrupting other GPUs
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py add \
  --name h100 --gpus 1 --label "smoke" --env SMOKE=1 \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/scripts/experiments/<campaign>/<name>/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution
```

## 4. Monitor, switch fallback, rotate, or stop

```bash
# Show ALL sessions plus aggregate RUNNING GPUs vs quota (or pass a session name)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py status
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py status h100

# Tail latest active experiment log or controller Slurm log
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py logs h100 --tail 60
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py logs h100 --controller --tail 60

# Switch fallback (built-in PyTorch is default; swap to custom script or disable)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py fallback h100 --script /abs/path/to/custom.sh --cwd /abs/cwd
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py fallback h100 --clear
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py fallback h100   # restore built-in PyTorch

# Rotate cleanly to standby (optionally updating --gpus/--partition/--time)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py stop h100 --rotate
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py stop h100 --rotate --partition PH100q,NH100q --days 5

# Drain after active/queued items finish, or stop immediately (cancels standby first by default)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py stop h100 --drain
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py stop h100
```

## Verification checklist

1. Run `status` and confirm `GPU Quota: <running> RUNNING / <max>`, `Active: <id> (RUNNING/PENDING)`, `Standby: <id> (PENDING Dependency)`, and `fb_gpus` covers all idle GPUs.
2. Never run heavy Python or `pytest` on `ccdsAAI`; offload CPU tests to a compute node (`srun --jobid=<id> --overlap --ntasks=1 --cpus-per-task=2 --gres=gpu:0 ...`) or `ssh node21`.
3. Before recording any experiment result, verify `result.json` has `exit_code: 0` AND verify the experiment's own `.done` marker and output artifacts.
