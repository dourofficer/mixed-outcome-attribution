---
name: gpu-pool
description: >-
  Simplified Slurm GPU pool manager for CCDS holding named persistent GPU sessions with UNLIMITED walltime + safe 5-day soft rotation, dynamic K<=N slot packing, continuous afterany standby chaining, queue-aware takeover gates, non-hardcoded quota checks, and a built-in PyTorch fallback worker. Use when the user asks to reserve, monitor, rotate, or stop GPUs or queue experiments onto held Slurm GPUs using the simplified gpu-pool skill.
---

# GPU Pool (Simplified Slurm Manager)

Manages named persistent Slurm GPU sessions under `~/.cache/gpu-pool/sessions/<name>/`. Each session defaults to `--time UNLIMITED` (so Slurm never hard-kills an experiment mid-run) with **5-day graceful soft-rotation** (`max(5 days, last active job)`), automatically chains a paired pending standby job (`--dependency=afterany:<job_id>`, `--job-name=experiment_runner`), packs arbitrary `K <= N` GPU experiment scripts onto disjoint cards with unique `MASTER_PORT` values, and runs a built-in silent 1-GPU PyTorch training fallback on every idle GPU.

Files in this skill:
- [gpu_pool.py](./scripts/gpu_pool.py) — single CLI and compute-node controller.
- [runner.sbatch](./scripts/runner.sbatch) — Slurm batch entrypoint (snapshotted into each session dir on `start`/`--rotate`).
- [fallback_train.py](./scripts/fallback_train.py) — built-in 1-GPU synthetic `bf16` PyTorch training fallback (zero downloads, zero disk writes, clean `SIGTERM` exit).

## Built-in takeover safeguards

1. **`UNLIMITED` walltime + `max(5d, last active job)` soft rotation:** After `rotate_after_days` (default `5` days; configurable via `--rotate-after-days`, `0` disables), the controller stops pulling new `queue/` items (leaving them for the standby), waits for all currently running experiments to finish, and hands over cleanly.
2. **GPU-count-aware queue rotation gate:** Right before voluntary soft-rotation exits, the controller checks `squeue -p <partitions> -t PENDING` plus idle GPUs on the current node (`scontrol show node`); it only postpones soft-rotation (retried hourly) if another user has an eligible (`Resources`/`Priority`) pending job with `JobID < our_standby_id` whose GPU request can actually fit into `idle_on_node + freeing_gpus`.
3. **Depth-2 `afterany` standby chaining + periodic health check:** Sessions default to `--standby-depth 2` (`active -> J2 -> J3`), locking in earlier FIFO JobIDs ahead of future requesters; when `J2` takes over, it adopts `J3` cleanly without duplicating and chains `J4` behind `J3`. Every 30 minutes the controller verifies the chain is live (re-chaining if lost), refuses to exit for rotation unless a live `PENDING` standby is confirmed right before exit, and cancels standbys tail-first on `stop`.
4. **Startup quota grace window (30s):** On startup, quota checks retry over 30s before aborting (and run before promoting `jobs.json`), preventing false aborts during brief 1–2s `J1 -> J2` Slurm teardown lag.

## Prerequisites

Load the Slurm module on the CCDS login node before Slurm commands:

```bash
source /etc/profile.d/modules.sh
module load slurm/slurm/24.11
```

## 1. Set your GPU quota & defaults (not hardcoded)

Quota is resolved in order: `--max-quota N` > `GPU_QUOTA` env var > `~/.cache/gpu-pool/config.json` > Slurm `sacctmgr` auto-detection. Set or update your policy cap anytime with one command (takes effect immediately across all sessions):

```bash
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py config --max-gpus 8
# Optional: customize default walltime, soft-rotation interval, or standby chain depth (defaults: UNLIMITED, 5 days, depth 2)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py config --default-time UNLIMITED --rotate-after-days 5 --standby-depth 2
```

## 2. Start (or reuse) one or more named sessions

Built-in silent PyTorch fallback, `UNLIMITED` walltime + 5-day graceful soft rotation, and continuous standby chaining (`A -> B -> C`) are enabled by default. Multiple concurrent sessions work natively via `--name` without clobbering each other:

```bash
# Dry-run check first (no Slurm call)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name node06 --gpus 4 --model H100 --partition PH100q --node node06 --dry-run

# Hold 4x H100 (UNLIMITED + 5d soft rotation + auto-chained standby + built-in PyTorch fallback)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name node06 --gpus 4 --model H100 --partition PH100q --node node06

# Hold a second concurrent session on another node/partition (stays within configured quota)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name node07 --gpus 3 --model H100 --partition NH100q --node node07

# Quick 1x A100 40G finite job without a standby
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name eval1 --gpus 1 --partition NA10040q --days 1 --no-standby
```

## 3. Queue `K <= N` GPU experiments

Only the `K` fallback workers on the assigned GPUs are preempted via `SIGTERM`; leftover `N - K` GPUs stay uninterrupted. For campaign runs (not smoke tests), present run cards and wait for researcher approval per `AGENTS.md` before queuing.

```bash
# Queue a 2-GPU run onto session "node06"
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py add \
  --name node06 --gpus 2 --label "c009-exp15" \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/scripts/experiments/<campaign>/<name>/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution

# Queue a 1-GPU smoke check without interrupting other GPUs
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py add \
  --name node07 --gpus 1 --label "smoke" --env SMOKE=1 \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/scripts/experiments/<campaign>/<name>/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution
```

## 4. Monitor, switch fallback, rotate, or stop

```bash
# Show ALL sessions plus aggregate RUNNING GPUs vs quota (or pass a session name)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py status
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py status node06

# Tail latest active experiment log or controller Slurm log
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py logs node07 --tail 60
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py logs node07 --controller --tail 60

# Switch fallback (built-in PyTorch is default; swap to custom script or disable)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py fallback node06 --script /abs/path/to/custom.sh --cwd /abs/cwd
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py fallback node06 --clear
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py fallback node06   # restore built-in PyTorch

# Top up an existing session's standby chain to depth 2 (and stage updated scripts for upcoming standbys)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py chain node06 --depth 2

# Rotate gracefully to standby on your own terms (finishes active runs, leaves queue/ for standby)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py stop node06 --rotate
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py stop node06 --rotate --time UNLIMITED --rotate-after-days 5

# Drain permanently (finishes active + queued items then releases GPUs), or stop immediately
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py stop node06 --drain
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py stop node06
```

## Verification checklist

1. Run `status` and confirm `GPU Quota: <running> RUNNING / <max>`, `Active: <id> (RUNNING)`, `Standby: <id> (PENDING Dependency)`, `soft_rotate=5d`, and `fb_gpus` covers all idle GPUs.
2. Never run heavy Python or `pytest` on `ccdsAAI`; offload CPU tests to a compute node (`srun --jobid=<id> --overlap --ntasks=1 --cpus-per-task=2 --gres=gpu:0 ...`) or `ssh node21`.
3. Before recording any experiment result, verify `result.json` has `exit_code: 0` AND verify the experiment's own `.done` marker and output artifacts.
