---
name: gpu-session
description: >-
  Reserve and manage persistent non-interactive Slurm GPU sessions on CCDS (e.g. 4x H100 or 4x A100) with dynamic K<=N GPU slot packing and silent 1-GPU duplicate fallback workers so campaign experiments run without re-queueing. Use when the user asks to reserve GPUs, start/check/rotate/stop a GPU session, configure fallback tasks, or enqueue a campaign experiment script onto reserved GPUs.
---

# GPU Session Manager (CCDS Slurm)

Holds a single non-interactive Slurm batch allocation (`experiment_runner`) of `N` GPUs and schedules queued campaign `script.sh` runs on arbitrary `K <= N` GPUs inside it, while keeping every idle GPU busy with independent silent 1-GPU duplicate fallback workers.

## Cluster rules enforced by this skill

- **Quota:** Max **5 concurrent GPUs** per user (`--max-quota 5`; only raise to `8` after formal pre-deadline approval). Never launch overlapping sessions whose combined `RUNNING` GPUs exceed the quota.
- **No interactive shells:** Never use `srun --pty bash`. All GPU work runs as non-interactive batch steps inside `experiment_runner.sbatch`.
- **No idle GPUs:** Every idle GPU (`N - sum(active K)`) runs an independent 1-GPU silent duplicate fallback worker (stdout/stderr to `/dev/null`, zero files written in the repo, loops indefinitely until preempted). When a `K`-GPU experiment starts, **only** those `K` fallback workers are preempted via `SIGTERM`; the remaining `N - K` GPUs stay uninterrupted.
- **Periodic rotation:** Even with `UNLIMITED` time, admins may terminate very old jobs. Periodically run `rotate` between experiments to drain cleanly and chain a fresh session via `--dependency=afterany:<old_job_id>`.
- **Right-size GPUs:** Use `4x H100` (`PH100q,NH100q`) for multi-GPU LoRA campaigns, and `1x A100 40G` (`--gpus 1 --partition NA10040q`) for quick training-free evals/embeddings. If a node has a sick/exclusive GPU (e.g. `node01` GPU 3 was observed busy/unavailable), pass `--exclude node01`.
- **Campaign governance:** For actual campaign runs (not smoke tests), still present run cards and wait for researcher approval per `AGENTS.md` before enqueuing.

## Prerequisites

On the CCDS login node, load the Slurm module before running any command:

```bash
source /etc/profile.d/modules.sh
module load slurm/slurm/24.11
```

Files in this skill:
- [submit_gpu_session.py](./scripts/submit_gpu_session.py) — reserve or reuse an `N`-GPU session.
- [gpu_session.sbatch](./scripts/gpu_session.sbatch) — deployed as `$S/experiment_runner.sbatch`.
- [gpu_session.py](./scripts/gpu_session.py) — deployed as `$S/experiment_runner.py` (slot-packing controller + CLI).
- [c005_m3_sweep.sh](./fallbacks/c005_m3_sweep.sh) — built-in 1-GPU endless silent fallback worker (C005 `M3` Soft-Min MIL on `Qwen3.5-9B`, bounded scratch under `~/.cache/gpu-runs/fallback-work/`).

## Core workflow

### 1. Reserve (or reuse) `N` GPUs with silent 1-GPU duplicate fallbacks

Existing matching `RUNNING`/`PENDING` sessions are reused automatically, and `~/.cache/gpu-runs/current` is updated to point to the active session directory `$S`.

```bash
# Dry-run check first (no Slurm call)
python3 .agents/skills/gpu-session/scripts/submit_gpu_session.py --gpus 4 --model H100 --dry-run

# Reserve 4x H100 with the built-in endless silent 1-GPU C005 fallback
python3 .agents/skills/gpu-session/scripts/submit_gpu_session.py \
  --gpus 4 --model H100 \
  --fallback-script /export/home3/thanhdo/workspace/mixed-outcome-attribution/.agents/skills/gpu-session/fallbacks/c005_m3_sweep.sh \
  --fallback-cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution

# Reserve 4x A100 (optional --exclude node01 or --time 00:30:00 for timed tests)
python3 .agents/skills/gpu-session/scripts/submit_gpu_session.py \
  --gpus 4 --model A100 --exclude node01 \
  --fallback-script /export/home3/thanhdo/workspace/mixed-outcome-attribution/.agents/skills/gpu-session/fallbacks/c005_m3_sweep.sh \
  --fallback-cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution

# Reserve 4x RTX 6000 Ada (node15-16 are Ada 48G; exclude Ampere nodes node08-11)
python3 .agents/skills/gpu-session/scripts/submit_gpu_session.py \
  --gpus 4 --model A6000 --exclude node08,node09,node10,node11 \
  --fallback-script /export/home3/thanhdo/workspace/mixed-outcome-attribution/.agents/skills/gpu-session/fallbacks/c005_m3_sweep.sh \
  --fallback-cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution
```

### 2. Queue campaign experiments on arbitrary `K <= N` GPUs

Every experiment `script.sh` in this repo reads `CUDA_VISIBLE_DEVICES`, sets `UV_NO_SYNC=1`, and writes `.done` markers, so it drops directly into `add`. Pass `--gpus K` (`1 <= K <= N`, default `N`); multiple jobs that fit within `N` run in parallel on disjoint GPUs while fallback workers stay alive on any leftover `N - sum(K)` GPUs.

For new campaign scripts that may run in parallel inside the same Slurm job, inherit the unique port exported by the controller: `MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"`.

```bash
# Run a 4-GPU campaign experiment on all 4 reserved GPUs
python3 .agents/skills/gpu-session/scripts/gpu_session.py add \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/scripts/experiments/<campaign>/<name>/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution \
  --name "<campaign>/<name>" --gpus 4

# Run a 2-GPU experiment on 2 of the 4 GPUs (leftover 2 GPUs keep running silent fallbacks, or fit a 2nd 2-GPU job in parallel)
python3 .agents/skills/gpu-session/scripts/gpu_session.py add \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/scripts/experiments/<campaign>/<name>/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution \
  --name "<campaign>/<name>" --gpus 2

# Run a 1-GPU smoke check without interrupting fallbacks on the other 3 GPUs
python3 .agents/skills/gpu-session/scripts/gpu_session.py add \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/scripts/experiments/<campaign>/<name>/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution \
  --name "<name>-smoke" --env SMOKE=1 --gpus 1
```

You can also use the deployed path syntax directly:

```bash
S="$(readlink -f ~/.cache/gpu-runs/current)"
python3 "$S/experiment_runner.py" add "$S" \
  --script /absolute/path/to/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution --gpus 2
```

### 3. Monitor status, logs, and fallback

```bash
# Session state, Slurm status, active K-GPU runs, per-GPU fallback PIDs, queued items, and warnings
python3 .agents/skills/gpu-session/scripts/gpu_session.py status

# Tail active/latest experiment log (or pass --item <id> / --controller)
python3 .agents/skills/gpu-session/scripts/gpu_session.py logs --tail 60

# Attach/change/clear the 1-GPU fallback on a live session (silent by default; add --debug-log only when debugging)
python3 .agents/skills/gpu-session/scripts/gpu_session.py set-fallback \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/.agents/skills/gpu-session/fallbacks/c005_m3_sweep.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution
python3 .agents/skills/gpu-session/scripts/gpu_session.py clear-fallback
```

### 4. Rotate, drain, or stop cleanly

- **Rotate (zero interruption, zero quota overlap):** Marks the old session `.drain`, chains a fresh replacement via `--dependency=afterany:<old_job_id>`, migrates still-queued items and `fallback.json`, and updates `~/.cache/gpu-runs/current`.
  ```bash
  python3 .agents/skills/gpu-session/scripts/gpu_session.py rotate
  # Change GPU count or model on rotation:
  python3 .agents/skills/gpu-session/scripts/gpu_session.py rotate --gpus 4 --model H100
  ```
- **Drain (finish active/queued experiments then release GPUs):** `gpu_session.py drain`
- **Stop immediately (`scancel`):** `gpu_session.py stop`
- **Remove a queued item before it starts:** `gpu_session.py cancel-item <item_id>`

## Verification checklist

After submitting a new session:
1. Run `status` and confirm `Slurm: RUNNING` (or `PENDING` while waiting) and `fallback_gpus` lists all idle GPUs.
2. Verify each finished experiment's `result.json` has `exit_code: 0` AND verify the experiment's own `.done` marker and output artifacts before writing a worklog.
