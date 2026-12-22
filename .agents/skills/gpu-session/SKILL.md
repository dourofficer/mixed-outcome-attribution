---
name: gpu-session
description: >-
  Reserve and manage persistent non-interactive Slurm GPU sessions on CCDS (e.g. 4x H100 or 4x A100) with dynamic K<=N GPU slot packing and silent 1-GPU duplicate fallback workers so campaign experiments run without re-queueing. Use when the user asks to reserve GPUs, start/check/rotate/stop a GPU session, configure fallback tasks, or enqueue a campaign experiment script onto reserved GPUs.
---

# GPU Session Manager (CCDS Slurm)

Holds a single non-interactive Slurm batch allocation (`experiment_runner`, default duration **5 days**, `--time 5-00:00:00`) of `N` GPUs paired with one pending standby job (`--dependency=afterany:<job_id>`), and schedules queued campaign `script.sh` runs on arbitrary `K <= N` GPUs inside it while keeping every idle GPU busy with independent silent 1-GPU duplicate fallback workers.

## Cluster rules enforced by this skill

- **Quota:** Max **5 concurrent GPUs** per user (`--max-quota 5`; only raise to `8` after formal pre-deadline approval). Never launch overlapping sessions whose combined `RUNNING` GPUs exceed the quota. The paired pending standby uses `--dependency=afterany:<active_job_id>`, so it never overlaps `RUNNING` GPUs.
- **No interactive shells:** Never use `srun --pty bash`. All GPU work runs as non-interactive batch steps inside `experiment_runner.sbatch`.
- **No heavy head-node load (`ccdsAAI`):** Never run heavy Python, data curation, parquet scans, tokenization, `pytest`, or multiprocessing on `ccdsAAI`. Offload CPU jobs to your active Slurm compute node (`srun --jobid=<job_id> --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:0 ...`), a dedicated `sbatch` CPU job, or `ssh node21`, capping workers gracefully at `≤ 4`. Never manually assign GPUs outside Slurm.
- **No idle GPUs:** Every idle GPU (`N - sum(active K)`) runs an independent 1-GPU silent duplicate fallback worker (stdout/stderr to `/dev/null`, zero files written in the repo, loops indefinitely until preempted). When a `K`-GPU experiment starts, **only** those `K` fallback workers are preempted via `SIGTERM`; the remaining `N - K` GPUs stay uninterrupted.
- **Default 5-day duration + paired pending standby:** Every session defaults to `--time 5-00:00:00` (override with `--days N` or `--time ...`, e.g. `3d`, `12h`, `UNLIMITED`) and automatically submits a matching pending standby job (`afterany:<job_id>`, opt out with `--no-standby`). When the active job finishes its 5 days or is killed, the standby immediately claims resources, promotes `~/.cache/gpu-runs/current`, migrates unstarted queue items and `fallback.json`, and chains the next pending standby.
- **Right-size GPUs:** Use `4x H100` (`PH100q,NH100q`) for multi-GPU LoRA campaigns, and `1x A100 40G` (`--gpus 1 --partition NA10040q`) for quick training-free evals/embeddings. If a node has a sick/exclusive GPU (e.g. `node01` GPU 3 was observed busy/unavailable), pass `--exclude node01`.
- **Campaign governance:** For actual campaign runs (not smoke tests), still present run cards and wait for researcher approval per `AGENTS.md` before enqueuing.

## Prerequisites

On the CCDS login node, load the Slurm module before running any command:

```bash
source /etc/profile.d/modules.sh
module load slurm/slurm/24.11
```

Files in this skill:
- [submit_gpu_session.py](./scripts/submit_gpu_session.py) — reserve or reuse an `N`-GPU session (default `5-00:00:00` walltime + paired pending standby).
- [gpu_session.sbatch](./scripts/gpu_session.sbatch) — deployed as `$S/experiment_runner.sbatch`.
- [gpu_session.py](./scripts/gpu_session.py) — deployed as `$S/experiment_runner.py` (slot-packing controller, standby handoff/chaining, and CLI).
- [c005_m3_sweep.sh](./fallbacks/c005_m3_sweep.sh) — built-in 1-GPU endless silent fallback worker (C005 `M3` Soft-Min MIL on `Qwen3.5-9B`, bounded scratch under `~/.cache/gpu-runs/fallback-work/`).

## Core workflow

### 1. Reserve (or reuse) `N` GPUs with silent 1-GPU fallbacks + paired pending standby

Existing matching `RUNNING`/`PENDING` primary sessions are reused automatically (preferring `RUNNING` over pending standbys), `~/.cache/gpu-runs/current` stays pointed at the active session (never overwritten by the pending standby), and a paired pending standby job (`--dependency=afterany:<job_id>`) is created automatically unless `--no-standby` is passed.

```bash
# Dry-run check first (no Slurm call; shows default time_limit=5-00:00:00 and standby_enabled=true)
python3 .agents/skills/gpu-session/scripts/submit_gpu_session.py --gpus 4 --model H100 --dry-run

# Reserve 4x H100 for 5 days (default) + paired 5-day pending standby with the built-in silent fallback
python3 .agents/skills/gpu-session/scripts/submit_gpu_session.py \
  --gpus 4 --model H100 \
  --fallback-script /export/home3/thanhdo/workspace/mixed-outcome-attribution/.agents/skills/gpu-session/fallbacks/c005_m3_sweep.sh \
  --fallback-cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution

# Custom duration (e.g. --days 3 or --time 12h) or one-off timed test without a standby
python3 .agents/skills/gpu-session/scripts/submit_gpu_session.py \
  --gpus 4 --model A100 --exclude node01 --days 3 \
  --fallback-script /export/home3/thanhdo/workspace/mixed-outcome-attribution/.agents/skills/gpu-session/fallbacks/c005_m3_sweep.sh \
  --fallback-cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution

# Reserve 4x RTX 6000 Ada (node15-16 are Ada 48G; exclude Ampere nodes node08-11)
python3 .agents/skills/gpu-session/scripts/submit_gpu_session.py \
  --gpus 4 --model A6000 --exclude node08,node09,node10,node11 \
  --fallback-script /export/home3/thanhdo/workspace/mixed-outcome-attribution/.agents/skills/gpu-session/fallbacks/c005_m3_sweep.sh \
  --fallback-cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution
```

### 2. Queue campaign experiments on arbitrary `K <= N` GPUs

Every experiment `script.sh` in this repo reads `CUDA_VISIBLE_DEVICES`, sets `UV_NO_SYNC=1`, and writes `.done` markers, so it drops directly into `add`. Pass `--gpus K` (`1 <= K <= N`, default `N`); multiple jobs that fit within `N` run in parallel on disjoint GPUs while fallback workers stay alive on any leftover `N - sum(K)` GPUs. Each `add` also verifies a pending standby job is queued behind the active session and submits one automatically if missing (pass `--no-ensure-standby` to skip).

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

### 3. Monitor status, duration, standby, logs, and fallback

```bash
# Session state, elapsed/limit/remaining time, pending standby status, active K-GPU runs, fallback PIDs, queued items, and warnings
python3 .agents/skills/gpu-session/scripts/gpu_session.py status

# Ensure a pending standby job is attached (useful if compute-node sbatch was unavailable on takeover)
python3 .agents/skills/gpu-session/scripts/gpu_session.py ensure-standby

# Tail active/latest experiment log (or pass --item <id> / --controller)
python3 .agents/skills/gpu-session/scripts/gpu_session.py logs --tail 60

# Attach/change/clear the 1-GPU fallback on a live session (automatically synced to the pending standby)
python3 .agents/skills/gpu-session/scripts/gpu_session.py set-fallback \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/.agents/skills/gpu-session/fallbacks/c005_m3_sweep.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution
python3 .agents/skills/gpu-session/scripts/gpu_session.py clear-fallback
```

### 4. Rotate, drain, or stop cleanly

- **Rotate (zero interruption, zero quota overlap):** Marks the old session `.drain`, reuses the existing pending standby if specs are unchanged (or cancels it and chains a new replacement with `--dependency=afterany:<old_job_id>`), migrates still-queued items and `fallback.json`, and updates `~/.cache/gpu-runs/current`.
  ```bash
  python3 .agents/skills/gpu-session/scripts/gpu_session.py rotate
  # Change GPU count, model, or duration on rotation:
  python3 .agents/skills/gpu-session/scripts/gpu_session.py rotate --gpus 4 --model H100 --days 5
  ```
- **Drain (finish active/queued experiments then release GPUs):** `gpu_session.py drain` (cancels the pending standby first so GPUs are released; pass `--keep-standby` to hand over to the standby after draining).
- **Stop immediately (`scancel`):** `gpu_session.py stop` (cancels the pending standby first, then the active job; pass `--keep-standby` to kill only the active job so the pending standby takes over immediately).
- **Remove a queued item before it starts:** `gpu_session.py cancel-item <item_id>`

## Verification checklist

After submitting a new session:
1. Run `status` and confirm `Slurm: RUNNING` (or `PENDING` while waiting), `limit=5-00:00:00` (or your requested duration), `Standby: <job_id> (Slurm: PENDING Dependency ...)`, and `fallback_gpus` lists all idle GPUs.
2. Verify each finished experiment's `result.json` has `exit_code: 0` AND verify the experiment's own `.done` marker and output artifacts before writing a worklog.
