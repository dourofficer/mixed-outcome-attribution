# GPU workflow guide (CCDS Slurm)

A concise guide to reserving GPUs, running experiments without re-queuing, and staying compliant with CCDS cluster rules. Full tool reference lives in [`.agents/skills/gpu-session/SKILL.md`](.agents/skills/gpu-session/SKILL.md).

## 1. Cluster rules & GPU nodes

Always load Slurm on the login node `ccdsAAI` before running Slurm or session commands:

```bash
source /etc/profile.d/modules.sh && module load slurm/slurm/24.11
```

- **Quota:** Max **5 concurrent `RUNNING` GPUs** per user (8 only with pre-deadline email approval). Pending jobs do not count against the 5-GPU cap.
- **No interactive shells or manual GPUs:** Never run `srun --pty bash` and never assign `CUDA_VISIBLE_DEVICES` outside a Slurm allocation.
- **Keep `ccdsAAI` lightweight:** Never run heavy Python, data processing, or `pytest` on the head node; offload CPU work into your live allocation (`srun --jobid=<id> --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:0 ...`), a CPU `sbatch` job, or `ssh node21`.

| GPU | VRAM | Partitions / Nodes | Best for |
| --- | --- | --- | --- |
| H100 | 80 GB | `PH100q` (`node06`), `NH100q` (`node07`) | Multi-GPU LoRA training & sweeps |
| A100 80G | 80 GB | `PA10080q` (`node04`), `NA100q` (`node01`, GPU 3 previously flaky) | Training fallback when H100s are full |
| A100 40G | 40 GB | `PA100q` (`node02`, `node03`, `node05`), `NA10040q` (`node13`) | Quick training-free evals & embeddings |
| RTX 6000 Ada | 48 GB | `RTXA6Kq` (`node15`, `node16`; `node08–11` are Ampere) | Lightweight inference / dev |

## 2. How the `gpu-session` workflow works

1. **One persistent `N`-GPU session (5-day default):** A single non-interactive batch job (`experiment_runner`, `--time 5-00:00:00`) holds `N` GPUs and is linked at `~/.cache/gpu-runs/current`.
2. **Paired pending standby:** Submitting a session automatically queues one matching pending standby job (`--dependency=afterany:<job_id>`). When the active job reaches its time limit or is killed (`stop --keep-standby`), the standby immediately claims resources, updates `current`, migrates unstarted queue items and fallback settings, and chains the next standby.
3. **Dynamic `K <= N` slot packing + silent 1-GPU fallbacks:** Idle GPUs run independent silent 1-GPU fallback workers (`c005_m3_sweep.sh`, writing only to `~/.cache/gpu-runs/fallback-work/`). Enqueuing a `K`-GPU experiment preempts only `K` fallback workers while the other `N - K` GPUs keep running fallbacks or another experiment in parallel.

## 3. Common commands

### Reserve GPUs (active + paired pending standby)

```bash
# Reserve 4x H100 for 5 days (default) with silent 1-GPU fallbacks + paired pending standby
python3 .agents/skills/gpu-session/scripts/submit_gpu_session.py \
  --gpus 4 --model H100 \
  --fallback-script /export/home3/thanhdo/workspace/mixed-outcome-attribution/.agents/skills/gpu-session/fallbacks/c005_m3_sweep.sh \
  --fallback-cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution

# Pin to a specific node or custom duration (e.g. --node node07, --days 3, --time 12h; add --dry-run to inspect first)
python3 .agents/skills/gpu-session/scripts/submit_gpu_session.py \
  --gpus 4 --model H100 --node node07 --days 5 \
  --fallback-script /export/home3/thanhdo/workspace/mixed-outcome-attribution/.agents/skills/gpu-session/fallbacks/c005_m3_sweep.sh \
  --fallback-cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution
```

### Enqueue experiments & smoke runs

```bash
# Full experiment on K <= N GPUs (automatically ensures a pending standby is queued)
python3 .agents/skills/gpu-session/scripts/gpu_session.py add \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/scripts/experiments/<campaign>/<name>/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution \
  --name "<campaign>/<name>" --gpus 4

# 1-GPU smoke run (leaves the other N - 1 GPUs uninterrupted)
python3 .agents/skills/gpu-session/scripts/gpu_session.py add \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/scripts/experiments/<campaign>/<name>/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution \
  --name "<name>-smoke" --env SMOKE=1 --gpus 1
```

### Monitor status, time remaining, and logs

```bash
python3 .agents/skills/gpu-session/scripts/gpu_session.py status
python3 .agents/skills/gpu-session/scripts/gpu_session.py logs --tail 60
python3 .agents/skills/gpu-session/scripts/gpu_session.py logs --controller --tail 30
```

### Rotate, drain, or release GPUs

```bash
# Release everything immediately (cancels pending standby first, then active job)
python3 .agents/skills/gpu-session/scripts/gpu_session.py stop

# Hand over immediately to the pending standby (kills active job only)
python3 .agents/skills/gpu-session/scripts/gpu_session.py stop --keep-standby

# Finish running/queued experiments, then release GPUs (add --keep-standby to hand over instead)
python3 .agents/skills/gpu-session/scripts/gpu_session.py drain

# Rotate to a fresh allocation or change specs (e.g. model/count/days) with zero quota overlap
python3 .agents/skills/gpu-session/scripts/gpu_session.py rotate --gpus 4 --model H100 --days 5

# Remove a queued item before it starts, or re-attach a missing standby
python3 .agents/skills/gpu-session/scripts/gpu_session.py cancel-item <item_id>
python3 .agents/skills/gpu-session/scripts/gpu_session.py ensure-standby
```

### Run CPU-only `pytest` or prep inside the live allocation

```bash
srun --jobid=<active_job_id> --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:0 \
  env UV_NO_SYNC=1 OMP_NUM_THREADS=1 uv run pytest -q
```

## 4. Experiment script checklist

- Set `UV_NO_SYNC=1` (prevents `flash-attn` reinstall races across parallel runs) and inherit `MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"` so concurrent multi-GPU runs inside one session never collide on ports.
- Respect `CUDA_VISIBLE_DEVICES`, support `SMOKE=1`, skip completed shards on resume, and write `.done` / `.failed` markers.
- Present run cards and get researcher approval before enqueuing full campaign experiments (see [`MANUAL.md`](MANUAL.md) and [`AGENTS.md`](AGENTS.md)); `SMOKE=1` runs need no approval.
