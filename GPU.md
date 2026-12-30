# GPU workflow guide (CCDS Slurm)

A concise guide to reserving GPUs, running experiments without re-queuing, and staying compliant with CCDS cluster rules using `gpu-pool`. Full tool reference lives in [`.agents/skills/gpu-pool/SKILL.md`](.agents/skills/gpu-pool/SKILL.md).

## 1. Cluster rules & GPU nodes

Always load Slurm on the login node `ccdsAAI` before running Slurm or `gpu-pool` commands:

```bash
source /etc/profile.d/modules.sh && module load slurm/slurm/24.11
```

- **Quota:** Default CCDS limit is **5 concurrent `RUNNING` GPUs** per user (up to **8** with admin approval; configure via `gpu_pool.py config --max-gpus <N>`). Pending jobs do not count against the running cap.
- **No interactive shells or manual GPUs:** Never run `srun --pty bash` and never assign `CUDA_VISIBLE_DEVICES` outside a Slurm allocation.
- **Keep `ccdsAAI` lightweight:** Never run heavy Python, data processing, or `pytest` on the head node; offload CPU work into your live allocation (`srun --jobid=<id> --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:0 ...`), a CPU `sbatch` job, or `ssh node21`.

| GPU | VRAM | Partitions / Nodes | Best for |
| --- | --- | --- | --- |
| H100 | 80 GB | `PH100q` (`node06`, PCIe), `NH100q` (`node07`, SXM HBM3) | Multi-GPU LoRA training & sweeps |
| A100 80G | 80 GB | `PA10080q` (`node04`), `NA100q` (`node01`, GPU 3 previously flaky) | 80 GB training fallback when H100s are full |
| A100 40G | 40 GB | `PA100q` (`node02`, `node03`, `node05`), `NA10040q` (`node13`) | Quick training-free evals & embeddings |
| RTX 6000 Ada / A6000 | 48 GB | `RTXA6Kq` (`node15`, `node16` Ada; `node08–11` Ampere) | Fast backup pool / lightweight inference & dev |

## 2. How `gpu-pool` works

1. **Named persistent pools (no monitoring needed):** `gpu_pool.py start --name <pool>` submits a non-interactive Slurm batch controller (`experiment_runner`) under `~/.cache/gpu-pool/sessions/<pool>/`. Once submitted, the controller runs autonomously on the compute node—you do not need to keep any login-node shell or `tmux` session open.
2. **`UNLIMITED` walltime + safe 5-day soft rotation:** Pools default to `--time UNLIMITED` (so Slurm never hard-kills an active experiment mid-run) with automatic 5-day graceful soft-rotation (`max(5 days, last active job)`). Right before rotating, the controller verifies a live standby exists and checks `squeue` + node idle GPUs (`scontrol show node`), postponing voluntary rotation if an older competing pending job could fit into the freed GPUs.
3. **Depth-2 `afterany` standby chaining:** By default each pool maintains two chained pending standbys (`active -> J2 -> J3`, `--standby-depth 2`), locking in earlier FIFO JobIDs ahead of future requesters. When `J2` starts on the compute node, it checks quota with a 30s teardown grace window, adopts `J3` cleanly, and chains `J4` behind `J3`.
4. **Dynamic `K <= N` slot packing + built-in PyTorch fallback:** Idle GPUs run a built-in silent 1-GPU PyTorch fallback (`fallback_train.py`, zero downloads/disk writes). Enqueuing a `K`-GPU experiment preempts only `K` fallback workers while the other `N - K` GPUs keep running fallbacks or another experiment in parallel with distinct `MASTER_PORT`s.

## 3. Common commands

### One-time configuration (quota & defaults)

```bash
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py config --max-gpus 8 --default-time UNLIMITED --rotate-after-days 5 --standby-depth 2
```

### Start one or more named pools

```bash
# Dry-run check first (no Slurm call)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name node06 --gpus 4 --model H100 --partition PH100q --node node06 --dry-run

# Hold 4x H100 on node06 and 3x H100 on node07 concurrently (within 8-GPU quota)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name node06 --gpus 4 --model H100 --partition PH100q --node node06
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name node07 --gpus 3 --model H100 --partition NH100q --node node07

# Quick finite 1-GPU job without a standby
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py start --name eval1 --gpus 1 --partition NA10040q --days 1 --no-standby
```

### Enqueue experiments & smoke runs

```bash
# Full experiment on K <= N GPUs
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py add \
  --name node06 --gpus 4 --label "<campaign>-<name>" \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/scripts/experiments/<campaign>/<name>/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution

# 1-GPU smoke run (leaves the other N - 1 GPUs uninterrupted)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py add \
  --name node07 --gpus 1 --label "<name>-smoke" --env SMOKE=1 \
  --script /export/home3/thanhdo/workspace/mixed-outcome-attribution/scripts/experiments/<campaign>/<name>/script.sh \
  --cwd /export/home3/thanhdo/workspace/mixed-outcome-attribution
```

### Monitor status, logs, and fallback

```bash
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py status
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py status node06
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py logs node06 --tail 60
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py logs node06 --controller --tail 40

# Swap or disable fallback (built-in PyTorch is the default)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py fallback node06 --script /abs/path/to/custom.sh --cwd /abs/cwd
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py fallback node06 --clear
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py fallback node06
```

### Chain, rotate, drain, or release GPUs

```bash
# Top up an existing pool's standby chain to depth 2 (and stage updated controller scripts)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py chain node06 --depth 2

# Rotate gracefully on your own terms (finishes active runs, keeps queue/ for standby)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py stop node06 --rotate

# Finish active + queued experiments, then release GPUs (cancels standbys tail-first)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py stop node06 --drain

# Release everything immediately (cancels standbys tail-first, then active job)
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py stop node06

# Remove an unstarted queued item
python3 .agents/skills/gpu-pool/scripts/gpu_pool.py cancel-item <item_id> --name node06
```

### Run CPU-only `pytest` or prep inside a live allocation

```bash
srun --jobid=<active_job_id> --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:0 \
  env UV_NO_SYNC=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest -q
```

## 4. Experiment script checklist

- Set `UV_NO_SYNC=1` (prevents `flash-attn` reinstall races across parallel runs) and inherit `MASTER_PORT="${MASTER_PORT:-$((29500 + ($$ % 900)))}"` so concurrent multi-GPU runs inside one pool never collide on ports.
- Respect `CUDA_VISIBLE_DEVICES`, support `SMOKE=1`, skip completed shards on resume, and write `.done` / `.failed` markers.
- Present run cards and get researcher approval before enqueuing full campaign experiments (see [`MANUAL.md`](MANUAL.md) and [`AGENTS.md`](AGENTS.md)); `SMOKE=1` runs need no approval.
