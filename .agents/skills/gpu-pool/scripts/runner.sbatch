#!/bin/bash
#SBATCH --job-name=experiment_runner
#SBATCH --signal=B:TERM@30
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
if [ -f /etc/profile.d/modules.sh ]; then
  set +u
  source /etc/profile.d/modules.sh || true
  module load slurm/slurm/24.11 2>/dev/null || true
  set -u
fi

SESSION_DIR="${SESSION_DIR:-$PWD}"
echo "=== [gpu-pool] Starting controller ==="
echo "Date:    $(date -Iseconds)"
echo "Host:    $(hostname)"
echo "Job ID:  ${SLURM_JOB_ID:-unknown}"
echo "Session: $SESSION_DIR"
echo "GPUs:    ${CUDA_VISIBLE_DEVICES:-unset}"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || true

exec python3 "$SESSION_DIR/runner.py" run "$SESSION_DIR"
