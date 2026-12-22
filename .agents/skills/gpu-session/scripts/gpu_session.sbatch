#!/bin/bash
#SBATCH --job-name=experiment_runner
#SBATCH --time=5-00:00:00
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
echo "=== [gpu-session] Starting controller ==="
echo "Date:     $(date -Iseconds)"
echo "Host:     $(hostname)"
echo "Job ID:   ${SLURM_JOB_ID:-unknown}"
echo "Session:  $SESSION_DIR"
echo "TimeLim:  ${SESSION_TIME_LIMIT:-5-00:00:00}"
echo "Standby:  ${SESSION_IS_STANDBY:-0} (chain=${SESSION_STANDBY_ENABLED:-1})"
echo "GPUs:     ${CUDA_VISIBLE_DEVICES:-unset} (requested ${SESSION_GPU_COUNT:-?} x ${SESSION_GPU_MODEL:-?})"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L || true
fi

exec python3 "$SESSION_DIR/experiment_runner.py" run "$SESSION_DIR"
