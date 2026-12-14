#!/bin/bash
#SBATCH -J c006_m3_v2
#SBATCH -p RTXA6Kq
#SBATCH --gres=gpu:2
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH -o assets/experiments/c006_agentic_m3_pilot/m3_agentic_v2_balanced_warmstart/slurm_%j.out

set -euo pipefail
module load cuda12.8/toolkit/12.8.1 || true

mkdir -p assets/experiments/c006_agentic_m3_pilot/m3_agentic_v2_balanced_warmstart
bash scripts/experiments/c006_agentic_m3_pilot/m3_agentic_v2_balanced_warmstart/script.sh
