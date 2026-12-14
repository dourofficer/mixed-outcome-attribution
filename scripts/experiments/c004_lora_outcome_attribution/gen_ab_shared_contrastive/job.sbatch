#!/usr/bin/env bash
#SBATCH -J c004_shared_con
#SBATCH -p PA100q
#SBATCH --gres=gpu:4
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -o assets/experiments/c004_lora_outcome_attribution/gen_ab_shared_contrastive/logs/slurm-%j.out
#SBATCH -e assets/experiments/c004_lora_outcome_attribution/gen_ab_shared_contrastive/logs/slurm-%j.err

set -euo pipefail
cd /export/home3/thanhdo/workspace/mixed-outcome-attribution
mkdir -p assets/experiments/c004_lora_outcome_attribution/gen_ab_shared_contrastive/logs
bash scripts/experiments/c004_lora_outcome_attribution/gen_ab_shared_contrastive/script.sh
