#!/usr/bin/env bash
#SBATCH -J c005_prm_lora
#SBATCH -p PA100q
#SBATCH --gres=gpu:4
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -o assets/experiments/c005_discriminative_step_lora/prm800k_step_lora/logs/slurm-%j.out
#SBATCH -e assets/experiments/c005_discriminative_step_lora/prm800k_step_lora/logs/slurm-%j.err

set -euo pipefail
cd /export/home3/thanhdo/workspace/mixed-outcome-attribution
mkdir -p assets/experiments/c005_discriminative_step_lora/prm800k_step_lora/logs
bash scripts/experiments/c005_discriminative_step_lora/prm800k_step_lora/script.sh
