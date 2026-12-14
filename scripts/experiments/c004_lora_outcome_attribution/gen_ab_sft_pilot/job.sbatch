#!/usr/bin/env bash
#SBATCH -J c004_gen_ab
#SBATCH -p PA100q
#SBATCH --gres=gpu:2
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -o assets/experiments/c004_lora_outcome_attribution/gen_ab_sft_pilot/logs/slurm-%j.out
#SBATCH -e assets/experiments/c004_lora_outcome_attribution/gen_ab_sft_pilot/logs/slurm-%j.err

set -euo pipefail
cd /export/home3/thanhdo/workspace/mixed-outcome-attribution
mkdir -p assets/experiments/c004_lora_outcome_attribution/gen_ab_sft_pilot/logs
bash scripts/experiments/c004_lora_outcome_attribution/gen_ab_sft_pilot/script.sh
