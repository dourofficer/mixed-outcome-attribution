#!/bin/bash
#SBATCH --job-name=c005_g2c
#SBATCH --partition=NA10040q,PA100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/gate2_clean_actprm/slurm_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/gate2_clean_actprm/slurm_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/gate2_clean_actprm
exec bash scripts/experiments/c005_discriminative_step_lora/gate2_clean_actprm/script.sh
