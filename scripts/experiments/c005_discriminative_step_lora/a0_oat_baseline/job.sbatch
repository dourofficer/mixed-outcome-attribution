#!/bin/bash
#SBATCH --job-name=c005_a0_oat
#SBATCH --partition=RTXA6Kq,NA10040q,PA100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/a0_oat_baseline/slurm_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/a0_oat_baseline/slurm_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/a0_oat_baseline
exec bash scripts/experiments/c005_discriminative_step_lora/a0_oat_baseline/script.sh
