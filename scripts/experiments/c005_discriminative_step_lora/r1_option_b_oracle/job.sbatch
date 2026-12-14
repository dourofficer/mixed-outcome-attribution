#!/bin/bash
#SBATCH --job-name=c005_orac_b
#SBATCH --partition=PA100q,RTXA6Kq,NA10040q,PA10080q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/r1_option_b_oracle/slurm_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/r1_option_b_oracle/slurm_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/r1_option_b_oracle
exec bash scripts/experiments/c005_discriminative_step_lora/r1_option_b_oracle/script.sh
