#!/bin/bash
#SBATCH --job-name=c005_orac_sm
#SBATCH --partition=PA100q,PA10080q,NA10040q,RTXA6Kq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/r1_option_b_oracle_softmax/slurm_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/r1_option_b_oracle_softmax/slurm_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/r1_option_b_oracle_softmax
exec bash scripts/experiments/c005_discriminative_step_lora/r1_option_b_oracle/script_softmax_1gpu.sh
