#!/bin/bash
#SBATCH --job-name=c005_r2
#SBATCH --partition=RTXA6Kq,PA10080q,PA100q,NA10040q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/r2_prompt_reasoning/slurm_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/r2_prompt_reasoning/slurm_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/r2_prompt_reasoning
exec bash scripts/experiments/c005_discriminative_step_lora/r2_prompt_reasoning/script.sh
