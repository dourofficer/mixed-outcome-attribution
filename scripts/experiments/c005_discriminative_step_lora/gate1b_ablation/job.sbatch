#!/bin/bash
#SBATCH --job-name=c005_g1b
#SBATCH --partition=PA100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=18:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/gate1b_ablation/slurm_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/gate1b_ablation/slurm_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/gate1b_ablation
exec bash scripts/experiments/c005_discriminative_step_lora/gate1b_ablation/script.sh
