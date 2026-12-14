#!/bin/bash
#SBATCH --job-name=c005_femb
#SBATCH --partition=PA100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/frozen_emb_heads/slurm_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/frozen_emb_heads/slurm_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/frozen_emb_heads
exec bash scripts/experiments/c005_discriminative_step_lora/frozen_emb_heads/script.sh
