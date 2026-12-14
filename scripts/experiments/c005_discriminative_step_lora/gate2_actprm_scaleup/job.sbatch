#!/bin/bash
#SBATCH --job-name=c005_g2
#SBATCH --partition=PA100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=18:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/gate2_actprm_scaleup/slurm_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/gate2_actprm_scaleup/slurm_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/gate2_actprm_scaleup
exec bash scripts/experiments/c005_discriminative_step_lora/gate2_actprm_scaleup/script.sh
