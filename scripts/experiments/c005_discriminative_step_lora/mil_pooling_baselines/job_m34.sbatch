#!/bin/bash
#SBATCH --job-name=c005_mil34
#SBATCH --partition=NA10040q,PA100q,PA10080q,RTXA6Kq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/slurm_m34_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines/slurm_m34_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/mil_pooling_baselines
export JOB_TAG="m34"
export ARMS_OVERRIDE="m3_mil_softmin_lse m4_mil_abmil"
exec bash scripts/experiments/c005_discriminative_step_lora/mil_pooling_baselines/script.sh
