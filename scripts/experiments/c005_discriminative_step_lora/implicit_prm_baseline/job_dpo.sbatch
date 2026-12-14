#!/bin/bash
#SBATCH --job-name=c005_iprm_dpo
#SBATCH --partition=NA10040q,PA100q,PA10080q,RTXA6Kq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=07:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/implicit_prm_baseline/slurm_dpo_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/implicit_prm_baseline/slurm_dpo_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/implicit_prm_baseline
export JOB_TAG="dpo"
export ARMS_OVERRIDE="i2_implicit_prm_dpo"
exec bash scripts/experiments/c005_discriminative_step_lora/implicit_prm_baseline/script.sh
