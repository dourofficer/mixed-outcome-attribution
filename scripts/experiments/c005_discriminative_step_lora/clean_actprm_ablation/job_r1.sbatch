#!/bin/bash
#SBATCH --job-name=c005_r1
#SBATCH --partition=RTXA6Kq,NA10040q,PA100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/slurm_r1_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/slurm_r1_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation
export JOB_TAG="r1"
export ARMS_OVERRIDE="r1_step_supervised"
exec bash scripts/experiments/c005_discriminative_step_lora/clean_actprm_ablation/script.sh
