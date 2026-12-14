#!/bin/bash
#SBATCH --job-name=c005_a4
#SBATCH --partition=NA10040q,RTXA6Kq,PA100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/slurm_a4_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/slurm_a4_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation
export JOB_TAG="a4"
export ARMS_OVERRIDE="a4_surv_match"
exec bash scripts/experiments/c005_discriminative_step_lora/clean_actprm_ablation/script.sh
