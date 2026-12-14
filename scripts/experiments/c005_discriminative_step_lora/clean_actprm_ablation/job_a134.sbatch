#!/bin/bash
#SBATCH --job-name=c005_a134
#SBATCH --partition=NA10040q,RTXA6Kq,PA100q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/slurm_a134_%j.out
#SBATCH --error=assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation/slurm_a134_%j.err

set -euo pipefail
mkdir -p assets/experiments/c005_discriminative_step_lora/clean_actprm_ablation
export JOB_TAG="a134"
export ARMS_OVERRIDE="a1_surv_disjoint a3_surv_pair a4_surv_match"
exec bash scripts/experiments/c005_discriminative_step_lora/clean_actprm_ablation/script.sh
