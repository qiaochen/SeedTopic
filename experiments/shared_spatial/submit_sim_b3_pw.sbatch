#!/usr/bin/env bash
#SBATCH --job-name=sim_b3_pw
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/shared_spatial/logs/sim_b3_pw_%j.out
#SBATCH --error=experiments/shared_spatial/logs/sim_b3_pw_%j.err
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/shared_spatial/logs experiments/pathways/results_sim_b3_parity
PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"

echo "=== sim_b3_pw start $(date) on $(hostname) ==="
"$PY_ST" experiments/shared_spatial/eval_sim_parity_b3.py \
  --track pathways --seeds 0 1 2 --mode fixed_b3_unseeded \
  --out experiments/pathways/results_sim_b3_parity --device cuda:0
echo "=== sim_b3_pw COMPLETE $(date) ==="
