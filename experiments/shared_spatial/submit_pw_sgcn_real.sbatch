#!/usr/bin/env bash
#SBATCH --job-name=pw_sg_r
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/shared_spatial/logs/pw_sgcn_real_%j.out
#SBATCH --error=experiments/shared_spatial/logs/pw_sgcn_real_%j.err
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/shared_spatial/logs experiments/pathways/results_sgcn_real
PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"

echo "=== pw_sgcn_real start $(date) on $(hostname) ==="
"$PY_ST" experiments/shared_spatial/eval_kb_universal.py \
  --track pathways --modes fixed_b3_unseeded --sgcn --save-theta \
  --out experiments/pathways/results_sgcn_real --device cuda:0
echo "=== pw_sgcn_real COMPLETE $(date) ==="
