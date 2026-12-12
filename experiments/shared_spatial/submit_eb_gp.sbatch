#!/usr/bin/env bash
#SBATCH --job-name=eb_gp
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:30:00
#SBATCH --output=experiments/shared_spatial/logs/eb_gp_%j.out
#SBATCH --error=experiments/shared_spatial/logs/eb_gp_%j.err
#
# Evaluate Empirical-Bayes shrunk ALR (alr_eb, alr_med, alr_soft25, logit) and save raw theta
# matrices for top-2 universal architectures (fixed_b3_unseeded, fixed_1hk_2unseeded) on GP.
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/shared_spatial/logs experiments/gene_programs/results_eb_alr
PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"

echo "=== eb_gp start $(date) on $(hostname) ==="
"$PY_ST" experiments/shared_spatial/eval_kb_universal.py \
  --track gp \
  --modes fixed_b3_unseeded fixed_1hk_2unseeded \
  --save-theta \
  --out experiments/gene_programs/results_eb_alr --device cuda:0
echo "=== eb_gp COMPLETE $(date) ==="
