#!/usr/bin/env bash
#SBATCH --job-name=kb_gp
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/gene_programs/logs/kb_gp_%j.out
#SBATCH --error=experiments/gene_programs/logs/kb_gp_%j.err
#
# K + B universal background-topic sweep across all 5 real Spatial Gene Program datasets
# (leiden_seeded, svd_unseeded, fixed_b3_unseeded, fixed_1hk_2unseeded).
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs experiments/gene_programs/results_kb_universal
PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"

echo "=== kb_gp start $(date) on $(hostname) ==="
"$PY_ST" experiments/shared_spatial/eval_kb_universal.py \
  --track gp \
  --out experiments/gene_programs/results_kb_universal \
  --device cuda:0
echo "=== kb_gp COMPLETE $(date) ==="
