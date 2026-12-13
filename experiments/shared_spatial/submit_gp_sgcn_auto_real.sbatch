#!/usr/bin/env bash
#SBATCH --job-name=gp_au_r
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=experiments/shared_spatial/logs/gp_sgcn_auto_real_%j.out
#SBATCH --error=experiments/shared_spatial/logs/gp_sgcn_auto_real_%j.err
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
rm -rf experiments/gene_programs/results_sgcn_auto_real
mkdir -p experiments/shared_spatial/logs experiments/gene_programs/results_sgcn_auto_real
PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"

echo "=== gp_sgcn_auto_real start $(date) on $(hostname) ==="
"$PY_ST" experiments/shared_spatial/eval_kb_universal.py \
  --track gp --modes fixed_b3_unseeded --sgcn --bg-logit auto --save-theta \
  --out experiments/gene_programs/results_sgcn_auto_real --device cuda:0
echo "=== gp_sgcn_auto_real COMPLETE $(date) ==="
