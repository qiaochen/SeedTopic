#!/usr/bin/env bash
#SBATCH --job-name=gp_ac_s
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=experiments/shared_spatial/logs/gp_autoconst_sim_%j.out
#SBATCH --error=experiments/shared_spatial/logs/gp_autoconst_sim_%j.err
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/shared_spatial/logs experiments/gene_programs/results_autoconst_sim
PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"

echo "=== gp_autoconst_sim start $(date) on $(hostname) ==="
"$PY_ST" experiments/shared_spatial/eval_sim_parity_b3.py \
  --track gp --seeds 0 1 2 --mode auto_const_2unseeded \
  --out experiments/gene_programs/results_autoconst_sim --device cuda:0
echo "=== gp_autoconst_sim COMPLETE $(date) ==="
