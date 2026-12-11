#!/usr/bin/env bash
#SBATCH --job-name=gp_env_dl
#SBATCH --partition=slice
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_setup_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_setup_%j.err
#
# One-time setup job on CPU node:
#   1. Creates isolated `nichecompass` and `spectra` micromamba environments
#   2. Downloads MSigDB Hallmarks, Perturb-map (GSE193460), and GBM 5-layer atlas (GSE237183)
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"

echo "=== GP setup start $(date) on $(hostname) ==="
bash experiments/gene_programs/setup_gp_envs.sh

echo "=== Downloading MSigDB Hallmarks + Perturb-map + GBM ==="
"${PY_ST}" experiments/gene_programs/download_gp_datasets.py --dataset all

echo "=== GP setup done $(date) ==="
