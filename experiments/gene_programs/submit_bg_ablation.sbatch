#!/usr/bin/env bash
#SBATCH --job-name=gp_bg_ablate
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_bg_ablate_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_bg_ablate_%j.err
#
# 2x2 Ablation of SeedTopic GP prior (raw vs log1p_zscore) x Background topic (off vs on)
# across Perturb-map (GSE193460) and Human GBM (GSE237183), both `full` and `drop50`.
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"
OUT_DIR="experiments/gene_programs/results_bg_ablation"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "=== gp_bg_ablate start $(date) on $(hostname) ==="
"$PY_ST" experiments/gene_programs/ablate_gp_bg.py \
  --datasets perturbmap gbm \
  --tasks full drop50 \
  --variants raw_bg_off raw_bg_on zscore_bg_off zscore_bg_on \
  --out "$OUT_DIR" \
  --device cuda:0
echo "=== gp_bg_ablate COMPLETE $(date) ==="
