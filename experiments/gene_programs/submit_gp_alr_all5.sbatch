#!/usr/bin/env bash
#SBATCH --job-name=gp_alr_all5
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_alr_all5_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_alr_all5_%j.err
#
# Evaluate SeedTopic (log1p z-scored prior + Background topic) with BOTH simplex and ALR readouts
# from the exact same trained model across all 5 real-data Spatial GP benchmarks.
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"
OUT_DIR="experiments/gene_programs/results_alr_all5"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "=== gp_alr_all5 start $(date) on $(hostname) ==="
"$PY_ST" experiments/gene_programs/eval_gp_alr_all5.py \
  --datasets perturbmap xenium_pf hcc_pd1 gbm vhd_crc \
  --tasks full drop50 \
  --out "$OUT_DIR" \
  --device cuda:0
echo "=== gp_alr_all5 COMPLETE $(date) ==="
