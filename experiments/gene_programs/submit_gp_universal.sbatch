#!/usr/bin/env bash
#SBATCH --job-name=gp_univ
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_univ_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_univ_%j.err
#
# Universal SeedTopic Readout & Housekeeping-Anchored Background Ablation across all 5 real datasets.
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"
OUT_DIR="experiments/gene_programs/results_universal_ablation"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "=== gp_univ start $(date) on $(hostname) ==="
"$PY_ST" experiments/gene_programs/eval_gp_universal.py \
  --datasets perturbmap hcc_pd1 gbm vhd_crc xenium_pf \
  --tasks full drop50 \
  --out "$OUT_DIR" \
  --device cuda:0
echo "=== gp_univ COMPLETE $(date) ==="
