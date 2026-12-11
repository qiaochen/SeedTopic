#!/usr/bin/env bash
#SBATCH --job-name=gp_vhd_crc
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_vhd_crc_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_vhd_crc_%j.err
#
# Real-data Spatial GP Benchmark on 10x Visium HD 8um Human CRC (5 samples, 50,000 contiguous bins,
# median ~223 UMI/bin): All 7 methods on Task 1 (`full`) and Task 2 (`drop50`).
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
PY_SP="${ENV_ROOT}/spectra/bin/python"

OUT_DIR="experiments/gene_programs/results_vhd_crc"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "=== gp_vhd_crc start $(date) on $(hostname) ==="
for TASK in full drop50; do
  echo "==================== TASK: ${TASK} ($(date)) ===================="
  "$PY_ST" experiments/gene_programs/run_vhd_crc_gp.py \
    --task "$TASK" --methods seedtopic score_genes aucell ucell nmf \
    --out "$OUT_DIR" --device cuda:0

  "$PY_NC" experiments/gene_programs/run_vhd_crc_gp.py \
    --task "$TASK" --methods nichecompass \
    --out "$OUT_DIR" --device cuda:0

  "$PY_SP" experiments/gene_programs/run_vhd_crc_gp.py \
    --task "$TASK" --methods spectra \
    --out "$OUT_DIR" --device cuda:0
done

echo "=== gp_vhd_crc COMPLETE $(date) ==="
