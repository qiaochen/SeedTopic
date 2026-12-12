#!/usr/bin/env bash
#SBATCH --job-name=pw_gbm_sp
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/pathways/logs/pw_gbm_sp_%j.out
#SBATCH --error=experiments/pathways/logs/pw_gbm_sp_%j.err
#
# Dedicated 12h job for Spectra on 39.6k Human GBM PROGENy pathways (full + drop50).
# Queued after pw_univ2 so zero concurrent JSON writes.
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
PY_SP="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/spectra/bin/python"
OUT_DIR="experiments/pathways/results_real_pathways"

echo "=== pw_gbm_sp start $(date) on $(hostname) ==="
for TASK in full drop50; do
  echo "  gbm / ${TASK} spectra ($(date))"
  "$PY_SP" experiments/pathways/run_real_pathways.py \
    --dataset gbm --task "$TASK" --methods spectra --out "$OUT_DIR" --device cuda:0
done
echo "=== pw_gbm_sp COMPLETE $(date) ==="
