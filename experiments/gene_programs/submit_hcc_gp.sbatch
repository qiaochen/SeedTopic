#!/usr/bin/env bash
#SBATCH --job-name=gp_hcc_pd1
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_hcc_pd1_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_hcc_pd1_%j.err
#
# Real-data Spatial GP Benchmark on Human HCC Anti-PD-1 Immunotherapy (7 patients, 16,128 spots):
# All 7 methods on Task 1 (`full` 12 MSigDB Hallmarks) and Task 2 (`drop50` 50% held-out beta).
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
PY_SP="${ENV_ROOT}/spectra/bin/python"

OUT_DIR="experiments/gene_programs/results_hcc_pd1"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "=== gp_hcc_pd1 start $(date) on $(hostname) ==="
for TASK in full drop50; do
  echo "==================== TASK: ${TASK} ($(date)) ===================="
  "$PY_ST" experiments/gene_programs/run_hcc_gp.py \
    --task "$TASK" --methods seedtopic score_genes aucell ucell nmf \
    --out "$OUT_DIR" --device cuda:0

  "$PY_NC" experiments/gene_programs/run_hcc_gp.py \
    --task "$TASK" --methods nichecompass \
    --out "$OUT_DIR" --device cuda:0

  "$PY_SP" experiments/gene_programs/run_hcc_gp.py \
    --task "$TASK" --methods spectra \
    --out "$OUT_DIR" --device cuda:0
done

echo "=== gp_hcc_pd1 COMPLETE $(date) ==="
