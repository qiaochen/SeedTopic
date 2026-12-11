#!/usr/bin/env bash
#SBATCH --job-name=gp_xenium_pf
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_xenium_pf_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_xenium_pf_%j.err
#
# Real-data Spatial GP Benchmark on 10x Xenium Human Pulmonary Fibrosis (45 samples, 35 patients,
# 67,500 spatially contiguous cells, 343-gene panel, median ~75 UMI/cell):
# All 7 methods on Task 1 (`full`) and Task 2 (`drop50`).
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
PY_SP="${ENV_ROOT}/spectra/bin/python"

OUT_DIR="experiments/gene_programs/results_xenium_pf"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "=== gp_xenium_pf start $(date) on $(hostname) ==="
for TASK in full drop50; do
  echo "==================== TASK: ${TASK} ($(date)) ===================="
  "$PY_ST" experiments/gene_programs/run_xenium_pf_gp.py \
    --task "$TASK" --methods seedtopic score_genes aucell ucell nmf \
    --out "$OUT_DIR" --device cuda:0

  "$PY_NC" experiments/gene_programs/run_xenium_pf_gp.py \
    --task "$TASK" --methods nichecompass \
    --out "$OUT_DIR" --device cuda:0

  "$PY_SP" experiments/gene_programs/run_xenium_pf_gp.py \
    --task "$TASK" --methods spectra \
    --out "$OUT_DIR" --device cuda:0
done

echo "=== gp_xenium_pf COMPLETE $(date) ==="
