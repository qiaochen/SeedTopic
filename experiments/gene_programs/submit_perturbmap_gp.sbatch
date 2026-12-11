#!/usr/bin/env bash
#SBATCH --job-name=gp_perturbmap
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/gene_programs/logs/gp_perturbmap_%j.out
#SBATCH --error=experiments/gene_programs/logs/gp_perturbmap_%j.err
#
# Real-data Spatial GP Benchmark on Perturb-map (GSE193460, Dhainaut et al. Cell 2022):
# All 7 methods (SeedTopic, ScoreGenes, AUCell, UCell, NMF, NicheCompass, Spectra)
# across Task 1 (`full` 12 MSigDB Hallmarks) and Task 2 (`drop50` 50% held-out beta recovery).
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/gene_programs/logs

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
PY_SP="${ENV_ROOT}/spectra/bin/python"

OUT_DIR="experiments/gene_programs/results_perturbmap"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "=== gp_perturbmap start $(date) on $(hostname) ==="
for TASK in full drop50; do
  echo "==================== TASK: ${TASK} ($(date)) ===================="
  "$PY_ST" experiments/gene_programs/run_perturbmap_gp.py \
    --task "$TASK" --methods seedtopic score_genes aucell ucell nmf \
    --out "$OUT_DIR" --device cuda:0

  "$PY_NC" experiments/gene_programs/run_perturbmap_gp.py \
    --task "$TASK" --methods nichecompass \
    --out "$OUT_DIR" --device cuda:0

  "$PY_SP" experiments/gene_programs/run_perturbmap_gp.py \
    --task "$TASK" --methods spectra \
    --out "$OUT_DIR" --device cuda:0
done

echo "=== gp_perturbmap COMPLETE $(date) ==="
