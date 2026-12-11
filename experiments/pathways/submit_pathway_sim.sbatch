#!/usr/bin/env bash
#SBATCH --job-name=pw_sim
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/pathways/logs/pw_sim_%j.out
#SBATCH --error=experiments/pathways/logs/pw_sim_%j.err
#
# Spatial Signaling Pathway Simulation (14 signed pathways x 4 scenarios x 3 seeds x 9 methods, seed-major).
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/pathways/logs

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
PY_SP="${ENV_ROOT}/spectra/bin/python"

OUT_DIR="experiments/pathways/results_sim_pathways"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "=== pw_sim start $(date) on $(hostname) ==="
for SEED in 0 1 2; do
  for SCEN in pw_clean pw_sparse_02x pw_drop50 pw_diff_case_ctrl; do
    echo "--- seed=${SEED} scenario=${SCEN} ($(date)) ---"
    "$PY_ST" experiments/pathways/run_pathway_sim.py \
      --scenario "$SCEN" --seed "$SEED" \
      --methods seedtopic progeny_ulm progeny_mlm ssgsea score_genes aucell ucell \
      --out "$OUT_DIR" --device cuda:0

    "$PY_NC" experiments/pathways/run_pathway_sim.py \
      --scenario "$SCEN" --seed "$SEED" \
      --methods nichecompass \
      --out "$OUT_DIR" --device cuda:0

    "$PY_SP" experiments/pathways/run_pathway_sim.py \
      --scenario "$SCEN" --seed "$SEED" \
      --methods spectra \
      --out "$OUT_DIR" --device cuda:0
  done
done
echo "=== pw_sim COMPLETE $(date) ==="
