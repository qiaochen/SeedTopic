#!/usr/bin/env bash
#SBATCH --job-name=pw_real2
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/pathways/logs/pw_real2_%j.out
#SBATCH --error=experiments/pathways/logs/pw_real2_%j.err
#
# Complete all 3 Real-Data PROGENy 14-Pathway cohorts (Perturb-map, HCC anti-PD-1, Human GBM)
# across all 9 baselines + universal SeedTopic candidates (CLR, HK-BG ALR/CLR, k=6 smoothing).
# Merges into `experiments/pathways/results_real_pathways/` without wiping completed JSON rows.
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/pathways/logs experiments/pathways/results_real_pathways

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
PY_SP="${ENV_ROOT}/spectra/bin/python"
OUT_DIR="experiments/pathways/results_real_pathways"

echo "=== pw_real2 start $(date) on $(hostname) ==="

# 1. Finish Perturb-map: Spectra on drop50 + universal SeedTopic candidates on full & drop50
"$PY_SP" experiments/pathways/run_real_pathways.py --dataset perturbmap --task drop50 --methods spectra --out "$OUT_DIR" --device cuda:0
for TASK in full drop50; do
  "$PY_ST" experiments/pathways/run_real_pathways.py --dataset perturbmap --task "$TASK" --methods seedtopic_univ --out "$OUT_DIR" --device cuda:0
done

# 2. Complete HCC anti-PD-1 and Human GBM across ALL methods + universal SeedTopic candidates
for DS in hcc_pd1 gbm; do
  for TASK in full drop50; do
    echo "=== ${DS} / ${TASK} ($(date)) ==="
    "$PY_ST" experiments/pathways/run_real_pathways.py \
      --dataset "$DS" --task "$TASK" \
      --methods seedtopic seedtopic_univ progeny_ulm progeny_mlm ssgsea score_genes aucell ucell \
      --out "$OUT_DIR" --device cuda:0

    "$PY_NC" experiments/pathways/run_real_pathways.py \
      --dataset "$DS" --task "$TASK" \
      --methods nichecompass \
      --out "$OUT_DIR" --device cuda:0

    if [ "$DS" != "gbm" ]; then
      "$PY_SP" experiments/pathways/run_real_pathways.py \
        --dataset "$DS" --task "$TASK" \
        --methods spectra \
        --out "$OUT_DIR" --device cuda:0
    fi
  done
done

echo "=== pw_real2 COMPLETE $(date) ==="
