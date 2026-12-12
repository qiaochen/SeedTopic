#!/usr/bin/env bash
#SBATCH --job-name=pw_univ2
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=experiments/pathways/logs/pw_univ2_%j.out
#SBATCH --error=experiments/pathways/logs/pw_univ2_%j.err
#
# Run upgraded universal SeedTopic readout candidates (per-slide sp6 + canonical HK-BG + alr_half + zmix)
# across all 3 real PROGENy pathway cohorts (perturbmap, hcc_pd1, gbm) x (full, drop50).
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"
OUT_DIR="experiments/pathways/results_real_pathways"

echo "=== pw_univ2 start $(date) on $(hostname) ==="
for DS in perturbmap hcc_pd1 gbm; do
  for TASK in full drop50; do
    echo "  ${DS} / ${TASK} ($(date))"
    "$PY_ST" experiments/pathways/run_real_pathways.py \
      --dataset "$DS" --task "$TASK" --methods seedtopic_univ --out "$OUT_DIR" --device cuda:0
  done
done
echo "=== pw_univ2 COMPLETE $(date) ==="
