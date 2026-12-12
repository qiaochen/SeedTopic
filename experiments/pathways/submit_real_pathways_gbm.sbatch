#!/usr/bin/env bash
#SBATCH --job-name=pw_gbm
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/pathways/logs/pw_gbm_%j.out
#SBATCH --error=experiments/pathways/logs/pw_gbm_%j.err
#
# Complete Human GBM (GSE237183, 19 slides, 39,566 spots) PROGENy 14-Pathway benchmark
# across all non-Spectra baselines + universal SeedTopic candidates (full & drop50).
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/pathways/logs experiments/pathways/results_real_pathways

ENV_ROOT="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd"
PY_ST="${ENV_ROOT}/seededntm/bin/python"
PY_NC="${ENV_ROOT}/nichecompass/bin/python"
OUT_DIR="experiments/pathways/results_real_pathways"

echo "=== pw_gbm start $(date) on $(hostname) ==="
for TASK in full drop50; do
  echo "=== gbm / ${TASK} ($(date)) ==="
  "$PY_ST" experiments/pathways/run_real_pathways.py \
    --dataset gbm --task "$TASK" \
    --methods seedtopic seedtopic_univ progeny_ulm progeny_mlm ssgsea score_genes aucell ucell \
    --out "$OUT_DIR" --device cuda:0

  "$PY_NC" experiments/pathways/run_real_pathways.py \
    --dataset gbm --task "$TASK" \
    --methods nichecompass \
    --out "$OUT_DIR" --device cuda:0
done
echo "=== pw_gbm COMPLETE $(date) ==="
