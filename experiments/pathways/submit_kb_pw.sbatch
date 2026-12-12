#!/usr/bin/env bash
#SBATCH --job-name=kb_pw
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/pathways/logs/kb_pw_%j.out
#SBATCH --error=experiments/pathways/logs/kb_pw_%j.err
#
# K + B universal background-topic sweep across all 3 real PROGENy Signaling Pathway cohorts
# (leiden_seeded, svd_unseeded, fixed_b3_unseeded, fixed_1hk_2unseeded).
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/pathways/logs experiments/pathways/results_kb_universal
PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"

echo "=== kb_pw start $(date) on $(hostname) ==="
"$PY_ST" experiments/shared_spatial/eval_kb_universal.py \
  --track pathways \
  --out experiments/pathways/results_kb_universal \
  --device cuda:0
echo "=== kb_pw COMPLETE $(date) ==="
