#!/usr/bin/env bash
#SBATCH --job-name=pw_stk_rem
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/pathways/logs/pw_stk_rem_%j.out
#SBATCH --error=experiments/pathways/logs/pw_stk_rem_%j.err
#
# Finish remaining seedtopic_k real-data runs + restore seedtopic_simplex on hcc_pd1/full
# Runs AFTER pw_real2 (6074673) so there is zero concurrent JSON access.
set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"
OUT_DIR="experiments/pathways/results_real_pathways"

echo "=== pw_stk_rem start $(date) ==="
"$PY_ST" experiments/pathways/run_real_pathways.py --dataset hcc_pd1 --task full --methods seedtopic --out "$OUT_DIR" --device cuda:0
"$PY_ST" experiments/pathways/run_real_pathways.py --dataset hcc_pd1 --task drop50 --methods seedtopic_k --out "$OUT_DIR" --device cuda:0
"$PY_ST" experiments/pathways/run_real_pathways.py --dataset gbm --task full --methods seedtopic_k --out "$OUT_DIR" --device cuda:0
"$PY_ST" experiments/pathways/run_real_pathways.py --dataset gbm --task drop50 --methods seedtopic_k --out "$OUT_DIR" --device cuda:0
echo "=== pw_stk_rem COMPLETE $(date) ==="
