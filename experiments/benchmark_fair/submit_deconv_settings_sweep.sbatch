#!/usr/bin/env bash
#SBATCH --job-name=st_deconv_sw
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=experiments/benchmark_fair/logs/deconv_sweep_%A_%a.out
#SBATCH --error=experiments/benchmark_fair/logs/deconv_sweep_%A_%a.err
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/benchmark_fair/logs experiments/benchmark_fair/results_deconv_settings_sweep

DATASETS=(visium_NPC visiumHD_CRC_I visiumHD_CRC_II xenium_BC)
DS="${DATASETS[$SLURM_ARRAY_TASK_ID]}"

PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"

echo "=== deconv_settings_sweep [${DS}] start $(date) on $(hostname) ==="
"$PY_ST" experiments/benchmark_fair/run_deconv_settings_sweep.py \
  --dataset "$DS" \
  --tracks both \
  --clean \
  --device cuda:0
echo "=== deconv_settings_sweep [${DS}] COMPLETE $(date) ==="

# After all 4 array tasks finish, run:
#   "$PY_ST" experiments/benchmark_fair/run_deconv_settings_sweep.py --summarize
