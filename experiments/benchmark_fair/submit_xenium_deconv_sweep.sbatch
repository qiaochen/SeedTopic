#!/usr/bin/env bash
#SBATCH --job-name=st_xen_sw
#SBATCH --partition=gpu
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-5
#SBATCH --output=experiments/benchmark_fair/logs/deconv_xenium_%A_%a.out
#SBATCH --error=experiments/benchmark_fair/logs/deconv_xenium_%A_%a.err
set -eo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_ROOT"
mkdir -p experiments/benchmark_fair/logs experiments/benchmark_fair/results_deconv_settings_sweep/xenium_BC

TRACKS=(ref_based ref_based ref_based ref_free ref_free ref_free)
PRIORS=(raw_mean log1p_mean log1p_zscore raw_mean log1p_mean log1p_zscore)

TRK="${TRACKS[$SLURM_ARRAY_TASK_ID]}"
PRI="${PRIORS[$SLURM_ARRAY_TASK_ID]}"
TAG="${TRK}_${PRI}"

PY_ST="/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python"

echo "=== deconv_xenium_sweep [${TAG}] start $(date) on $(hostname) ==="
"$PY_ST" experiments/benchmark_fair/run_deconv_settings_sweep.py \
  --dataset xenium_BC \
  --tracks "$TRK" \
  --prior-types "$PRI" \
  --shard-tag "$TAG" \
  --clean \
  --device cuda:0
echo "=== deconv_xenium_sweep [${TAG}] COMPLETE $(date) ==="
