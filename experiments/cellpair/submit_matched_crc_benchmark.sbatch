#!/bin/bash -l
#SBATCH --job-name=matched_crc_st
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/cellpair/slurm_matched_crc_st_%j.out
#SBATCH --error=experiments/cellpair/slurm_matched_crc_st_%j.err
# Strict apples-to-apples matched 12-sample (306,478 cells, 1,824,338 edges)
# canonical SeedTopic + Raw LxR benchmark on bench_ccc_cache/real_crc_wtx.
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm

echo "=== Step 1: Matched Raw LxR (isolated process, $(date)) ==="
/usr/bin/time -v python experiments/cellpair/run_matched_crc_benchmark.py --model-free

echo "=== Step 2: Matched Canonical SeedTopic (isolated process, $(date)) ==="
/usr/bin/time -v python experiments/cellpair/run_matched_crc_benchmark.py --seedtopic --device cuda:0

echo "=== DONE ($(date)) ==="
