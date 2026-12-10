#!/bin/bash -l
#SBATCH --job-name=crc_p2_bench
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=96:00:00
#SBATCH --output=experiments/crc_p2_new/slurm_crc_p2_%j.out
#SBATCH --error=experiments/crc_p2_new/slurm_crc_p2_%j.err
# sbatch experiments/crc_p2_new/submit_run_all.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
export MAX_JOBS="${MAX_JOBS:-4}"
bash experiments/crc_p2_new/run_all.sh
