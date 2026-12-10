#!/bin/bash -l
#SBATCH --job-name=crc_fov
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=600G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/cellpair/slurm_crc_fov_%x_%j.out
# Stage 1 of crc_fov_study.py, one validation seed per job (seed-major: submit 80..84 in order).
# for s in 80 81 82 83 84; do sbatch --job-name=crc_fov_s$s experiments/cellpair/submit_crc_fov_sim.sbatch $s; done
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_crc_fov_sim.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_crc_fov_sim.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP" "$1"
