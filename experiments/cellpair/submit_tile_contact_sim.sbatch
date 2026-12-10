#!/bin/bash -l
#SBATCH --job-name=tile_contact
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=300G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/cellpair/slurm_tile_contact_%x_%j.out
# Stage 1 of tile_contact_study.py, one validation seed per job (seed-major: submit 40..44 in order).
# for s in 40 41 42 43 44; do sbatch --job-name=tile_contact_s$s experiments/cellpair/submit_tile_contact_sim.sbatch $s; done
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_tile_contact_sim.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_tile_contact_sim.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP" "$1"
