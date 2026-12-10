#!/bin/bash -l
#SBATCH --job-name=comm_niche
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=300G
#SBATCH --time=72:00:00
#SBATCH --output=experiments/cellpair/slurm_comm_niche_%x_%j.out
# Stage 1 of comm_niche_study.py, one validation seed per job (seed-major: submit 20..24 in order).
# for s in 20 21 22 23 24; do sbatch --job-name=comm_niche_s$s experiments/cellpair/submit_comm_niche_sim.sbatch $s; done
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_comm_niche_sim.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_comm_niche_sim.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP" "$1"
