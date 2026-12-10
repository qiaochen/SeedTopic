#!/bin/bash -l
#SBATCH --job-name=niche_v3_s2
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=500G
#SBATCH --time=96:00:00
#SBATCH --output=experiments/cellpair/slurm_niche_v3_s2_%j.out
#SBATCH --error=experiments/cellpair/slurm_niche_v3_s2_%j.err
# sbatch experiments/cellpair/submit_niche_contact_v3_real.sbatch   (A100: sbatch -p gpu ...)
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_niche_contact_v3_real.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_niche_contact_v3_real.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP"
