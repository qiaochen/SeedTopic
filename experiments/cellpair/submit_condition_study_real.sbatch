#!/bin/bash -l
#SBATCH --job-name=cond_study_s2
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=500G
#SBATCH --time=96:00:00
#SBATCH --output=experiments/cellpair/slurm_cond_study_s2_%j.out
#SBATCH --error=experiments/cellpair/slurm_cond_study_s2_%j.err
# sbatch --job-name=cond_s2_<ds> experiments/cellpair/submit_condition_study_real.sbatch <dataset>
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_condition_study_real.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_condition_study_real.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP" "$@"
