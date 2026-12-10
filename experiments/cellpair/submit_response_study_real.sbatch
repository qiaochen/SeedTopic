#!/bin/bash -l
#SBATCH --job-name=resp_study_s2
#SBATCH --partition=nice
#SBATCH --account=default
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=48:00:00
#SBATCH --output=experiments/cellpair/slurm_resp_study_s2_%j.out
#SBATCH --error=experiments/cellpair/slurm_resp_study_s2_%j.err
# sbatch --job-name=resp_s2_<ds> experiments/cellpair/submit_response_study_real.sbatch <dataset>
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
SNAP=experiments/cellpair/.run_response_study_real.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_response_study_real.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP" "$@"
