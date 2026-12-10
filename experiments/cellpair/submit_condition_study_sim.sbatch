#!/bin/bash -l
#SBATCH --job-name=cond_study_s1
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --time=96:00:00
#SBATCH --output=experiments/cellpair/slurm_cond_study_s1_%j.out
#SBATCH --error=experiments/cellpair/slurm_cond_study_s1_%j.err
# sbatch experiments/cellpair/submit_condition_study_sim.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_condition_study_sim.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_condition_study_sim.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP"
