#!/bin/bash -l
#SBATCH --job-name=ccc_resp
#SBATCH --partition=gpu
#SBATCH --constraint=gpu_model=h100
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=96:00:00
#SBATCH --output=experiments/cellpair/slurm_ccc_resp_%x_%j.out
#SBATCH --error=experiments/cellpair/slurm_ccc_resp_%x_%j.err
# sbatch --job-name=<name> experiments/cellpair/submit_response_sweep.sbatch <canonical|response> <lib> <edge_frac> [realistic] [base_alpha]
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_sim_response_sweep.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_sim_response_sweep.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP" "$@"
