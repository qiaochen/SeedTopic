#!/bin/bash -l
#SBATCH --job-name=ccc_ext_real
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=500G
#SBATCH --time=96:00:00
#SBATCH --output=experiments/cellpair/slurm_ccc_ext_real_%j.out
#SBATCH --error=experiments/cellpair/slurm_ccc_ext_real_%j.err
# sbatch --job-name=ext_real_<ds> experiments/cellpair/submit_ext_real.sbatch <dataset>
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_ext_real.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_ext_real.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP" "$@"
