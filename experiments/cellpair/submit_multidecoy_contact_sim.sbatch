#!/bin/bash -l
#SBATCH --job-name=md_contact
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=450G
#SBATCH --time=36:00:00
#SBATCH --output=experiments/cellpair/slurm_md_contact_%x_%j.out
# Stage 1 of multidecoy_contact_study.py, one validation seed per job (seed-major: submit 45..49 in order).
# for s in 45 46 47 48 49; do sbatch --job-name=md_contact_s$s experiments/cellpair/submit_multidecoy_contact_sim.sbatch $s; done
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_multidecoy_contact_sim.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_multidecoy_contact_sim.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP" "$1"
