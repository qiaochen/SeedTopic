#!/bin/bash -l
#SBATCH --job-name=niche_v3
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=260G
#SBATCH --time=48:00:00
#SBATCH --output=experiments/cellpair/slurm_niche_v3_%x_%j.out
#SBATCH --error=experiments/cellpair/slurm_niche_v3_%x_%j.err
# for s in 10 11 12 13 14; do sbatch --job-name=niche_v3_s$s experiments/cellpair/submit_niche_contact_v3_sim.sbatch $s; done
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
nvidia-smi -L || true
SNAP=experiments/cellpair/.run_niche_contact_v3_sim.${SLURM_JOB_ID:-local}.sh
cp experiments/cellpair/run_niche_contact_v3_sim.sh "$SNAP"
trap 'rm -f "$SNAP"' EXIT
bash "$SNAP" "$1"
