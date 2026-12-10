#!/bin/bash -l
#SBATCH --job-name=be_contact_real
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=300G
#SBATCH --time=36:00:00
#SBATCH --output=experiments/cellpair/slurm_be_contact_real_%j.out
# Stage 2 of bothends_contact_study.py: xenium_pf TNiche then CNiche, estimators that passed
# stage 1 only (the study script refuses otherwise), then STAGE2.md.
#   sbatch experiments/cellpair/submit_bothends_contact_real.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
RES=$CP/results_bothends_contact
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== bothends contact stage 2 ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
for N in TNiche CNiche; do
    rm -rf "$RES/real_xenium_pf_$N" "$RES/work/real_xenium_pf_$N"
    python $CP/bothends_contact_study.py --real --niche $N --device cuda:0
done
python $CP/summarize_bothends_contact.py --stage 2
echo "=== done ($(date)) ==="
