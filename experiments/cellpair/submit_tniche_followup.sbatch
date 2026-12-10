#!/bin/bash -l
#SBATCH --job-name=tniche_followup
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=250G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/cellpair/slurm_tniche_followup_%j.out
# Follow-up of the v3 TNiche calls on xenium_pf (tniche_followup.py): canonical refit with saved
# edge scores, then reproduction, site replication, cross-site discovery and receiver drivers.
#   sbatch experiments/cellpair/submit_tniche_followup.sbatch
#   STEP=analyse sbatch --export=ALL experiments/cellpair/submit_tniche_followup.sbatch   (reuse scores)
#   STEP=robust sbatch --export=ALL experiments/cellpair/submit_tniche_followup.sbatch    (reuse scores)
#   STEP=state sbatch --export=ALL experiments/cellpair/submit_tniche_followup.sbatch     (after robust)
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/results_tniche_followup
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== tniche follow-up, step ${STEP:-all} ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
if [ "${STEP:-all}" = "all" ]; then
    rm -rf "$OUT"
    mkdir -p "$OUT"
    python $CP/tniche_followup.py --fit --device cuda:0
fi
if [ "${STEP:-all}" = "robust" ]; then
    python $CP/tniche_followup.py --robust
elif [ "${STEP:-all}" = "state" ]; then
    python $CP/tniche_followup.py --state
else
    python $CP/tniche_followup.py --analyse
fi
echo "=== done ($(date)) ==="
