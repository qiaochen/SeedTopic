#!/bin/bash -l
#SBATCH --job-name=cx_contact_real
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=300G
#SBATCH --time=36:00:00
#SBATCH --output=experiments/cellpair/slurm_cx_contact_real_%j.out
# Stage 2 of cosmx_contact_study.py: cosmx_nsclc, estimators that passed stage 1 only (the study
# script refuses otherwise), then STAGE2.md. Submit with --dependency=afterok:<all stage-1 jobs>
# so it starts only if every seed job finished without a futility stop.
#   sbatch --dependency=afterok:J60:J61:J62:J63:J64 experiments/cellpair/submit_cosmx_contact_real.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
RES=$CP/results_cosmx_contact
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== cosmx contact stage 2 ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
[ -f "$RES/summary/stage1_verdicts.json" ] || { echo "no stage-1 verdicts"; exit 1; }
rm -rf "$RES/real_cosmx_nsclc_niche" "$RES/work/real_cosmx_nsclc_niche"
python $CP/cosmx_contact_study.py --real --device cuda:0
python $CP/summarize_bothends_contact.py --study cosmx --stage 2
echo "=== done ($(date)) ==="
