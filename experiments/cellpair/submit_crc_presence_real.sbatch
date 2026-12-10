#!/bin/bash -l
#SBATCH --job-name=crc_presence_real
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=1000G
#SBATCH --time=36:00:00
#SBATCH --output=experiments/cellpair/slurm_crc_presence_real_%j.out
# Stage 2 of crc_presence_study.py: crc_wtx, estimators that passed stage 1 only (the study
# script refuses otherwise), then STAGE2.md. Submit with --dependency=afterok:<all stage-1 jobs>.
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
RES=$CP/results_crc_presence
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== crc presence stage 2 ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
[ -f "$RES/summary/stage1_verdicts.json" ] || { echo "no stage-1 verdicts"; exit 1; }
rm -rf "$RES/real_crc_wtx_presence" "$RES/work/real_crc_wtx_presence"
python $CP/crc_presence_study.py --real --device cuda:0
python $CP/crc_presence_study.py --summarize 2
echo "=== done ($(date)) ==="
