#!/bin/bash -l
#SBATCH --job-name=cellpair_harmonics
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_cellpair_harmonics_%j.out
# SeedTopic cell-pair topics + Harmonics communication niches on crc_wtx.
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"

echo "=== Step 1: SeedTopic cell-pair scoring + differential CCC ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
micromamba activate seededntm
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_cellpair_harmonics_study.py
rm -rf $CP/results_cellpair_harmonics/crc_wtx
python $CP/cellpair_harmonics_study.py --score --device cuda:0

echo "=== Step 2: Harmonics communication niches ($(date)) ==="
micromamba activate harmonics
python $CP/cellpair_harmonics_study.py --harmonics

echo "=== Step 3: Report ($(date)) ==="
micromamba activate seededntm
python $CP/cellpair_harmonics_study.py --report
echo "=== done ($(date)) ==="
