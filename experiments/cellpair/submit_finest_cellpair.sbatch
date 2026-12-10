#!/bin/bash -l
#SBATCH --job-name=finest_cellpair
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=500G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/cellpair/slurm_finest_cellpair_%j.out
# FineST Visium HD (P2CRC) 16um vs FineST-imputed 8um vs measured 8um SeedTopic cell-pair study.
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"

micromamba activate seededntm
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_finest_cellpair_study.py
rm -rf $CP/results_cellpair_harmonics/finest_P2CRC
python $CP/finest_cellpair_study.py --device cuda:0
echo "=== FineST cell-pair study done ($(date)) ==="
