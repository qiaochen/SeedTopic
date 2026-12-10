#!/bin/bash -l
#SBATCH --job-name=prep_crc_wtx
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_prep_crc_wtx_%j.out
# crc_wtx: verify the downloaded h5ad (md5), build data/processed/crc_wtx/cells.h5ad, then the
# kNN edges, look-alike nulls and pathway seeds (results_ccc/edges/crc_wtx).
#   sbatch experiments/cellpair/submit_prepare_crc_wtx.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== prepare crc_wtx ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
(cd $CP/data/raw/crc_wtx && md5sum -c md5.txt)
python $CP/prepare_ccc_data.py --dataset crc_wtx --clean
python $CP/build_edges_ccc.py --dataset crc_wtx --clean
echo "=== done ($(date)) ==="
