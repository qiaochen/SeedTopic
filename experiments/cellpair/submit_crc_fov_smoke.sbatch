#!/bin/bash -l
#SBATCH --job-name=crc_fov_smoke
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=4:00:00
#SBATCH --output=experiments/cellpair/slurm_crc_fov_smoke_%j.out
# Plumbing smoke of crc_fov_study.py: smoke seed, 30 epochs, anchored unit size, contact_16 and
# recvonly_16, separate output root (never read by the summariser).
#   sbatch experiments/cellpair/submit_crc_fov_smoke.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/_smoke_crc_fov
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== crc fov smoke ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
rm -rf "$OUT"
for sc in contact_16 recvonly_16; do
    python $CP/crc_fov_study.py --sim --scenario $sc --seed 96 --n_epochs 30 --out_root "$OUT" --device cuda:0
done
echo "=== done ($(date)) ==="
