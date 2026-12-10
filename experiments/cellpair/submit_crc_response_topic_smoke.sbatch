#!/bin/bash -l
#SBATCH --job-name=crc_resp_smoke
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2:00:00
#SBATCH --output=experiments/cellpair/slurm_crc_resp_smoke_%j.out
# Plumbing smoke of crc_response_topic_study.py: seed 94, 30 epochs, signal_med + spillover.
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/_smoke_crc_resp
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== crc response topic smoke ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_crc_response_topic_study.py
rm -rf "$OUT"
for sc in signal_med spillover; do
    python $CP/crc_response_topic_study.py --sim --scenario $sc --seed 94 --n_epochs 30 --out_root "$OUT" --device cuda:0
done
echo "=== done ($(date)) ==="
