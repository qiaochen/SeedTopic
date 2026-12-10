#!/bin/bash -l
#SBATCH --job-name=cellpair_unpaired
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_cellpair_unpaired_%j.out
# SeedTopic cell-pair topics + Harmonics CSNs on unpaired cohorts (hcc_pd1 + xenium_pf).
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
python -m pytest -q -p no:cacheprovider $CP/tests_ext/test_cellpair_harmonics_unpaired.py

for TAG in hcc_pd1 xenium_pf; do
  echo "=== [$TAG] Step 1: score ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
  micromamba activate seededntm
  rm -rf $CP/results_cellpair_harmonics/$TAG
  python $CP/cellpair_harmonics_unpaired.py --tag $TAG --score --device cuda:0

  echo "=== [$TAG] Step 2: harmonics ($(date)) ==="
  micromamba activate harmonics
  python $CP/cellpair_harmonics_unpaired.py --tag $TAG --harmonics

  echo "=== [$TAG] Step 3: report ($(date)) ==="
  micromamba activate seededntm
  python $CP/cellpair_harmonics_unpaired.py --tag $TAG --report
done
echo "=== all unpaired cohorts done ($(date)) ==="
