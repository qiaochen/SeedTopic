#!/bin/bash -l
#SBATCH --job-name=explore_multidecoy
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --array=0-6%6
#SBATCH --output=experiments/cellpair/slurm_explore_multidecoy_%A_%a.out
# EXPLORATORY: one full-count SeedTopic fit per seed-20 scenario with 4 null_local draws, then
# 1 / 2 / 4-draw denominators with negative controls (explore_multidecoy.py).
#   sbatch experiments/cellpair/submit_explore_multidecoy.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/results_explore_split
SAVE=$OUT/scores
mkdir -p "$SAVE"
SCEN=(null expr comp depth contact_4 contact_16 contact_64)
S=${SCEN[$SLURM_ARRAY_TASK_ID]}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== explore multidecoy $S ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
rm -rf "$OUT/multi_${S}_s20.log" "$SAVE/multi_${S}_s20_"* "$SAVE/multi_model_${S}_s20"
python $CP/explore_multidecoy.py --scenario "$S" --save_dir "$SAVE" --device cuda:0 \
    > "$OUT/multi_${S}_s20.log" 2>&1
grep -vi "warn" "$OUT/multi_${S}_s20.log"
echo "=== explore multidecoy $S done ($(date)) ==="
