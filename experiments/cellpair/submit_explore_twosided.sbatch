#!/bin/bash -l
#SBATCH --job-name=explore_twosided
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --array=0-7%6
#SBATCH --output=experiments/cellpair/slurm_explore_twosided_%A_%a.out
# EXPLORATORY: one-sided vs two-sided look-alike (explore_twosided.py). Contact_4 on the three
# seeds where it failed first, then the traps.
#   sbatch experiments/cellpair/submit_explore_twosided.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/results_explore_twosided
mkdir -p "$OUT"
RUNS=(contact_4:45 contact_4:46 contact_4:49 contact_16:46 null:45 expr:45 comp:45 depth:45)
S=${RUNS[$SLURM_ARRAY_TASK_ID]%%:*}
SEED=${RUNS[$SLURM_ARRAY_TASK_ID]##*:}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== explore twosided $S s$SEED ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
rm -rf "$OUT/two_${S}_s${SEED}"* "$OUT/model_${S}_s${SEED}"
python $CP/explore_twosided.py --scenario "$S" --seed "$SEED" --save_dir "$OUT" --device cuda:0 \
    > "$OUT/two_${S}_s${SEED}.log" 2>&1
grep -vi "warn\|INFO\|Epoch" "$OUT/two_${S}_s${SEED}.log"
rm -rf "$OUT/model_${S}_s${SEED}"
echo "=== explore twosided $S s$SEED done ($(date)) ==="
