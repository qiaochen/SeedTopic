#!/bin/bash -l
#SBATCH --job-name=explore_bothends
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --array=0-7%6
#SBATCH --output=experiments/cellpair/slurm_explore_bothends_%A_%a.out
# EXPLORATORY: both-ends call rule and one-end traps on the known-niche contrast
# (explore_bothends.py), spent v3 seeds 10 and 11.
#   sbatch experiments/cellpair/submit_explore_bothends.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/results_explore_bothends
mkdir -p "$OUT"
RUNS=(contact_4:10 recvonly_16:10 contact_16:10 sendonly_16:10 null:10 expr:10 contact_4:11 recvonly_16:11)
S=${RUNS[$SLURM_ARRAY_TASK_ID]%%:*}
SEED=${RUNS[$SLURM_ARRAY_TASK_ID]##*:}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== explore bothends $S s$SEED ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
rm -rf "$OUT/both_${S}_s${SEED}"* "$OUT/tests_${S}_s${SEED}"* "$OUT/scores_${S}_s${SEED}"* "$OUT/model_${S}_s${SEED}"
python $CP/explore_bothends.py --scenario "$S" --seed "$SEED" --save_dir "$OUT" --device cuda:0 \
    > "$OUT/both_${S}_s${SEED}.log" 2>&1
grep -E "^  |^===" "$OUT/both_${S}_s${SEED}.log" | grep -v INFO
rm -rf "$OUT/model_${S}_s${SEED}"
echo "=== explore bothends $S s$SEED done ($(date)) ==="
