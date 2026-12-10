#!/bin/bash -l
#SBATCH --job-name=explore_split
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=260G
#SBATCH --time=36:00:00
#SBATCH --output=experiments/cellpair/slurm_explore_split_%j.out
# EXPLORATORY (explore_split_localise.py): count-splitting locate-then-test with SeedTopic
# (one canonical fit per count half) and model_free, seed 20, contact_16 / contact_64 / null
# in parallel. Not a pre-registered study; seed 20 is excluded from any future validation.
# SeedTopic early stopping follows the size rule (on: >= 50,000 training documents).
#   sbatch experiments/cellpair/submit_explore_split.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/results_explore_split
SAVE=$OUT/scores
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
nvidia-smi -L || true
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== explore split: clean start ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
rm -rf "$SAVE" "$OUT"/gpu_*.log
mkdir -p "$SAVE"
for sc in contact_16 contact_64 null; do
    python $CP/explore_split_localise.py --scenario $sc --seed 20 \
        --estimators seedtopic model_free --device cuda:0 --save_dir "$SAVE" \
        > "$OUT/gpu_${sc}_s20.log" 2>&1 &
    sleep 60
done
FAIL=0
for j in $(jobs -p); do wait "$j" || FAIL=1; done
for sc in contact_16 contact_64 null; do
    echo "##### $sc"
    grep -E "===|^  k|false:|half scores|Error|Traceback" "$OUT/gpu_${sc}_s20.log" || true
done
echo "=== explore split done ($(date)) fail=$FAIL ==="
exit $FAIL
