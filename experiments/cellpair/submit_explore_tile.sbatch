#!/bin/bash -l
#SBATCH --job-name=explore_tile
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=450G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_explore_tile_%j.out
# EXPLORATORY: checkerboard (cell) split vs count split for locate-then-test
# (explore_tile_split.py) on the saved fits: contact_16, contact_64, null, comp on seed 20; comp on
# seed 31 (post-hoc diagnosis). CPU only.
#   sbatch experiments/cellpair/submit_explore_tile.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/results_explore_split
SAVE=$OUT/scores
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== explore tile ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
rm -f "$OUT"/tile_*.log
FAIL=0
run_t() { python $CP/explore_tile_split.py --scenario "$1" --seed "$2" ${3:+--posthoc} \
    --save_dir "$SAVE" > "$OUT/tile_$1_s$2.log" 2>&1 || FAIL=1; }
run_t contact_16 20 & run_t contact_64 20 & run_t null 20 & run_t comp 20 & run_t comp 31 posthoc &
for j in $(jobs -p); do wait "$j" || FAIL=1; done
for f in "$OUT"/tile_*.log; do grep -vi "warn" "$f"; done
echo "=== explore tile done ($(date)) fail=$FAIL ==="
exit $FAIL
