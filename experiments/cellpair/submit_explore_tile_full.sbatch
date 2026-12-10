#!/bin/bash -l
#SBATCH --job-name=explore_tfull
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=450G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/cellpair/slurm_explore_tile_full_%j.out
# EXPLORATORY: one full-count SeedTopic fit + model_free per scenario, checkerboard cross-fit
# over a small (k, frac) grid, plus the oracle contrast (explore_tile_full.py). Seed 20:
# contact_16, contact_64, null, comp; comp seed 31 as post-hoc diagnosis. At most 4 in parallel.
#   sbatch experiments/cellpair/submit_explore_tile_full.sbatch
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
OUT=$CP/results_explore_split
SAVE=$OUT/scores
mkdir -p "$SAVE"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== explore tile full ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
rm -f "$OUT"/tfull_*.log "$SAVE"/full_*
FAIL=0
run_t() { python $CP/explore_tile_full.py --scenario "$1" --seed "$2" ${3:+--posthoc} \
    --save_dir "$SAVE" --device cuda:0 > "$OUT/tfull_$1_s$2.log" 2>&1 || FAIL=1; }
run_t contact_16 20 & run_t contact_64 20 & run_t null 20 & run_t comp 20 &
for j in $(jobs -p); do wait "$j" || FAIL=1; done
run_t comp 31 posthoc
for f in "$OUT"/tfull_*.log; do grep -vi "warn" "$f"; done
echo "=== explore tile full done ($(date)) fail=$FAIL ==="
exit $FAIL
