#!/bin/bash -l
#SBATCH --job-name=explore_ldiag
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=450G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_explore_locate_diag_%j.out
# EXPLORATORY: region rules under the checkerboard design (explore_locate_diag.py) on the saved
# full-count scores: contact_16, contact_64, null, comp on seed 20; comp seed 31 post-hoc. CPU only.
#   GRID=rules|locate sbatch --export=ALL experiments/cellpair/submit_explore_locate_diag.sbatch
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
echo "=== explore locate diag ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
GRID=${GRID:-rules}
rm -f "$OUT"/ldiag_${GRID}_*.log
FAIL=0
run_t() { python $CP/explore_locate_diag.py --scenario "$1" --seed "$2" ${3:+--posthoc} \
    --save_dir "$SAVE" --grid "$GRID" > "$OUT/ldiag_${GRID}_$1_s$2.log" 2>&1 || FAIL=1; }
run_t contact_16 20 & run_t contact_64 20 & run_t null 20 & run_t comp 20 & run_t comp 31 posthoc &
for j in $(jobs -p); do wait "$j" || FAIL=1; done
for f in "$OUT"/ldiag_${GRID}_*.log; do grep -vi "warn" "$f"; done
echo "=== explore locate diag done ($(date)) fail=$FAIL ==="
exit $FAIL
