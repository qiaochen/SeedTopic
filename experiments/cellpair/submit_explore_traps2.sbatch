#!/bin/bash -l
#SBATCH --job-name=explore_traps2
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=450G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/cellpair/slurm_explore_traps2_%j.out
# EXPLORATORY: full-count fits (explore_tile_full.py) for expr, depth and contact_4 on seed 20,
# then the locate-statistic grid (explore_locate_diag.py --grid locate) on them.
#   sbatch experiments/cellpair/submit_explore_traps2.sbatch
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
echo "=== explore traps2 ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
SCEN="expr depth contact_4"
for s in $SCEN; do rm -f "$OUT/tfull_${s}_s20.log" "$OUT/ldiag_locate_${s}_s20.log" "$SAVE"/full_${s}_s20_*; done
FAIL=0
run_t() { python $CP/explore_tile_full.py --scenario "$1" --seed 20 --save_dir "$SAVE" \
    --device cuda:0 > "$OUT/tfull_$1_s20.log" 2>&1 \
  && python $CP/explore_locate_diag.py --scenario "$1" --seed 20 --save_dir "$SAVE" \
    --grid locate > "$OUT/ldiag_locate_$1_s20.log" 2>&1 || FAIL=1; }
for s in $SCEN; do run_t "$s" & done
for j in $(jobs -p); do wait "$j" || FAIL=1; done
for s in $SCEN; do grep -vi "warn" "$OUT/ldiag_locate_${s}_s20.log" || FAIL=1; done
echo "=== explore traps2 done ($(date)) fail=$FAIL ==="
exit $FAIL
