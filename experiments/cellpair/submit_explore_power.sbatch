#!/bin/bash -l
#SBATCH --job-name=explore_power
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=450G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_explore_power_%j.out
# EXPLORATORY: decoy averaging and hypothesis-family filter (explore_power.py) on the saved
# seed-20 full-count scores (8 scenarios) and comp seed 31 post-hoc. CPU only.
#   sbatch experiments/cellpair/submit_explore_power.sbatch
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
echo "=== explore power ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
rm -f "$OUT"/power_*.log
FAIL=0
run_t() { python $CP/explore_power.py --scenario "$1" --seed "$2" ${3:+--posthoc} \
    --save_dir "$SAVE" > "$OUT/power_$1_s$2.log" 2>&1 || FAIL=1; }
for sc in null expr comp depth contact_4; do run_t $sc 20 & done
for j in $(jobs -p); do wait "$j" || FAIL=1; done
for sc in contact_16 contact_64; do run_t $sc 20 & done
run_t comp 31 posthoc &
for j in $(jobs -p); do wait "$j" || FAIL=1; done
for f in "$OUT"/power_*.log; do grep -vi "warn" "$f"; done
echo "=== explore power done ($(date)) fail=$FAIL ==="
exit $FAIL
