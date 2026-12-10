#!/bin/bash -l
#SBATCH --job-name=explore_variants
#SBATCH --partition=deeplearning
#SBATCH --account=default
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=300G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/cellpair/slurm_explore_variants_%j.out
# EXPLORATORY: SeedTopic score variants for locate-then-test (explore_seedtopic_variants.py).
# 1) Count-split fits for comp on seed 20 and (post-hoc diagnosis of the closed comp criterion of
#    split_contact_study) seed 31, saved next to the earlier seed-20 fits.
# 2) Variant analysis: contact_16, contact_64, null, comp on seed 20; comp on seed 31.
#   sbatch experiments/cellpair/submit_explore_variants.sbatch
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
echo "=== explore variants ($(date)) git=$(git rev-parse HEAD 2>/dev/null || echo NA) ==="
for s in contact_16 contact_64 null; do
    [ -f "$SAVE/scores_${s}_s20_seedtopic.npz" ] || { echo "missing seed-20 fit for $s"; exit 1; }
done
rm -f "$SAVE"/*comp_s20* "$SAVE"/*comp_s31* "$OUT"/gpu_comp_s20.log "$OUT"/gpu_comp_s31.log "$OUT"/variants_*.log
python $CP/explore_split_localise.py --scenario comp --seed 20 --estimators seedtopic model_free \
    --device cuda:0 --save_dir "$SAVE" > "$OUT/gpu_comp_s20.log" 2>&1 &
sleep 60
python $CP/explore_split_localise.py --scenario comp --seed 31 --posthoc \
    --estimators seedtopic model_free --device cuda:0 --save_dir "$SAVE" > "$OUT/gpu_comp_s31.log" 2>&1 &
FAIL=0
for j in $(jobs -p); do wait "$j" || FAIL=1; done
[ $FAIL -eq 0 ] || { tail -20 "$OUT"/gpu_comp_s*.log; exit 1; }
run_v() { python $CP/explore_seedtopic_variants.py --scenario "$1" --seed "$2" ${3:+--posthoc} \
    --save_dir "$SAVE" > "$OUT/variants_$1_s$2.log" 2>&1; }
run_v contact_16 20 & run_v contact_64 20 & run_v null 20 &
for j in $(jobs -p); do wait "$j" || FAIL=1; done
run_v comp 20 & run_v comp 31 posthoc &
for j in $(jobs -p); do wait "$j" || FAIL=1; done
for f in "$OUT"/variants_*.log; do grep -vE "Warning|warn" "$f"; done
echo "=== explore variants done ($(date)) fail=$FAIL ==="
exit $FAIL
