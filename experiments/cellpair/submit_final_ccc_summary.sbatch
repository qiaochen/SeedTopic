#!/bin/bash -l
#SBATCH --job-name=ccc_final_summary
#SBATCH --partition=nice
#SBATCH --account=default
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_ccc_final_summary_%j.out
# Submit with --dependency=afterany:<direction, variant and response sweep job ids>.
# 1) active_doc_usage.py on every run (--overwrite: one code version for all runs)
# 2) summarize_directions.py on the direction sweeps, each variant and each response variant
# 3) check_response_consistency.py
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== final CCC summary $(date) git=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD) ==="

RES_ARGS=(--res $CP/results_sim_directions)
for d in $CP/results_sim_variants/*/ $CP/results_sim_response/ef*/; do
    [ -d "$d" ] && RES_ARGS+=(--res "${d%/}")
done
echo "result dirs: ${RES_ARGS[*]}"
python $CP/active_doc_usage.py --workers 16 --overwrite "${RES_ARGS[@]}" \
    > $CP/active_doc_usage_${SLURM_JOB_ID:-local}.log 2>&1 || {
    echo "active_doc_usage FAILED (see $CP/active_doc_usage_${SLURM_JOB_ID:-local}.log)"
    grep -A 8 "FAILED" $CP/active_doc_usage_${SLURM_JOB_ID:-local}.log | head -60; exit 1; }
tail -1 $CP/active_doc_usage_${SLURM_JOB_ID:-local}.log

for d in $CP/results_sim_directions $CP/results_sim_variants/*/ $CP/results_sim_response/ef*/; do
    [ -d "$d" ] || continue
    echo "--- summarize ${d%/}"
    python $CP/summarize_directions.py --res "${d%/}" > /dev/null
done

echo "--- check_response_consistency"
python $CP/check_response_consistency.py && echo "consistency OK" || echo "consistency check FAILED (rc=$?)"
echo "=== done $(date) ==="
