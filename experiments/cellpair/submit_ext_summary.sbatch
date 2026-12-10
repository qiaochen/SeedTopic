#!/bin/bash -l
#SBATCH --job-name=ccc_ext_summary
#SBATCH --partition=nice
#SBATCH --account=default
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_ccc_ext_summary_%j.out
# Submit with --dependency=afterany:<extension sweep job ids>:<r_canonical_ef1.0 job ids>.
# active_doc_usage.py on every extension run (--overwrite), then summarize_directions.py with
# the canonical direction on the SAME simulator as the C4 reference:
#   response extensions (ResponseSim, edge_frac 1.0) -> results_sim_response/ef1.0
#   all other extensions (Sim)                       -> results_sim_directions
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== extension summary $(date) git=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD) ==="
python $CP/active_doc_usage.py --workers 16 --overwrite --res $CP/results_sim_ext \
    > $CP/active_doc_usage_ext_${SLURM_JOB_ID:-local}.log 2>&1 || {
    echo "active_doc_usage FAILED"; grep -A 8 "FAILED" $CP/active_doc_usage_ext_${SLURM_JOB_ID:-local}.log | head -60; exit 1; }
tail -1 $CP/active_doc_usage_ext_${SLURM_JOB_ID:-local}.log
for c in 3 10; do
    n=$(find $CP/results_sim_response/ef1.0/canonical_lib${c}_r* -name result.json 2>/dev/null | wc -l)
    [ "$n" -eq 39 ] || { echo "results_sim_response/ef1.0 canonical lib$c has $n/39 runs"; exit 1; }
done
for grp in sim response; do
    V=$CP/results_sim_ext_summary_$grp
    rm -rf $V && mkdir -p $V
    for t in $CP/results_sim_ext/*_lib*_r*; do
        case "$(basename $t)" in *response*) g=response ;; *) g=sim ;; esac
        [ "$g" = "$grp" ] && ln -s "$(readlink -f $t)" "$V/$(basename $t)"
    done
    if [ "$grp" = response ]; then CANON=$CP/results_sim_response/ef1.0; else CANON=$CP/results_sim_directions; fi
    python $CP/summarize_directions.py --res $V --canon_res $CANON > /dev/null
    echo "summary ($grp, C4 reference $CANON): $V/summary/DIRECTIONS_RESULTS.md"
done
echo "=== done $(date) ==="
