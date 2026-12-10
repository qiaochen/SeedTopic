#!/bin/bash -l
#SBATCH --job-name=ccc_holdout_summary
#SBATCH --partition=nice
#SBATCH --account=default
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_ccc_holdout_summary_%j.out
# Post-hoc files and summaries for the fresh-seed confirmation (results_sim_holdout; seeds 3-5).
# Submitted by submit_holdout.sh with --dependency=afterany:<holdout sweep ids>.
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
H=$CP/results_sim_holdout
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
JID=${SLURM_JOB_ID:-local}
echo "=== holdout summary $(date) git=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD) ==="
RES_ARGS=(--res $H/results_sim_directions --res $H/results_sim_response/ef1.0 --res $H/results_sim_ext)
for script in active_doc_usage gated_pair_score pair_scorers; do
    log=$CP/holdout_${script}_$JID.log
    python $CP/$script.py --workers 16 --overwrite "${RES_ARGS[@]}" > $log 2>&1 || {
        echo "$script FAILED (see $log)"; grep -A 8 "FAILED" $log | head -60; exit 1; }
    echo "$script: $(tail -1 $log)"
done
for d in $H/results_sim_directions $H/results_sim_response/ef1.0; do
    python $CP/summarize_directions.py --res $d > /dev/null
    echo "summary: $d/summary/DIRECTIONS_RESULTS.md"
done
for grp in sim response; do
    V=$H/results_sim_ext_summary_$grp
    rm -rf $V && mkdir -p $V
    for t in $H/results_sim_ext/*_lib*_r*; do
        case "$(basename $t)" in *response*) g=response ;; *) g=sim ;; esac
        [ "$g" = "$grp" ] && ln -s "$(readlink -f $t)" "$V/$(basename $t)"
    done
    if [ "$grp" = response ]; then CANON=$H/results_sim_response/ef1.0; else CANON=$H/results_sim_directions; fi
    python $CP/summarize_directions.py --res $V --canon_res $CANON > /dev/null
    echo "summary ($grp, C4 reference $CANON): $V/summary/DIRECTIONS_RESULTS.md"
done
python $CP/summarize_pair_scorers.py --root $H > /dev/null
echo "pair scorers: $H/pair_scorer_summary/PAIR_SCORERS.md"
echo "=== done $(date) ==="
