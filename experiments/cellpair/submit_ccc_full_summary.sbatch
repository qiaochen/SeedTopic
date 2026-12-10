#!/bin/bash -l
#SBATCH --job-name=ccc_full_summary
#SBATCH --partition=nice
#SBATCH --account=default
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_ccc_full_summary_%j.out
# Submit with --dependency=afterany:<sweep job ids>. One code version for every post-hoc file:
# 1) active_doc_usage.py --overwrite on the extension runs (direction / variant / response
#    runs already have theirs from submit_final_ccc_summary.sbatch, same script version)
# 2) gated_pair_score.py --overwrite on every run (directions, variants, response, extensions)
# 3) summarize_directions.py: directions, each variant, each response variant (canonical from
#    the same dir, as submit_final_ccc_summary.sbatch), and the extension views split by
#    simulator with the canonical direction of the same simulator as C4 reference (as
#    submit_ext_summary.sbatch)
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
JID=${SLURM_JOB_ID:-local}
echo "=== full CCC summary $(date) git=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD) ==="

run_or_fail() {  # log_name cmd...
    local log=$CP/$1_$JID.log; shift
    "$@" > "$log" 2>&1 || { echo "$* FAILED (see $log)"; grep -A 8 "FAILED" "$log" | head -60; exit 1; }
    tail -1 "$log"
}

run_or_fail active_doc_usage_ext python $CP/active_doc_usage.py --workers 16 --overwrite \
    --res $CP/results_sim_ext

RES_ARGS=(--res $CP/results_sim_directions --res $CP/results_sim_ext)
for d in $CP/results_sim_variants/*/ $CP/results_sim_response/ef*/; do
    [ -d "$d" ] && RES_ARGS+=(--res "${d%/}")
done
echo "gated_pair_score result dirs: ${RES_ARGS[*]}"
run_or_fail gated_pair_score python $CP/gated_pair_score.py --workers 16 --overwrite "${RES_ARGS[@]}"

for d in $CP/results_sim_directions $CP/results_sim_variants/*/ $CP/results_sim_response/ef*/; do
    [ -d "$d" ] || continue
    python $CP/summarize_directions.py --res "${d%/}" > /dev/null
    echo "summary: ${d%/}/summary/DIRECTIONS_RESULTS.md"
done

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
