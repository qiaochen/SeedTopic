#!/bin/bash
# Fresh-seed confirmation (sim seeds 3 4 5, HOLDOUT=1 -> results_sim_holdout/), fixed before any
# holdout result was seen, from the seeds 0 1 2 results (pair_scorer_summary, 46 cells):
#
#   configurations (depths 3 and 10)
#     canonical            directions simulator: C4 reference for the standard extensions
#     canonical            response simulator (ef 1.0): C4 reference for libcap_response
#     libcap               freed theta; pair_gated 0.332 / 0.377 vs baseline 0.310 / 0.339
#     libcap_contrastive   C1 + C2 + C3 at depth 10; pair_gated 0.319 / 0.387
#     libcap_response      largest C2 gap; pair_gated 0.351 / 0.385
#   primary pair scorer: pair_gated (average rank 1.674 of the 4 SeedTopic scorers)
#   confirmed, per configuration and depth, only if all hold on seeds 3 4 5:
#     (i)   pair_gated all-planted mean delta AUPRC > coexpr_baseline (model-free) on the same runs
#     (ii)  pair_gated all-planted mean delta AUPRC > canonical's pair_gated (same simulator)
#     (iii) the C4 rule with pair_gated (> base rate + 2 sd, > canonical, clean rate 16)
#   the plan's C1-C4 are reported unchanged next to it (summarize_directions.py).
#
#   bash experiments/cellpair/submit_holdout.sh [--dry]
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
DRY=0; [ "${1:-}" = "--dry" ] && DRY=1
echo "git $(git rev-parse HEAD)"

JIDS=()
sub() {  # name sbatch-script args...
    local name=$1 script=$2; shift 2
    if [ $DRY = 1 ]; then echo "HOLDOUT=1 sbatch --job-name=$name $CP/$script $*"; return; fi
    local jid
    jid=$(sbatch --parsable --export=ALL,HOLDOUT=1 --job-name="$name" "$CP/$script" "$@")
    echo "$name -> $jid"; JIDS+=("$jid")
}
for lib in 3 10; do
    sub "h_canonical_l$lib" submit_direction_sweep.sbatch canonical "$lib"
    sub "h_resp_canonical_l$lib" submit_response_sweep.sbatch canonical "$lib" 1.0
    for e in libcap libcap_contrastive libcap_response; do
        sub "h_${e}_l$lib" submit_ext_sweep.sbatch "$e" "$lib"
    done
done
if [ $DRY = 1 ]; then echo "sbatch --dependency=afterany:<10 ids> $CP/submit_holdout_summary.sbatch"; exit 0; fi
dep=$(IFS=:; echo "${JIDS[*]}")
sid=$(sbatch --parsable --dependency=afterany:$dep "$CP/submit_holdout_summary.sbatch")
echo "holdout summary -> $sid (after $dep)"
