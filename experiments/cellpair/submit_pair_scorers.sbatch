#!/bin/bash -l
#SBATCH --job-name=ccc_pair_scorers
#SBATCH --partition=nice
#SBATCH --account=default
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_ccc_pair_scorers_%j.out
# pair_scorers.py --overwrite on every finished run (directions, variants, response,
# extensions), then summarize_pair_scorers.py (complete cells only; incomplete ones are listed).
# Submit again with --dependency=afterany:<sweep ids> once later sweeps finish.
set -eo pipefail
REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
cd "${REPO_ROOT}"
CP=experiments/cellpair
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
JID=${SLURM_JOB_ID:-local}
echo "=== pair scorers $(date) git=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD) ==="
python -m pytest -q -p no:cacheprovider $CP/tests_ext -k "pair_scorers or gated_pair_score" 2>&1 | tail -1
RES_ARGS=(--res $CP/results_sim_directions --res $CP/results_sim_ext)
for d in $CP/results_sim_variants/*/ $CP/results_sim_response/ef*/; do
    [ -d "$d" ] && RES_ARGS+=(--res "${d%/}")
done
LOG=$CP/pair_scorers_$JID.log
python $CP/pair_scorers.py --workers 16 --overwrite "${RES_ARGS[@]}" > $LOG 2>&1 || {
    echo "pair_scorers FAILED (see $LOG)"; grep -A 8 "FAILED" $LOG | head -60; exit 1; }
tail -1 $LOG
python $CP/summarize_pair_scorers.py > /dev/null
echo "summary: $CP/pair_scorer_summary/PAIR_SCORERS.md"
echo "=== done $(date) ==="
