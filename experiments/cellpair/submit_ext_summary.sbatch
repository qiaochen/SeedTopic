#!/bin/bash -l
#SBATCH --job-name=ccc_ext_summary
#SBATCH --partition=nice
#SBATCH --account=default
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/cellpair/slurm_ccc_ext_summary_%j.out
# Submit with --dependency=afterany:<extension sweep job ids>[:<final CCC summary job>].
# active_doc_usage.py on every extension run (--overwrite), then summarize_directions.py with
# the canonical direction (results_sim_directions) as the C4 reference.
set -eo pipefail
cd /illumina-sdcolo-02/scratch/deep_learning/cqiao/projects/SeedTopic
CP=experiments/cellpair
eval "$(micromamba shell hook -s bash)"
micromamba activate seededntm
echo "=== extension summary $(date) git=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD) ==="
python $CP/active_doc_usage.py --workers 16 --overwrite --res $CP/results_sim_ext \
    > $CP/active_doc_usage_ext_${SLURM_JOB_ID:-local}.log 2>&1 || {
    echo "active_doc_usage FAILED"; grep -A 8 "FAILED" $CP/active_doc_usage_ext_${SLURM_JOB_ID:-local}.log | head -60; exit 1; }
tail -1 $CP/active_doc_usage_ext_${SLURM_JOB_ID:-local}.log
python $CP/summarize_directions.py --res $CP/results_sim_ext --canon_res $CP/results_sim_directions > /dev/null
echo "summary: $CP/results_sim_ext/summary/DIRECTIONS_RESULTS.md"
echo "=== done $(date) ==="
