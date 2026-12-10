#!/usr/bin/env bash
#SBATCH --job-name=ext_ccc_hcc
#SBATCH --partition=slice
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/cellpair/slurm_ext_ccc_hcc_%j.out
#SBATCH --error=experiments/cellpair/slurm_ext_ccc_hcc_%j.err
set -eo pipefail

REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
REPO="${REPO_ROOT}"
cd "${REPO}"
eval "$(micromamba shell hook -s bash)"

echo "=== Step 1: Export hcc_pd1 cache ($(date)) on $(hostname) ==="
micromamba activate seededntm
python experiments/cellpair/external_ccc_multicohort.py --export-unpaired hcc_pd1

echo "=== Step 2: LIANA+ (cccbench env, $(date)) ==="
micromamba activate cccbench
/usr/bin/time -v python experiments/cellpair/bench_ccc_tools.py --run real_hcc_pd1 --tool liana --jobs 7

echo "=== Step 3: CellPhoneDB (cccbench env, $(date)) ==="
/usr/bin/time -v python experiments/cellpair/bench_ccc_tools.py --run real_hcc_pd1 --tool cpdb --jobs 7

echo "=== Step 4: COMMOT spatial OT (commot env, $(date)) ==="
micromamba activate commot
/usr/bin/time -v python experiments/cellpair/bench_ccc_tools.py --run real_hcc_pd1 --tool commot --jobs 7

echo "=== Step 5: CellChat v2 spatial (cellchat env, $(date)) ==="
micromamba activate cellchat
/usr/bin/time -v Rscript experiments/cellpair/bench_ccc_cellchat.R \
  experiments/cellpair/bench_ccc_cache/real_hcc_pd1 \
  experiments/cellpair/bench_ccc_scores \
  7
micromamba activate cccbench
python experiments/cellpair/bench_ccc_tools.py --run real_hcc_pd1 --tool cellchat --jobs 1

echo "=== Step 6: Evaluate hcc_pd1 ($(date)) ==="
micromamba activate seededntm
python experiments/cellpair/external_ccc_multicohort.py --eval-unpaired hcc_pd1
echo "=== DONE hcc_pd1 ($(date)) ==="
