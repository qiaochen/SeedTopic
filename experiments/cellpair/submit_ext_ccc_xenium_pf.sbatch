#!/usr/bin/env bash
#SBATCH --job-name=ext_ccc_pf
#SBATCH --partition=slice
#SBATCH --cpus-per-task=24
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/cellpair/slurm_ext_ccc_pf_%j.out
#SBATCH --error=experiments/cellpair/slurm_ext_ccc_pf_%j.err
set -eo pipefail

REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
REPO="${REPO_ROOT}"
cd "${REPO}"
eval "$(micromamba shell hook -s bash)"

echo "=== Step 1: Export xenium_pf cache ($(date)) on $(hostname) ==="
micromamba activate seededntm
python experiments/cellpair/external_ccc_multicohort.py --export-unpaired xenium_pf

echo "=== Step 2: LIANA+ (cccbench env, $(date)) ==="
micromamba activate cccbench
/usr/bin/time -v python experiments/cellpair/bench_ccc_tools.py --run real_xenium_pf --tool liana --jobs 16

echo "=== Step 3: CellPhoneDB (cccbench env, $(date)) ==="
/usr/bin/time -v python experiments/cellpair/bench_ccc_tools.py --run real_xenium_pf --tool cpdb --jobs 16

echo "=== Step 4: CellChat v2 spatial (cellchat env, $(date)) ==="
micromamba activate cellchat
/usr/bin/time -v Rscript experiments/cellpair/bench_ccc_cellchat.R \
  experiments/cellpair/bench_ccc_cache/real_xenium_pf \
  experiments/cellpair/bench_ccc_scores \
  16
micromamba activate cccbench
python experiments/cellpair/bench_ccc_tools.py --run real_xenium_pf --tool cellchat --jobs 1

echo "=== Step 5: Evaluate xenium_pf (LIANA+, CPDB, CellChat v2) ($(date)) ==="
micromamba activate seededntm
python experiments/cellpair/external_ccc_multicohort.py --eval-unpaired xenium_pf
echo "=== DONE xenium_pf (non-COMMOT) ($(date)) ==="
