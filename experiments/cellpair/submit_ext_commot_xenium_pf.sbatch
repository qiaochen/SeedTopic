#!/usr/bin/env bash
#SBATCH --job-name=ext_commot_pf
#SBATCH --partition=slice
#SBATCH --cpus-per-task=24
#SBATCH --mem=300G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/cellpair/slurm_ext_commot_pf_%j.out
#SBATCH --error=experiments/cellpair/slurm_ext_commot_pf_%j.err
set -eo pipefail

REPO_ROOT="${SEEDTOPIC_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "${REPO_ROOT}/.env" ] && set -a && source "${REPO_ROOT}/.env" && set +a
REPO_ROOT="${SEEDTOPIC_ROOT:-${REPO_ROOT}}"
REPO="${REPO_ROOT}"
cd "${REPO}"
eval "$(micromamba shell hook -s bash)"

echo "=== Wait for real_xenium_pf cache if still exporting ($(date)) on $(hostname) ==="
while [ ! -f experiments/cellpair/bench_ccc_cache/real_xenium_pf/meta.json ]; do
  sleep 10
done

echo "=== COMMOT spatial OT on xenium_pf (1.11M cells, 35 donors, $(date)) ==="
micromamba activate commot
/usr/bin/time -v python experiments/cellpair/bench_ccc_tools.py --run real_xenium_pf --tool commot --jobs 12

echo "=== Re-evaluate xenium_pf with COMMOT included ($(date)) ==="
micromamba activate seededntm
python experiments/cellpair/external_ccc_multicohort.py --eval-unpaired xenium_pf
echo "=== DONE xenium_pf COMMOT ($(date)) ==="
